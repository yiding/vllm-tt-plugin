# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""TT host-swap KV connector: a preempted or idle conversation comes back from host RAM.

``TTHostSwapConnector`` is a vLLM KV connector (v1) for a TT model that declares
``model_capabilities["supports_kv_host_swap"]`` and carries a host-swap backend
(its ``kv_swap`` attribute, interface below). A
conversation's KV blocks and its fixed-size recurrent state at an exact token
position (a *point*) are copied to host RAM; a later request whose
tokens start with a point's tokens has the point loaded into the blocks vLLM
allocates for it, instead of prefilling them again.

Launch with::

    --kv-transfer-config '{"kv_connector": "TTHostSwapConnector",
      "kv_connector_module_path": "vllm_tt_plugin.kv_swap_connector",
      "kv_role": "kv_both", "kv_connector_extra_config": {"host_gib": 32}}'

Roles. The scheduler side owns every host entry: it chooses the entry ids, keeps
the index of points, accounts the host bytes (``host_gib``) and evicts the least
recently used points. The worker side owns the bytes: the model's backend
allocates host tensors under the ids it is given and copies to and from them.

What is saved, and when.

- A point needs a state the model can resume from at that position. The model
  saves its own prompt-end points (the states its resident reuse would use) into
  state entries *armed* for the request when it is scheduled, and reports them.
- When a request finishes, its blocks under those points are saved, with the
  request's own state when the model can resume from it (``finished``). vLLM
  keeps the blocks until the save is done (``request_finished`` delays the free).
- When the scheduler preempts a running request, its state is saved at the top
  of the next step, before the forward. That point serves only that request's
  resume.
- Block copies are queued and trickled: the backend's ``pump`` runs, before each
  forward, every queued copy of a block the step hands to a request (vLLM freed
  a preempted request's blocks at once, and the forward may write them), every
  copy a load of the step reads, and the model's per-step share of the rest
  (all of them on a step without a forward). A save completes, and its points
  enter the index, when its last block is on the host; a preempted request
  resumed before that loads its own pending point, whose copies then complete
  first. A request preempted again while its earlier save is still copying is
  not saved again.
- A load is a synchronous hit: the model copies the blocks and the state when it
  prefills the request; it may instead keep its resident state when that already
  covers the point. A load the model refuses (stale or missing) falls back to a
  full prefill, since the model reads every request's tokens from position 0.

Only points whose blocks are on the host are in the index. A request inherits
the host entries of the full blocks it loaded, so a conversation's later saves
copy only the blocks it has written since.

The model's backend (``model.kv_swap``) provides: ``describe()``,
``bind(slot_of)``, ``reserve(nbytes)`` (host entries allocated up front),
``save_request_state(req_id, entry, *, position, token_crc,
reason)``, ``save_blocks([(entry, block_id)])`` (queued), ``pump(*, reused,
needed, idle)``, ``free(*, blocks, states)``,
``forget(req_id)``, ``stage(req_id, *, load=(point, ((entry, index), ...)),
armed=[entries])``, ``take_reports()`` and ``wait()`` (the ``(kind, entry)``
copies completed since the last call).
"""

from __future__ import annotations

import hashlib
import zlib
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorWorkerMetadata,
)
from vllm.v1.outputs import KVConnectorOutput

from vllm_tt_plugin.logger import init_tt_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_tt_logger(__name__)

DEFAULT_HOST_GIB = 32.0


class TTHostSwapError(ValueError):
    """A launch or a model the host-swap connector cannot serve."""


def token_crc(token_ids: Any) -> int:
    """crc32 of the tokens' int32 bytes (the model checks a point's tokens with it)."""
    return zlib.crc32(np.asarray(token_ids, dtype=np.int32).tobytes()) & 0xFFFFFFFF


# -------------------------------------------------------------------- metadata


@dataclass
class TTHostSwapSave:
    """One request's save: its own state (``state_entry``, None for blocks only)
    and blocks ``(entry, block id)``. ``reason`` is ``finished`` or
    ``preempted``; a finished request's blocks are freed when it is done."""

    req_id: str
    reason: str
    state_entry: int | None
    position: int
    token_crc: int
    blocks: tuple[tuple[int, int], ...]


@dataclass
class TTHostSwapMeta(KVConnectorMetadata):
    """Scheduler to worker, one step: saves first (before the forward), then
    frees, then the loads and armed entries of the requests scheduled."""

    saves: list[TTHostSwapSave] = field(default_factory=list)
    loads: dict[str, tuple[dict[str, Any], tuple[tuple[int, int], ...]]] = field(
        default_factory=dict
    )
    armed: dict[str, list[int]] = field(default_factory=dict)
    free_blocks: list[int] = field(default_factory=list)
    free_states: list[int] = field(default_factory=list)

    def followed_by(self, later: TTHostSwapMeta) -> TTHostSwapMeta:
        """This metadata and a later one of the same step (a scheduler pass
        whose output is dropped hands its metadata to the one returned)."""
        loads = dict(self.loads)
        loads.update(later.loads)
        armed = {req_id: list(entries) for req_id, entries in self.armed.items()}
        for req_id, entries in later.armed.items():
            armed.setdefault(req_id, []).extend(entries)
        return TTHostSwapMeta(
            saves=self.saves + later.saves,
            loads=loads,
            armed=armed,
            free_blocks=self.free_blocks + later.free_blocks,
            free_states=self.free_states + later.free_states,
        )


@dataclass
class TTHostSwapWorkerMeta(KVConnectorWorkerMetadata):
    """Worker to scheduler, one step: the points saved, the loads' outcomes, the
    armed entries not used, and the saves completed."""

    points: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    loads: list[tuple[str, str, int]] = field(default_factory=list)
    unused: list[int] = field(default_factory=list)
    saved: list[str] = field(default_factory=list)

    def aggregate(self, other: KVConnectorWorkerMetadata) -> KVConnectorWorkerMetadata:
        if not isinstance(other, TTHostSwapWorkerMeta):
            raise TypeError(
                f"cannot aggregate {type(other).__name__} into TTHostSwapWorkerMeta"
            )
        return TTHostSwapWorkerMeta(
            points=self.points + other.points,
            loads=self.loads + other.loads,
            unused=self.unused + other.unused,
            saved=self.saved + other.saved,
        )


# ------------------------------------------------------------ scheduler records


@dataclass
class _Point:
    """An indexed point: its state entry, the block entries under it (logical
    order), the key of its tokens, and who may use it (``scope``)."""

    entry: int
    position: int
    key: bytes
    kind: str
    scope: str | None
    blocks: tuple[int, ...]
    data: dict[str, Any]
    stamp: int
    pins: int = 0


@dataclass
class _Live:
    """A request the connector tracks from its scheduling until its save is done."""

    request: Request
    armed: list[int] = field(default_factory=list)
    points: list[dict[str, Any]] = field(
        default_factory=list
    )  # saved states whose blocks are not yet on the host
    load: _Point | None = None
    inherited: tuple[
        int, ...
    ] = ()  # host entries of the full blocks the request loaded
    finish: tuple[str, tuple[int, ...], int] | None = (
        None  # (reason, block ids, position) to save
    )


@dataclass
class _Job:
    req_id: str
    reason: str
    state_entry: int | None
    position: int
    key: bytes
    entries: tuple[int, ...]  # one per logical block saved
    copied: tuple[int, ...]  # the entries this job allocated (the rest are inherited)
    points: list[dict[str, Any]]


def _new_block_ids(scheduler_output: Any) -> list[int]:
    """Every block id the step hands to a request (new, resumed, or grown)."""
    ids: list[int] = []
    for new in getattr(scheduler_output, "scheduled_new_reqs", None) or ():
        for group in new.block_ids or ():
            ids.extend(group)
    cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
    for groups in getattr(cached, "new_block_ids", None) or ():
        for group in groups or ():
            ids.extend(group)
    return ids


def _saved_position(request: Any) -> int:
    """The position a request's state is saved at: its computed tokens, at most
    all but its last token. With speculative decoding vLLM trims the tokens of
    a step that stopped mid-way (a stop token, ``max_tokens``) without lowering
    ``num_computed_tokens``; the model settles its pass at this position."""
    return min(int(request.num_computed_tokens), int(request.num_tokens) - 1)


def _key(tokens: Any) -> bytes:
    return hashlib.blake2b(
        np.asarray(tokens, dtype=np.int32).tobytes(), digest_size=16
    ).digest()


def _blocks_for(position: int, block_size: int) -> int:
    return -(-int(position) // block_size)


class TTHostSwapConnector(KVConnectorBase_V1):
    """vLLM KV connector over a TT model's host swap (see the module docstring)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig | None = None,
    ):
        super().__init__(
            vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config
        )
        extra = dict(vllm_config.kv_transfer_config.kv_connector_extra_config or {})
        unknown = sorted(set(extra) - {"host_gib"})
        if unknown:
            raise TTHostSwapError(
                f"unknown TTHostSwapConnector options {unknown}; known: ['host_gib']"
            )
        host_gib = float(extra.get("host_gib", DEFAULT_HOST_GIB))
        if not host_gib > 0:
            raise TTHostSwapError(f"host_gib must be positive, got {host_gib}")
        if vllm_config.cache_config.enable_prefix_caching:
            raise TTHostSwapError(
                "TTHostSwapConnector runs with prefix caching off "
                "(--no-enable-prefix-caching): "
                "the model's resident reuse and the swap stand in for it"
            )
        self.block_size = int(vllm_config.cache_config.block_size)
        self.capacity = int(host_gib * (1 << 30))
        # scheduler side
        self._ready = False
        self._block_bytes = 0
        self._state_bytes = 0
        self._prefill_points = 0
        self._batched = False
        self._used = 0
        self._next_entry = 1
        self._clock = 0
        self._points: dict[int, _Point] = {}
        self._block_refs: dict[int, int] = {}
        self._states: set[int] = set()  # state entries allocated and not released
        self._live: dict[str, _Live] = {}
        self._jobs: dict[str, _Job] = {}
        self._lookups: dict[str, tuple[int, int, _Point | None]] = {}
        # (finished request, state entry) -> the key of that point's tokens
        self._finishing_keys: dict[tuple[str, int], bytes] = {}
        self._new_loads: dict[
            str, tuple[dict[str, Any], tuple[tuple[int, int], ...]]
        ] = {}
        self._new_armed: dict[str, list[int]] = {}
        self._free_blocks: list[int] = []
        self._free_states: list[int] = []
        self.stats = {
            "hits": 0,
            "hit_tokens": 0,
            "saves": 0,
            "evictions": 0,
            "refused": 0,
            "skipped": 0,
        }
        # worker side
        self._swap: Any = None
        self._saving: dict[str, tuple[TTHostSwapSave, set[int]]] = {}

    # ------------------------------------------------------ properties vLLM reads

    @property
    def requires_kv_delivery(self) -> bool:
        return False  # a dropped save is a future miss

    @property
    def prefer_cross_layer_blocks(self) -> bool:
        return False

    # ================================================================== worker side

    def register_tt_model(self, model: Any, slot_of: Any) -> None:
        """The runner's model, once its KV cache exists; ``slot_of(req_id)`` maps
        a request to its device state slot (None when it has none)."""
        capabilities = getattr(model, "model_capabilities", None) or {}
        if capabilities.get("supports_kv_host_swap") is not True:
            raise TTHostSwapError(
                f"{type(model).__name__} does not declare "
                "model_capabilities['supports_kv_host_swap']; "
                "TTHostSwapConnector cannot serve it"
            )
        swap = getattr(model, "kv_swap", None)
        if swap is None:
            raise TTHostSwapError(
                f"{type(model).__name__} declares supports_kv_host_swap but has "
                "no host-swap backend (kv_swap) on this launch"
            )
        swap.bind(slot_of)
        # every host entry allocated and pinned now: a first copy into one costs
        # its allocation, which a save during decode must not pay
        swap.reserve(self.capacity)
        self._swap = swap

    def get_handshake_metadata(self) -> dict[str, Any] | None:
        return None if self._swap is None else dict(self._swap.describe())

    def before_step(self, scheduler_output: SchedulerOutput) -> None:
        """At the top of the step, before the forward: the saves (they read
        blocks the forward may rewrite), the frees, the requests gone, then the
        loads and armed entries of the requests scheduled."""
        swap = self._swap
        meta = (
            self._connector_metadata
            if isinstance(self._connector_metadata, TTHostSwapMeta)
            else None
        )
        if meta is not None:
            for save in meta.saves:
                if save.state_entry is not None:
                    swap.save_request_state(
                        save.req_id,
                        save.state_entry,
                        position=save.position,
                        token_crc=save.token_crc,
                        reason=save.reason,
                    )
                swap.save_blocks(list(save.blocks))
                self._saving[save.req_id] = (save, {e for e, _ in save.blocks})
            if meta.free_blocks or meta.free_states:
                swap.free(blocks=meta.free_blocks, states=meta.free_states)
        # the queued block saves: the blocks this step hands out and the
        # entries its loads read now, a share of the rest (all without a forward)
        swap.pump(
            reused=_new_block_ids(scheduler_output),
            needed=[
                entry
                for _, blocks in (meta.loads.values() if meta is not None else ())
                for entry, _ in blocks
            ],
            idle=not getattr(scheduler_output, "total_num_scheduled_tokens", 0),
        )
        gone = set(scheduler_output.finished_req_ids) | set(
            scheduler_output.preempted_req_ids or ()
        )
        for req_id in sorted(gone):
            swap.forget(req_id)
        if meta is not None:
            for req_id, load in meta.loads.items():
                swap.stage(req_id, load=load)
            for req_id, entries in meta.armed.items():
                swap.stage(req_id, armed=entries)

    def step_output(self) -> KVConnectorOutput | None:
        """After the step: the saves whose blocks are all on the host, then the
        reports. A save's blocks may take several steps (``pump``)."""
        if self._swap is None:
            return None
        done = {entry for kind, entry in self._swap.wait() if kind == "block"}
        reports = self._swap.take_reports()
        complete = []
        for req_id, (save, outstanding) in list(self._saving.items()):
            outstanding -= done
            if not outstanding:
                complete.append(save)
                del self._saving[req_id]
        meta = TTHostSwapWorkerMeta(
            points=list(reports.get("points", ())),
            loads=list(reports.get("loads", ())),
            unused=list(reports.get("unused", ())),
            saved=[save.req_id for save in complete],
        )
        finished = {save.req_id for save in complete if save.reason == "finished"}
        if not (meta.points or meta.loads or meta.unused or meta.saved):
            return None
        return KVConnectorOutput(
            finished_sending=finished or None, kv_connector_worker_meta=meta
        )

    def attach_output(self, output: Any) -> Any:
        """``output`` (a ``ModelRunnerOutput``) with this step's connector output."""
        kv_output = self.step_output()
        if kv_output is None:
            return output
        return replace(output, kv_connector_output=kv_output)

    # vLLM's per-layer worker hooks: the TT runner calls ``before_step`` and
    # ``attach_output`` instead (the model copies whole blocks, not layers).
    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        return None

    def wait_for_layer_load(self, layer_name: str) -> None:
        return None

    def save_kv_layer(
        self, layer_name: str, kv_layer: Any, attn_metadata: Any, **kwargs: Any
    ) -> None:
        return None

    def wait_for_save(self) -> None:
        return None

    # ================================================================== scheduler side

    def set_xfer_handshake_metadata(self, metadata: dict[int, Any]) -> None:
        described = [value for value in metadata.values() if value]
        if len(described) != 1:
            raise TTHostSwapError(
                f"expected one TT worker's swap description, got {len(described)}"
            )
        info = described[0]
        if int(info["block_size"]) != self.block_size:
            raise TTHostSwapError(
                f"the model's swap blocks are {info['block_size']} tokens, "
                f"vLLM's {self.block_size}"
            )
        self._block_bytes = int(info["block_host_bytes"])
        self._state_bytes = int(info["state_host_bytes"])
        self._prefill_points = int(info["prefill_points"])
        self._batched = self._prefill_points > 1
        self._ready = True
        logger.info(
            "TT host swap: %.1f GiB of host entries "
            "(%.1f MB a block, %.1f MB a state); %s",
            self.capacity / (1 << 30),
            self._block_bytes / 1e6,
            self._state_bytes / 1e6,
            "batched" if self._batched else "one sequence",
        )

    def _eligible(self, request: Request) -> bool:
        params = getattr(request, "sampling_params", None)
        if getattr(request, "mm_features", None):
            return False  # images: the model reuses no image state across requests
        return not (params is not None and getattr(params, "prompt_logprobs", None))

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int, bool]:
        if not self._ready or not self._eligible(request):
            return 0, False
        point = self._lookup(request, num_computed_tokens)
        if point is None:
            return 0, False
        return point.position - num_computed_tokens, False

    def _lookup(self, request: Request, num_computed: int) -> _Point | None:
        """The longest point the request's tokens start with, leaving one token."""
        tokens = request.num_tokens
        cached = self._lookups.get(request.request_id)
        if cached is not None and cached[:2] == (tokens, num_computed):
            point = cached[2]
            if point is None or self._points.get(point.entry) is point:
                return point
            job = self._jobs.get(request.request_id)
            if job is not None and job.state_entry == point.entry:
                return point
        pending = self._pending_point(request.request_id)
        candidates = sorted(
            (
                p
                for p in [
                    *self._points.values(),
                    *([pending] if pending else []),
                    *self._finishing_points(),
                ]
                if num_computed < p.position <= tokens - 1
                and p.scope in (None, request.request_id)
            ),
            key=lambda p: p.position,
        )
        best = None
        if candidates:
            ids = np.asarray(
                request.all_token_ids[: candidates[-1].position], dtype=np.int32
            )
            hasher = hashlib.blake2b(digest_size=16)
            done = 0
            for point in candidates:
                hasher.update(ids[done : point.position].tobytes())
                done = point.position
                if hasher.copy().digest() == point.key:
                    best = point
        self._lookups[request.request_id] = (tokens, num_computed, best)
        return best

    def _pending_point(self, req_id: str) -> _Point | None:
        """The point of the request's own preemption save while its blocks are
        still on their way to the host: a resume loads it, and the worker
        completes those block copies before the load reads them."""
        job = self._jobs.get(req_id)
        if job is None or job.reason != "preempted" or job.state_entry is None:
            return None
        data = next((p for p in job.points if int(p["entry"]) == job.state_entry), None)
        count = _blocks_for(job.position, self.block_size)
        if data is None or count > len(job.entries):
            return None
        return _Point(
            entry=job.state_entry,
            position=job.position,
            key=job.key,
            kind=str(data["kind"]),
            scope=req_id,
            blocks=tuple(job.entries[:count]),
            data=dict(data),
            stamp=self._tick(),
        )

    def _finishing_points(self) -> list[_Point]:
        """The points of finished requests whose saves are still copying: a
        conversation's next turn may arrive before its last turn's blocks are
        all on the host (they trickle a block a step). A load of such a point
        reads entries still queued or in flight; the worker completes those
        copies before the load, as for a resume's own pending save. The point
        enters the index when its save completes (``_complete``)."""
        points = []
        for req_id, job in self._jobs.items():
            live = self._live.get(req_id)
            if job.reason != "finished" or live is None:
                continue
            for data in job.points:
                position = int(data["position"])
                count = _blocks_for(position, self.block_size)
                if count > len(job.entries) or position > live.request.num_tokens:
                    continue
                cached = (req_id, int(data["entry"]))
                key = self._finishing_keys.get(cached)
                if key is None:
                    key = self._finishing_keys[cached] = _key(
                        live.request.all_token_ids[:position]
                    )
                points.append(
                    _Point(
                        entry=int(data["entry"]),
                        position=position,
                        key=key,
                        kind=str(data["kind"]),
                        scope=data.get("scope"),
                        blocks=tuple(job.entries[:count]),
                        data=dict(data),
                        stamp=self._tick(),
                    )
                )
        return points

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        if not self._ready:
            return
        req_id = request.request_id
        live = self._live.get(req_id)
        if live is None:
            live = self._live[req_id] = _Live(request)
        if num_external_tokens > 0:
            # vLLM counts the request's computed tokens after this call: the
            # point is the one get_num_new_matched_tokens found
            cached = self._lookups.get(req_id)
            point = None if cached is None else cached[2]
            if point is None or point.position != cached[1] + num_external_tokens:
                raise TTHostSwapError(
                    f"request {req_id}: {num_external_tokens} external tokens "
                    f"allocated, the lookup found {cached}"
                )
            point.pins += 1
            point.stamp = self._tick()
            live.load = point
            self._new_loads[req_id] = (
                dict(point.data),
                tuple((entry, index) for index, entry in enumerate(point.blocks)),
            )
            self.stats["hits"] += 1
            self.stats["hit_tokens"] += point.position
        if self._eligible(request) and self._prefill_points and not live.armed:
            armed = []
            for _ in range(self._prefill_points):
                entry = self._allocate(self._state_bytes, state=True)
                if entry is None:
                    break
                armed.append(entry)
            if armed:
                live.armed = armed
                self._new_armed[req_id] = list(armed)

    def request_preempted(self, request: Request, block_ids: list[int]) -> None:
        """Called by the TT scheduler before a preemption frees the request's
        blocks: the request's state and blocks are saved at the next step."""
        live = self._live.get(request.request_id)
        if live is None or not self._ready:
            return
        position = _saved_position(request)
        if position >= 2:
            live.finish = ("preempted", tuple(int(b) for b in block_ids), position)

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        live = self._live.get(request.request_id)
        self._lookups.pop(request.request_id, None)
        if live is None or not self._ready:
            return False, None
        position = _saved_position(request)
        if position < 2 or not (live.points or live.armed or not self._batched):
            self._release_live(request.request_id)
            return False, None
        live.finish = ("finished", tuple(int(b) for b in block_ids), position)
        return True, None

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        meta = TTHostSwapMeta(loads=self._new_loads, armed=self._new_armed)
        self._new_loads, self._new_armed = {}, {}
        for req_id, live in list(self._live.items()):
            if live.finish is None:
                continue
            if req_id in self._jobs:
                if live.finish[0] == "preempted":
                    # its blocks are free again now, and its earlier save is
                    # still copying: this one is not taken
                    live.finish = None
                    self.stats["skipped"] += 1
                continue
            save = self._save_job(req_id, live)
            if save is not None:
                meta.saves.append(save)
        meta.free_blocks, self._free_blocks = self._free_blocks, []
        meta.free_states, self._free_states = self._free_states, []
        return meta

    def _save_job(self, req_id: str, live: _Live) -> TTHostSwapSave | None:
        reason, block_ids, position = live.finish
        live.finish = None
        request = live.request
        own = reason == "preempted" or not self._batched
        ids = np.asarray(request.all_token_ids[:position], dtype=np.int32)
        top = max([position if own else 0] + [int(p["position"]) for p in live.points])
        count = _blocks_for(top, self.block_size)
        state_entry = self._allocate(self._state_bytes, state=True) if own else None
        if count > len(block_ids):
            count, state_entry = 0, self._unallocate(state_entry, self._state_bytes)
        entries: list[int] = []
        copied: list[tuple[int, int]] = []
        for index in range(count):
            if index < len(live.inherited):
                entries.append(live.inherited[index])
                self._block_refs[live.inherited[index]] = (
                    self._block_refs.get(live.inherited[index], 0) + 1
                )
                continue
            entry = self._allocate(self._block_bytes)
            if entry is None:
                break
            self._block_refs[entry] = 1  # the job's reference until it completes
            entries.append(entry)
            copied.append((entry, int(block_ids[index])))
        # the host is full: keep what fits, the own state only with its blocks
        if (
            len(entries) < count
            and state_entry is not None
            and _blocks_for(position, self.block_size) > len(entries)
        ):
            state_entry = self._unallocate(state_entry, self._state_bytes)
        job = _Job(
            req_id=req_id,
            reason=reason,
            state_entry=state_entry,
            position=position,
            key=_key(ids),
            entries=tuple(entries),
            copied=tuple(entry for entry, _ in copied),
            points=list(live.points),
        )
        live.points = []
        if reason == "preempted":
            # its blocks are vLLM's again: the job holds its own references on
            # the entries it shares; the armed entries are not used any more
            self._inherit(live, ())
            for entry in live.armed:
                self._release_state(entry)
            live.armed = []
        self._jobs[req_id] = job
        self.stats["saves"] += 1
        return TTHostSwapSave(
            req_id=req_id,
            reason=reason,
            state_entry=state_entry,
            position=position,
            token_crc=token_crc(ids),
            blocks=tuple(copied),
        )

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        meta = connector_output.kv_connector_worker_meta
        if not isinstance(meta, TTHostSwapWorkerMeta):
            return
        for entry in meta.unused:
            for live in self._live.values():
                if int(entry) in live.armed:
                    live.armed.remove(int(entry))
            self._release_state(int(entry))
        for req_id, data in meta.points:
            live = self._live.get(req_id)
            job = self._jobs.get(req_id)
            if job is not None and data["entry"] == job.state_entry:
                job.points.append(data)
            elif live is not None:
                entry = int(data["entry"])
                if entry in live.armed:
                    live.armed.remove(entry)
                live.points.append(data)
            else:
                self._release_state(int(data["entry"]))
        for req_id in meta.saved:
            self._complete(req_id)
        for req_id, outcome, _position in meta.loads:
            live = self._live.get(req_id)
            point = None if live is None else live.load
            if point is None:
                continue
            point.pins -= 1
            if live is not None:
                live.load = None
                if outcome == "restored":
                    full = int(point.position) // self.block_size
                    self._inherit(live, point.blocks[:full])
            if outcome not in ("restored", "resident"):
                self.stats["refused"] += 1
                logger.info("TT host swap: load for %s %s", req_id, outcome)
        self._evict()

    def _complete(self, req_id: str) -> None:
        """A save is on the host: its points enter the index."""
        job = self._jobs.pop(req_id, None)
        if job is None:
            return
        for data in job.points:
            self._finishing_keys.pop((req_id, int(data["entry"])), None)
        live = self._live.get(req_id)
        request = None if live is None else live.request
        tokens = (
            None
            if request is None
            else np.asarray(request.all_token_ids[: job.position], dtype=np.int32)
        )
        own_reported = any(int(p["entry"]) == job.state_entry for p in job.points)
        if job.state_entry is not None and not own_reported:
            self._release_state(job.state_entry)  # the model could not save that state
        for data in job.points:
            position = int(data["position"])
            count = _blocks_for(position, self.block_size)
            if tokens is None or count > len(job.entries) or position > len(tokens):
                self._release_state(int(data["entry"]))
                continue
            key = job.key if position == job.position else _key(tokens[:position])
            scope = data.get("scope")
            twin = next(
                (
                    p
                    for p in self._points.values()
                    if (p.position, p.key, p.scope) == (position, key, scope)
                ),
                None,
            )
            if twin is not None:  # the same tokens' point: keep the indexed one
                twin.stamp = self._tick()
                self._release_state(int(data["entry"]))
                continue
            for entry in job.entries[:count]:
                self._block_refs[entry] = self._block_refs.get(entry, 0) + 1
            point = _Point(
                entry=int(data["entry"]),
                position=position,
                key=key,
                kind=str(data["kind"]),
                scope=scope,
                blocks=tuple(job.entries[:count]),
                data=dict(data),
                stamp=self._tick(),
            )
            self._points[point.entry] = point
        for entry in job.entries:  # the job's own references
            self._unref_block(entry)
        logger.info(
            "TT host swap: %s %s at %d: %d blocks copied, %d inherited, points %s; "
            "%d indexed, %.2f of %.1f GiB",
            req_id,
            job.reason,
            job.position,
            len(job.copied),
            len(job.entries) - len(job.copied),
            sorted(int(p["position"]) for p in job.points),
            len(self._points),
            self._used / (1 << 30),
            self.capacity / (1 << 30),
        )
        self._lookups.clear()
        if job.reason == "finished" or request is None:
            self._release_live(req_id)

    # ------------------------------------------------------------------ host entries

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _allocate(self, nbytes: int, *, state: bool = False) -> int | None:
        if nbytes <= 0:
            return None
        if self._used + nbytes > self.capacity:
            self._evict(nbytes)
        if self._used + nbytes > self.capacity:
            return None
        self._used += nbytes
        entry = self._next_entry
        self._next_entry += 1
        if state:
            self._states.add(entry)
        return entry

    def _unallocate(self, entry: int | None, nbytes: int) -> None:
        if entry is not None:
            self._used -= nbytes
            self._states.discard(entry)
        return None

    def _release_state(self, entry: int) -> None:
        """A state entry back (once: the worker and the scheduler may both
        report one, e.g. an armed entry of a request that ended)."""
        if entry not in self._states:
            return
        self._states.discard(entry)
        self._used -= self._state_bytes
        self._free_states.append(entry)

    def _inherit(self, live: _Live, entries: tuple[int, ...]) -> None:
        """The request's blocks hold these host entries' contents: it keeps a
        reference on each until it ends."""
        for entry in entries:
            self._block_refs[entry] = self._block_refs.get(entry, 0) + 1
        for entry in live.inherited:
            self._unref_block(entry)
        live.inherited = tuple(entries)

    def _unref_block(self, entry: int) -> None:
        refs = self._block_refs.get(entry, 0) - 1
        if refs > 0:
            self._block_refs[entry] = refs
            return
        self._block_refs.pop(entry, None)
        self._used -= self._block_bytes
        self._free_blocks.append(entry)

    def _drop_point(self, point: _Point) -> None:
        del self._points[point.entry]
        self._release_state(point.entry)
        for entry in point.blocks:
            self._unref_block(entry)
        self._lookups.clear()

    def _evict(self, need: int = 0) -> None:
        """Least recently used points out until ``need`` more bytes fit."""
        while self._used + need > self.capacity:
            victims = [p for p in self._points.values() if p.pins == 0]
            if not victims:
                return
            self._drop_point(min(victims, key=lambda p: p.stamp))
            self.stats["evictions"] += 1

    def _release_live(self, req_id: str) -> None:
        live = self._live.pop(req_id, None)
        self._lookups.pop(req_id, None)
        if live is None:
            return
        for entry in live.armed:
            self._release_state(entry)
        for data in live.points:
            self._release_state(int(data["entry"]))
        if live.load is not None:
            live.load.pins -= 1
        self._inherit(live, ())

    def reset_cache(self) -> bool | None:
        for point in [p for p in self._points.values() if p.pins == 0]:
            self._drop_point(point)
        return True


# ---------------------------------------------------------------- runner hooks


def connect_runner(runner: Any) -> TTHostSwapConnector | None:
    """The runner's model registered with the launch's KV connector (None
    without one). Called once the KV cache exists."""
    from vllm.distributed.kv_transfer import (
        get_kv_transfer_group,
        has_kv_transfer_group,
    )

    if not has_kv_transfer_group():
        return None
    connector = get_kv_transfer_group()
    if not isinstance(connector, TTHostSwapConnector):
        raise TTHostSwapError(
            f"KV connector {type(connector).__name__} cannot run on TT devices; "
            "use vllm_tt_plugin.kv_swap_connector.TTHostSwapConnector"
        )
    if runner.async_decode_scheduling:
        raise TTHostSwapError(
            "TTHostSwapConnector runs without async scheduling (--no-async-scheduling)"
        )
    # The slot map is replaced whole when slots move, so read it at each call.
    connector.register_tt_model(
        runner.model, lambda req_id: runner._req_state_slot.get(req_id)
    )
    return connector


def run_connector_step(
    runner: Any, connector: TTHostSwapConnector, scheduler_output: Any, step: Any
) -> Any:
    """One ``execute_model`` inside the connector's step: its saves and staging
    before the forward, its output attached to the step's model output (or to
    the pending sample's, which ``sample_tokens`` produces)."""
    meta = getattr(scheduler_output, "kv_connector_metadata", None)
    if meta is not None:
        connector.bind_connector_metadata(meta)
    try:
        connector.before_step(scheduler_output)
        pending = len(runner._pending_samples)
        output = step(runner, scheduler_output)
        if output is not None:
            return connector.attach_output(output)
        if len(runner._pending_samples) > pending:
            finish = runner._pending_samples.pop()

            def finish_with_connector(grammar_output: Any) -> Any:
                return _attached(connector, finish(grammar_output))

            runner._pending_samples.append(finish_with_connector)
        return None
    finally:
        connector.clear_connector_metadata()


def _attached(connector: TTHostSwapConnector, output: Any) -> Any:
    from vllm.v1.outputs import ModelRunnerOutput

    if not isinstance(output, ModelRunnerOutput):
        raise TTHostSwapError(
            f"the step produced {type(output).__name__}, not a ModelRunnerOutput"
        )
    return connector.attach_output(output)
