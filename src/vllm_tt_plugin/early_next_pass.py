# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""The early-next-pass gate a speculating model may consult before returning.

A model declaring ``supports_early_next_pass`` receives ``early_next_pass`` on
an ``argmax_ids`` verify of a synchronous step: a callable it may call once,
after its verify and before it returns, with each live block row's emitted
tokens (``{block_row: [d_1 .. d_a, t']}``, the tokens the accept walk will
commit). It answers ``None`` when the engine's next step is certain to be the
verify of exactly these requests with a full draft block (so the model may
start that verify's device work now), else a short reason.

"Certain" means nothing the engine does between this step and the next can
change the next schedule, from what the engine core holds right now:

- per request: no emitted token is its ``eos_token_id`` or one of its
  ``stop_token_ids``; its output and total lengths stay a full block clear of
  ``max_tokens`` and ``max_model_len``; no repetition detection, logprobs or
  structured output;
- engine core: no client request and no abort is queued; one engine (no data
  parallel), no batch queue;
- scheduler (``TTScheduler`` only): synchronous scheduling, the default mode,
  not paused, nothing waiting in either queue, no partial or deferred prefill,
  no pending forced-reset discards, ``running`` is exactly this step's
  requests, and enough free KV blocks that the next step's allocation cannot
  preempt.

An item that reaches the engine core's queue after the gate answered is the
model's to handle (it must stay correct whatever the next step is); the gate
only makes that rare.

The engine core is found through :func:`install_engine_core_registry`, a patch
on ``EngineCoreProc.run_busy_loop`` that records each engine core in a weak
set.
"""

from __future__ import annotations

import weakref
from collections.abc import Mapping, Sequence
from typing import Any

_ENGINE_CORES: weakref.WeakSet[Any] = weakref.WeakSet()

# Free KV blocks the gate requires per request and KV cache group: the next
# step's verify needs at most one new block per group for a block size of at
# least a draft block plus lookahead.
FREE_BLOCKS_PER_ROW_AND_GROUP = 2


def install_engine_core_registry() -> None:
    """Record each ``EngineCoreProc`` of this process as its busy loop starts
    (idempotent).

    ``run_busy_loop`` rather than ``__init__``: the engine-core process loads
    the general plugins, which install this, from inside ``EngineCore.__init__``,
    after the instance's ``__init__`` was looked up. ``DPEngineCoreProc``
    overrides the loop and is not recorded, so data-parallel engines never take
    the early path.
    """
    import vllm.v1.engine.core as engine_core

    if hasattr(engine_core, "_tt_original_run_busy_loop"):
        return
    original = engine_core.EngineCoreProc.__dict__["run_busy_loop"]
    engine_core._tt_original_run_busy_loop = original

    def run_busy_loop_tt(self, *args, **kwargs):
        _ENGINE_CORES.add(self)
        return original(self, *args, **kwargs)

    engine_core.EngineCoreProc.run_busy_loop = run_busy_loop_tt


def register_engine_core(engine_core: Any) -> None:
    """Record an engine core (the patch's call; tests use it directly)."""
    _ENGINE_CORES.add(engine_core)


def _engine_core_for(req_ids: Sequence[str]) -> Any:
    """The one registered engine core whose scheduler holds ``req_ids``."""
    found = [
        core
        for core in list(_ENGINE_CORES)
        if all(
            req_id in getattr(getattr(core, "scheduler", None), "requests", {})
            for req_id in req_ids
        )
    ]
    return found[0] if len(found) == 1 else None


def _row_refusal(
    request: Any, emitted: Sequence[int], width: int, max_model_len: int
) -> str | None:
    params = request.sampling_params
    if params is None:
        return "no sampling params"
    eos = params.eos_token_id
    stops = set(params.stop_token_ids or ())
    if any(token == eos or token in stops for token in emitted):
        return "stop token"
    if request.num_output_tokens + len(emitted) + width >= request.max_tokens:
        return "max_tokens"
    if request.num_tokens + len(emitted) + width + 1 >= max_model_len:
        return "max_model_len"
    if getattr(params, "repetition_detection", None) is not None:
        return "repetition detection"
    if params.logprobs is not None or params.prompt_logprobs is not None:
        return "logprobs"
    if request.use_structured_output:
        return "structured output"
    return None


def _scheduler_refusal(scheduler: Any, req_ids: Sequence[str]) -> str | None:
    from vllm.v1.core.sched.interface import PauseState

    from vllm_tt_plugin.scheduler import TTScheduler, TTSchedulingMode

    if not isinstance(scheduler, TTScheduler):
        return "scheduler"
    if scheduler.scheduler_config.async_scheduling:
        return "async scheduling"
    if scheduler._forced_mode != TTSchedulingMode.DEFAULT:
        return "forced mode"
    if scheduler.pause_state != PauseState.UNPAUSED:
        return "paused"
    if scheduler._has_pending_prefill():
        return "pending prefill"
    if getattr(scheduler, "_deferred_prefill", None) is not None:
        return "deferred prefill"
    if getattr(scheduler, "_pending_forced_reset_discard_counts", None):
        return "forced reset"
    if sorted(request.request_id for request in scheduler.running) != sorted(req_ids):
        return "running set"
    groups = len(scheduler.kv_cache_config.kv_cache_groups)
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    if free < FREE_BLOCKS_PER_ROW_AND_GROUP * groups * len(req_ids):
        return "kv blocks"
    return None


class EarlyNextPassGate:
    """The ``early_next_pass`` callable of one decode submission (module
    docstring). ``row_req_ids[i]`` sits at block row ``live_rows[i]`` (the
    first rows when ``live_rows`` is None); ``width`` is the verify block."""

    def __init__(
        self,
        row_req_ids: Sequence[str],
        live_rows: Sequence[int] | None,
        width: int,
    ) -> None:
        rows = range(len(row_req_ids)) if live_rows is None else live_rows
        if len(rows) != len(row_req_ids):
            raise ValueError(
                f"live_rows {list(rows)} for {len(row_req_ids)} requests "
                f"{list(row_req_ids)}"
            )
        self.req_id_of_row = {
            int(row): req_id for row, req_id in zip(rows, row_req_ids)
        }
        self.width = int(width)
        self.calls = 0

    def __call__(self, emitted: Mapping[int, Sequence[int]]) -> str | None:
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError("early_next_pass is called once per submission")
        if sorted(int(row) for row in emitted) != sorted(self.req_id_of_row):
            return "rows"
        req_ids = list(self.req_id_of_row.values())
        core = _engine_core_for(req_ids)
        if core is None:
            return "engine core"
        if not core.input_queue.empty() or not core.aborts_queue.empty():
            return "engine queue"
        if getattr(core, "batch_queue", None) is not None:
            return "batch queue"
        scheduler = core.scheduler
        if scheduler.vllm_config.parallel_config.data_parallel_size > 1:
            return "data parallel"
        why = _scheduler_refusal(scheduler, req_ids)
        if why is not None:
            return why
        max_model_len = scheduler.max_model_len
        for row, tokens in emitted.items():
            request = scheduler.requests[self.req_id_of_row[int(row)]]
            why = _row_refusal(
                request, [int(t) for t in tokens], self.width, max_model_len
            )
            if why is not None:
                return why
        return None
