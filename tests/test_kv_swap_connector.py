# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""TTHostSwapConnector: the scheduler side's index and host accounting, the
worker side's step, and the TT scheduler and runner hooks, over a fake model
swap that answers as the model's backend does."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput

from vllm_tt_plugin import kv_swap_connector as swap_connector
from vllm_tt_plugin.kv_swap_connector import (
    TTHostSwapConnector,
    TTHostSwapError,
    TTHostSwapMeta,
    token_crc,
)

BS = 4
BLOCK_BYTES = 100
STATE_BYTES = 10

SWAP_CAPABLE = {"supports_kv_host_swap": True}


def config(host_gib=1.0, prefix_caching=False, **extra):
    return SimpleNamespace(
        kv_transfer_config=KVTransferConfig(
            kv_connector="TTHostSwapConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"host_gib": host_gib, **extra},
        ),
        cache_config=SimpleNamespace(
            block_size=BS, enable_prefix_caching=prefix_caching
        ),
    )


class FakeRequest:
    def __init__(self, req_id, tokens):
        self.request_id = req_id
        self.all_token_ids = list(tokens)
        self.num_computed_tokens = 0
        self.sampling_params = SimpleNamespace(prompt_logprobs=None)
        self.mm_features = None

    @property
    def num_tokens(self):
        return len(self.all_token_ids)


class FakeSwap:
    """The model's backend: a point holds the tokens it was saved after, a block
    entry the block id it was copied from."""

    def __init__(self, batched):
        self.batched = batched
        self.slot_of = None
        self.states = {}
        self.blocks = {}
        self.staged = {}
        self.reports = {"points": [], "loads": [], "unused": []}
        self.waits = 0
        self.saved_state_refused = False
        self.queue = []  # (entry, block) saves not gathered yet
        self.gathered = []  # entries gathered since the last wait
        self.per_step = None  # pump's share of the queue (None: all)
        self.device = {}  # block id -> its contents (absent: the block's id)
        self.pumps = []  # (gathered entries, reused, needed, idle) per pump

    def describe(self):
        return {
            "block_size": BS,
            "block_host_bytes": BLOCK_BYTES,
            "state_host_bytes": STATE_BYTES,
            "device_bytes_per_device": 0,
            "prefill_points": 2 if self.batched else 1,
        }

    def bind(self, slot_of):
        self.slot_of = slot_of

    def reserve(self, nbytes):
        self.reserved = nbytes

    def _point(self, req_id, entry, position, crc, kind, scope):
        point = {
            "entry": entry,
            "position": position,
            "token_crc": crc,
            "kind": kind,
            "schedule": "forced-tail",
            "ple_context": None,
            "scope": scope,
        }
        self.states[entry] = point
        self.reports["points"].append((req_id, point))

    def save_request_state(self, req_id, entry, *, position, token_crc, reason):
        if self.saved_state_refused or (self.batched and reason != "preempted"):
            return False
        scope = req_id if reason == "preempted" else None
        self._point(req_id, entry, position, token_crc, "extends", scope)
        return True

    def save_blocks(self, jobs):
        self.queue.extend(jobs)

    def pump(self, *, reused=(), needed=(), idle=False):
        reused, needed = set(reused), set(needed)
        urgent = [job for job in self.queue if job[1] in reused or job[0] in needed]
        rest = [job for job in self.queue if job not in urgent]
        share = rest if idle or self.per_step is None else rest[: self.per_step]
        take = urgent + share
        self.queue = [job for job in self.queue if job not in take]
        for entry, block in take:
            self.blocks[entry] = self.device.get(block, block)
            self.gathered.append(entry)
        self.pumps.append(([e for e, _ in take], reused, needed, idle))
        return len(take)

    def free(self, *, blocks=(), states=()):
        for entry in blocks:
            assert entry not in [e for e, _ in self.queue], "freed while queued"
            del self.blocks[entry]
        for entry in states:
            self.states.pop(entry, None)

    def forget(self, req_id):
        staged = self.staged.pop(req_id, None)
        if staged is None:
            return
        if staged["load"] is not None:
            position = staged["load"][0]["position"]
            self.reports["loads"].append((req_id, "dropped", position))
        self.reports["unused"].extend(staged["armed"])

    def stage(self, req_id, *, load=None, armed=()):
        staged = self.staged.setdefault(req_id, {"load": None, "armed": []})
        if load is not None:
            staged["load"] = load
        staged["armed"].extend(armed)

    def prefill(self, req_id, tokens, *, resident=0):
        """The model's prefill of a whole prompt: the load (unless the resident
        state covers it), then the prompt-end points into the armed entries."""
        staged = self.staged.setdefault(req_id, {"load": None, "armed": []})
        load, staged["load"] = staged["load"], None
        if load is not None:
            point, blocks = load
            position = point["position"]
            if resident >= position:
                outcome = "resident"
            elif self.states.get(point["entry"]) != point:
                outcome = "missing"
            elif token_crc(tokens[:position]) != point["token_crc"]:
                outcome = "tokens"
            else:
                assert all(entry in self.blocks for entry, _ in blocks)
                outcome = "restored"
            self.reports["loads"].append((req_id, outcome, position))
        armed, staged["armed"] = staged["armed"], []
        ends = [len(tokens) - 1] + ([len(tokens)] if self.batched else [])
        for position in ends:
            if armed:
                kind = "snapshot" if position < len(tokens) else "extends"
                crc = token_crc(tokens[:position])
                self._point(req_id, armed.pop(0), position, crc, kind, None)
        self.reports["unused"].extend(armed)

    def take_reports(self):
        reports = self.reports
        self.reports = {"points": [], "loads": [], "unused": []}
        return reports

    def wait(self):
        self.waits += 1
        done, self.gathered = self.gathered, []
        return [("block", entry) for entry in done]


class Engine:
    """The scheduler and worker sides of one engine, driven a step at a time."""

    def __init__(self, *, batched=False, host_gib=1.0):
        self.scheduler = TTHostSwapConnector(
            config(host_gib), KVConnectorRole.SCHEDULER, None
        )
        self.worker = TTHostSwapConnector(
            config(host_gib), KVConnectorRole.WORKER, None
        )
        self.swap = FakeSwap(batched)
        self.worker.register_tt_model(
            SimpleNamespace(model_capabilities=SWAP_CAPABLE, kv_swap=self.swap), {}.get
        )
        self.scheduler.set_xfer_handshake_metadata(
            {0: self.worker.get_handshake_metadata()}
        )
        self.next_block = 1
        self.freed = []

    def admit(self, request):
        """The scheduler admits a waiting request: the hit, then its blocks."""
        hit, load_async = self.scheduler.get_num_new_matched_tokens(request, 0)
        assert load_async is False
        blocks = list(range(self.next_block, self.next_block + 64))
        self.next_block += 64
        request.block_ids = blocks
        # as vLLM: the computed count moves after the connector hears of the blocks
        self.scheduler.update_state_after_alloc(request, None, hit)
        request.num_computed_tokens = hit
        return hit

    def step(self, *, finished=(), preempted=(), work=None, tokens=0, new_blocks=()):
        """One engine step: the metadata, the worker's step around ``work``,
        the output back to the scheduler (``tokens`` scheduled, ``new_blocks``
        handed to requests)."""
        output = SimpleNamespace(
            finished_req_ids=set(finished),
            preempted_req_ids=set(preempted),
            total_num_scheduled_tokens=tokens,
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(new_block_ids=[(list(new_blocks),)]),
        )
        meta = self.scheduler.build_connector_meta(output)
        self.worker.bind_connector_metadata(meta)
        self.worker.before_step(output)
        if work is not None:
            work()
        kv = self.worker.step_output()
        self.worker.clear_connector_metadata()
        if kv is not None:
            self.scheduler.update_connector_output(kv)
            self.freed.extend(kv.finished_sending or ())
        return meta, kv

    def run(self, request, outputs):
        """Admit, prefill and decode ``outputs`` tokens, finish: the steps."""
        resident = getattr(self, "resident", 0)
        hit = self.admit(request)
        tokens = list(request.all_token_ids)
        self.step(
            work=lambda: self.swap.prefill(
                request.request_id, tokens, resident=resident
            )
        )
        request.num_computed_tokens = len(tokens)
        request.all_token_ids += outputs
        request.num_computed_tokens = len(request.all_token_ids) - 1
        delay, _ = self.scheduler.request_finished(request, request.block_ids)
        self.step(finished=[request.request_id])
        return hit, delay


def used(connector):
    return connector._used


def test_one_sequence_conversation_comes_back_from_its_turn_end():
    engine = Engine()
    turn1 = list(range(100, 110))
    a = FakeRequest("a1", turn1)
    hit, delay = engine.run(a, [7, 8, 9])
    assert (hit, delay) == (0, True)
    assert engine.freed == ["a1"]
    # the prompt-end snapshot (9) and the turn end (12) are indexed, with blocks
    points = sorted((p.position, p.kind) for p in engine.scheduler._points.values())
    assert points == [(9, "snapshot"), (12, "extends")]
    assert len(engine.swap.blocks) == 3  # ceil(12 / 4)
    assert used(engine.scheduler) == 3 * BLOCK_BYTES + 2 * STATE_BYTES

    # turn 2 extends turn 1: it loads the turn end, leaving the new tokens
    a2 = FakeRequest("a2", turn1 + [7, 8, 9, 50, 51])
    hit, _ = engine.run(a2, [60])
    assert hit == 12
    # the full blocks it loaded are inherited, not copied again
    tail = [p for p in engine.scheduler._points.values() if p.position == 15]
    assert len(tail) == 1 and tail[0].blocks[:3] == next(
        p.blocks for p in engine.scheduler._points.values() if p.position == 12
    )
    assert len(engine.swap.blocks) == 4


def test_a_hit_leaves_one_token_and_respects_the_tokens():
    engine = Engine()
    prompt = list(range(200, 209))
    engine.run(FakeRequest("a", prompt), [1])
    assert engine.admit(FakeRequest("same", prompt)) == 8  # the snapshot, len - 1
    other = FakeRequest("other", prompt[:-2] + [5, 5])
    assert engine.admit(other) == 0
    assert engine.scheduler.get_num_new_matched_tokens(
        FakeRequest("short", prompt[:8]), 0
    ) == (0, False)


def test_a_refused_load_unpins_and_prefills_anew():
    engine = Engine()
    prompt = list(range(300, 310))
    engine.run(FakeRequest("a", prompt), [1, 2])
    b = FakeRequest("b", prompt + [1, 2, 3])
    assert engine.admit(b) > 0
    point = engine.scheduler._live["b"].load
    engine.swap.states[point.entry]["token_crc"] ^= 1  # the model's copy disagrees
    engine.step(work=lambda: engine.swap.prefill("b", list(b.all_token_ids)))
    assert point.pins == 0 and engine.scheduler.stats["refused"] == 1
    assert engine.scheduler._live["b"].inherited == ()


def test_the_resident_state_keeps_its_own_blocks():
    engine = Engine()
    engine.resident = 10_000
    prompt = list(range(400, 410))
    engine.run(FakeRequest("a", prompt), [1, 2])
    blocks = len(engine.swap.blocks)
    engine.run(FakeRequest("b", prompt + [1, 2, 3]), [4])
    # nothing inherited from the unused load: every block of b's points copied
    assert len(engine.swap.blocks) == blocks + 4


def test_batched_saves_the_prompt_points_and_preempted_lanes():
    engine = Engine(batched=True)
    prompt = list(range(500, 509))
    a = FakeRequest("a", prompt)
    engine.admit(a)
    engine.step(work=lambda: engine.swap.prefill("a", prompt))
    assert [p["position"] for p in engine.scheduler._live["a"].points] == [8, 9]
    # decoded 5 tokens, then preempted: the lane's state is saved, scoped to a
    a.all_token_ids += [1, 2, 3, 4, 5]
    a.num_computed_tokens = 13
    engine.scheduler.request_preempted(a, a.block_ids)
    meta, kv = engine.step(preempted=["a"])
    (save,) = meta.saves
    assert (save.reason, save.position, save.state_entry is not None) == (
        "preempted",
        13,
        True,
    )
    assert save.token_crc == token_crc(a.all_token_ids[:13])
    assert kv.finished_sending is None  # vLLM freed a preempted request's blocks
    scoped = [p for p in engine.scheduler._points.values() if p.scope == "a"]
    assert [p.position for p in scoped] == [13]
    # the resume (all tokens, the last one not computed) hits the scoped point
    a.num_computed_tokens = 0
    assert engine.admit(a) == 13
    assert engine.scheduler.get_num_new_matched_tokens(
        FakeRequest("someone", a.all_token_ids), 0
    ) == (9, False)  # others get the public prompt points only


def test_a_batched_finish_without_points_frees_at_once():
    engine = Engine(batched=True)
    a = FakeRequest("a", list(range(600, 610)))
    engine.admit(a)
    engine.scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=swap_connector.TTHostSwapWorkerMeta(
                unused=list(engine.scheduler._live["a"].armed)
            )
        )
    )
    a.num_computed_tokens = 12
    assert engine.scheduler.request_finished(a, a.block_ids) == (False, None)
    assert used(engine.scheduler) == 0


def test_eviction_keeps_the_host_under_its_capacity():
    capacity = (4 * BLOCK_BYTES + 3 * STATE_BYTES) / (1 << 30)
    engine = Engine(host_gib=capacity)
    for n in range(4):
        engine.run(FakeRequest(f"r{n}", [1000 * n + i for i in range(10)]), [1])
        assert used(engine.scheduler) <= engine.scheduler.capacity
    assert engine.scheduler.stats["evictions"] > 0
    # the newest conversation is the one kept
    assert (
        engine.admit(FakeRequest("again", [3000 + i for i in range(10)] + [1, 9])) > 0
    )
    held = {e for p in engine.scheduler._points.values() for e in p.blocks}
    assert set(engine.swap.blocks) == held


def test_everything_released_returns_every_byte():
    engine = Engine()
    for n in range(3):
        engine.run(FakeRequest(f"r{n}", [10 * n + i for i in range(9)]), [1, 2])
    assert used(engine.scheduler) > 0
    engine.scheduler.reset_cache()
    engine.step()
    assert used(engine.scheduler) == 0
    assert engine.swap.blocks == {} and engine.swap.states == {}


def test_unused_armed_entries_go_back_once():
    engine = Engine()
    a = FakeRequest("a", list(range(9)))
    engine.admit(a)
    a.num_computed_tokens = 0
    engine.scheduler.request_finished(a, a.block_ids)  # aborted before its prefill
    engine.step(finished=["a"])
    assert used(engine.scheduler) == 0
    assert engine.scheduler._states == set()


def test_launch_refusals():
    with pytest.raises(TTHostSwapError, match="prefix caching"):
        TTHostSwapConnector(
            config(prefix_caching=True), KVConnectorRole.SCHEDULER, None
        )
    with pytest.raises(TTHostSwapError, match="unknown"):
        TTHostSwapConnector(config(bogus=1), KVConnectorRole.SCHEDULER, None)
    worker = TTHostSwapConnector(config(), KVConnectorRole.WORKER, None)
    with pytest.raises(TTHostSwapError, match="does not declare"):
        worker.register_tt_model(SimpleNamespace(kv_swap=FakeSwap(False)), {}.get)
    with pytest.raises(TTHostSwapError, match="host-swap backend"):
        worker.register_tt_model(
            SimpleNamespace(model_capabilities=SWAP_CAPABLE), {}.get
        )


class _Model:
    pass


@pytest.mark.parametrize(
    "connector,capabilities,error",
    [
        ("TTHostSwapConnector", {"supports_kv_host_swap": True}, None),
        ("TTHostSwapConnector", {}, "does not declare"),
        ("TTHostSwapConnector", {"supports_kv_host_swap": False}, "does not declare"),
        (None, {}, None),
        ("OffloadingConnector", {}, None),
        (None, {"supports_kv_host_swap": 1}, "as a boolean"),
    ],
)
def test_the_launch_needs_the_host_swap_capability(connector, capabilities, error):
    from vllm_tt_plugin.config import validate_tt_kv_host_swap

    transfer = None if connector is None else SimpleNamespace(kv_connector=connector)
    vllm_config = SimpleNamespace(kv_transfer_config=transfer)
    if error is None:
        validate_tt_kv_host_swap(vllm_config, capabilities, _Model)
    else:
        with pytest.raises(ValueError, match=error):
            validate_tt_kv_host_swap(vllm_config, capabilities, _Model)


def test_metadata_of_a_dropped_pass_follows_the_step():
    from vllm_tt_plugin.scheduler import _carry_cleanup

    save = swap_connector.TTHostSwapSave("a", "preempted", 3, 8, 1, ((5, 9),))
    earlier = SimpleNamespace(
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        preempted_req_ids={"a"},
        kv_connector_metadata=TTHostSwapMeta(saves=[save], armed={"b": [1]}),
    )
    later = SimpleNamespace(
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        preempted_req_ids=None,
        kv_connector_metadata=TTHostSwapMeta(armed={"b": [2]}, free_states=[4]),
    )
    _carry_cleanup(earlier, later)
    merged = later.kv_connector_metadata
    assert merged.saves == [save] and merged.armed == {"b": [1, 2]}
    assert merged.free_states == [4] and later.preempted_req_ids == {"a"}


def test_the_scheduler_reports_a_preemption_before_freeing():
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_tt_plugin.scheduler import TTScheduler

    calls = []
    request = SimpleNamespace(request_id="a")
    fake = object.__new__(TTScheduler)  # only the attributes the hook reads
    fake.connector = SimpleNamespace(
        request_preempted=lambda r, ids: calls.append(("notify", r, ids))
    )
    fake.kv_cache_manager = SimpleNamespace(get_block_ids=lambda req_id: ([3, 4],))
    original = Scheduler._preempt_request
    try:
        Scheduler._preempt_request = lambda self, r, t, d=False: calls.append(("free",))
        TTScheduler._preempt_request(fake, request, 0.0)
    finally:
        Scheduler._preempt_request = original
    assert calls == [("notify", request, [3, 4]), ("free",)]


def test_the_runner_step_attaches_the_output_to_the_sample():
    engine = Engine()
    runner = SimpleNamespace(_pending_samples=deque())
    a = FakeRequest("a", list(range(9)))
    engine.admit(a)
    meta = engine.scheduler.build_connector_meta(None)

    def step(runner_, output):
        engine.swap.prefill("a", list(a.all_token_ids))
        runner_._pending_samples.append(lambda grammar: EMPTY_MODEL_RUNNER_OUTPUT)

    scheduled = SimpleNamespace(
        kv_connector_metadata=meta, finished_req_ids=set(), preempted_req_ids=None
    )
    assert (
        swap_connector.run_connector_step(runner, engine.worker, scheduled, step)
        is None
    )
    output = runner._pending_samples.popleft()(None)
    assert output is not EMPTY_MODEL_RUNNER_OUTPUT
    (point,) = output.kv_connector_output.kv_connector_worker_meta.points
    assert point[1]["position"] == 8
    assert engine.worker._connector_metadata is None

    # a step that schedules nothing: the output itself carries the reports
    engine.swap.reports["unused"].append(99)
    empty = SimpleNamespace(
        kv_connector_metadata=None, finished_req_ids=set(), preempted_req_ids=None
    )
    output = swap_connector.run_connector_step(
        runner, engine.worker, empty, lambda r, o: EMPTY_MODEL_RUNNER_OUTPUT
    )
    assert output.kv_connector_output.kv_connector_worker_meta.unused == [99]
    assert EMPTY_MODEL_RUNNER_OUTPUT.kv_connector_output is None


def _preempted_mid_decode(engine, req_id="a"):
    """A batched request prefilled 9 tokens, computed 17 of 18, then preempted with
    the saves trickled one block per step: returns it and its save."""
    engine.swap.per_step = 1
    prompt = list(range(500, 509))
    a = FakeRequest(req_id, prompt)
    engine.admit(a)
    engine.step(work=lambda: engine.swap.prefill(req_id, prompt), tokens=9)
    a.all_token_ids += list(range(1, 10))  # the last one sampled, not computed
    a.num_computed_tokens = 17
    engine.scheduler.request_preempted(a, a.block_ids)
    meta, _ = engine.step(preempted=[req_id], tokens=1)
    (save,) = meta.saves
    return a, save


def test_saves_trickle_and_complete_when_their_last_block_is_copied():
    engine = Engine(batched=True)
    a, save = _preempted_mid_decode(engine)
    assert len(save.blocks) == 5  # 17 tokens of 4-token blocks
    assert engine.swap.pumps[-1][0] == [save.blocks[0][0]]  # one block a step
    assert "a" in engine.scheduler._jobs  # not on the host yet
    for _ in range(3):
        engine.step(tokens=1)
        assert "a" in engine.scheduler._jobs
    engine.step(tokens=1)
    assert "a" not in engine.scheduler._jobs
    assert [
        p.position for p in engine.scheduler._points.values() if p.scope == "a"
    ] == [17]
    assert all(engine.swap.blocks[e] == b for e, b in save.blocks)


def test_a_block_handed_out_again_is_saved_before_the_forward_writes_it():
    engine = Engine(batched=True)
    a, save = _preempted_mid_decode(engine)
    queued = dict(engine.swap.queue)
    entry, block = save.blocks[3]
    assert entry in queued

    def overwrite():  # the step's forward writes the block's new owner's rows
        engine.swap.device[block] = "rewritten"

    engine.step(tokens=1, new_blocks=[block], work=overwrite)
    assert engine.swap.blocks[entry] == block  # copied before the forward
    assert entry in engine.swap.pumps[-1][0]
    while "a" in engine.scheduler._jobs:
        engine.step(tokens=1)
    assert all(engine.swap.blocks[e] == b for e, b in save.blocks)


def test_a_resume_completes_its_own_pending_save_before_loading():
    engine = Engine(batched=True)
    a, save = _preempted_mid_decode(engine)
    assert engine.swap.queue  # blocks still to copy
    a.num_computed_tokens = 0
    assert engine.admit(a) == 17  # the pending save's point
    meta, kv = engine.step(
        tokens=1, work=lambda: engine.swap.prefill("a", list(a.all_token_ids))
    )
    assert set(meta.loads["a"][1]) == {(e, j) for j, (e, _) in enumerate(save.blocks)}
    assert engine.swap.queue == []  # the load's entries were copied first
    assert ("a", "restored", 17) in kv.kv_connector_worker_meta.loads
    assert "a" not in engine.scheduler._jobs  # and the save completed in that step
    assert [
        p.position for p in engine.scheduler._points.values() if p.scope == "a"
    ] == [17]


def test_a_second_preemption_during_the_first_save_is_not_saved():
    engine = Engine(batched=True)
    a, save = _preempted_mid_decode(engine)
    a.num_computed_tokens = 17
    engine.scheduler.request_preempted(a, a.block_ids)
    meta, _ = engine.step(preempted=["a"], tokens=1)
    assert meta.saves == [] and engine.scheduler.stats["skipped"] == 1
    while "a" in engine.scheduler._jobs:
        engine.step(tokens=1)
    assert [
        p.position for p in engine.scheduler._points.values() if p.scope == "a"
    ] == [17]


def _scoped(engine, req_id):
    return [p.position for p in engine.scheduler._points.values() if p.scope == req_id]


def test_a_speculative_step_trimmed_at_the_end_saves_before_the_last_token():
    """vLLM trims a speculative step's tokens at max_tokens or a stop token
    without lowering num_computed_tokens: the save is at all but the last token,
    where the model settles its pass, and that point serves the next turn."""
    engine = Engine()
    turn1 = list(range(100, 110))
    a = FakeRequest("a1", turn1)
    engine.admit(a)
    engine.step(work=lambda: engine.swap.prefill("a1", turn1))
    a.all_token_ids += [7, 8, 9]  # 7 from the prefill, a pass of 4 rows cut to 8, 9
    a.num_computed_tokens = len(turn1) + 4
    delay, _ = engine.scheduler.request_finished(a, a.block_ids)
    meta, _ = engine.step(finished=["a1"])
    assert delay is True
    assert [(s.position, s.token_crc) for s in meta.saves] == [
        (12, token_crc(a.all_token_ids[:12]))
    ]
    assert sorted(p.position for p in engine.scheduler._points.values()) == [9, 12]
    assert engine.admit(FakeRequest("a2", a.all_token_ids + [50, 51])) == 12


def test_a_next_turn_loads_its_last_turn_while_that_save_still_copies():
    """At B>1 a conversation's next turn can be scheduled before its finished
    turn's blocks are all on the host (they trickle a block a step). It loads
    that turn's prompt-end point anyway: the worker copies the entries the load
    reads first. Without it the turn fell back to an older point (or none) and
    prefilled the last turn again."""
    engine = Engine(batched=True)
    engine.swap.per_step = 1
    turn1 = list(range(700, 717))  # 17 tokens: points at 16 and 17
    a = FakeRequest("a1", turn1)
    engine.admit(a)
    engine.step(work=lambda: engine.swap.prefill("a1", turn1))
    a.all_token_ids += [1, 2, 3]
    a.num_computed_tokens = len(a.all_token_ids) - 1
    delay, _ = engine.scheduler.request_finished(a, a.block_ids)
    meta, _ = engine.step(finished=["a1"], tokens=1)
    assert delay is True
    (save,) = meta.saves
    assert "a1" in engine.scheduler._jobs and engine.swap.queue  # still copying
    assert engine.scheduler._points == {}  # nothing indexed yet
    turn2 = a.all_token_ids + [60, 61, 62]
    b = FakeRequest("a2", turn2)
    assert engine.admit(b) == 17  # the finishing turn's extends point
    meta, kv = engine.step(
        tokens=1, work=lambda: engine.swap.prefill("a2", list(turn2))
    )
    loaded = {e for e, _ in meta.loads["a2"][1]}
    assert loaded == {e for e, _ in save.blocks[:5]}
    assert not loaded & {e for e, _ in engine.swap.queue}  # copied before the load
    assert ("a2", "restored", 17) in kv.kv_connector_worker_meta.loads
    while "a1" in engine.scheduler._jobs:
        engine.step(tokens=1)
    assert sorted(p.position for p in engine.scheduler._points.values()) == [16, 17]
    assert engine.scheduler._finishing_keys == {}
    # another conversation's tokens never match it
    assert engine.scheduler.get_num_new_matched_tokens(
        FakeRequest("x", list(range(900, 930))), 0
    ) == (0, False)
