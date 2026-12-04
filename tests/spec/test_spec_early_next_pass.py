# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""The early-next-pass gate (``vllm_tt_plugin.early_next_pass``).

A model declaring ``supports_early_next_pass`` gets the gate on an
``argmax_ids`` verify; the gate answers ``None`` only when the engine's next
step is certain to be the verify of the same requests: no stop, no length
cap within a block, nothing queued for the engine core, nothing waiting or
paused in the scheduler, and room in the KV pool. Each refusal names its
reason.
"""

import queue
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.sched.interface import PauseState

from tests.spec.test_spec_inputs import (
    _add_decoding_request,
    _batch,
    _decode,
    _drafts,
    _fake_runner,
    _submit,
)
from vllm_tt_plugin import early_next_pass
from vllm_tt_plugin.early_next_pass import EarlyNextPassGate
from vllm_tt_plugin.scheduler import TTScheduler, TTSchedulingMode
from vllm_tt_plugin.spec_decode import VerifyOutput

WIDTH = 5  # one token and four drafts


def _request(
    req_id, *, outputs=10, prompt=20, max_tokens=100, eos=7, stops=(), **params
):
    sampling = SimpleNamespace(
        eos_token_id=eos,
        stop_token_ids=list(stops),
        repetition_detection=params.get("repetition_detection"),
        logprobs=params.get("logprobs"),
        prompt_logprobs=None,
    )
    return SimpleNamespace(
        request_id=req_id,
        sampling_params=sampling,
        num_output_tokens=outputs,
        num_tokens=prompt + outputs,
        max_tokens=max_tokens,
        use_structured_output=params.get("structured", False),
        is_prefill_chunk=False,
    )


def _scheduler(requests, *, free_blocks=100, max_model_len=1000):
    """A ``TTScheduler`` with only the state the gate reads."""
    scheduler = object.__new__(TTScheduler)
    scheduler.requests = {request.request_id: request for request in requests}
    scheduler.running = list(requests)
    scheduler.waiting = []
    scheduler.kv_holding_waiting = []
    scheduler._forced_mode = TTSchedulingMode.DEFAULT
    scheduler._pause_state = PauseState.UNPAUSED
    scheduler._deferred_prefill = None
    scheduler._pending_forced_reset_discard_counts = {}
    scheduler.scheduler_config = SimpleNamespace(async_scheduling=False)
    scheduler.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1)
    )
    scheduler.max_model_len = max_model_len
    scheduler.kv_cache_config = SimpleNamespace(kv_cache_groups=[object(), object()])
    scheduler.kv_cache_manager = SimpleNamespace(
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: free_blocks)
    )
    return scheduler


class _Core(SimpleNamespace):
    """An engine core stand-in (hashable: the registry is a weak set)."""

    __hash__ = object.__hash__
    __eq__ = object.__eq__


@pytest.fixture
def engine(monkeypatch):
    """One registered engine core holding requests ``a`` (row 0) and ``b`` (row 1)."""
    monkeypatch.setattr(early_next_pass, "_ENGINE_CORES", set())
    core = _Core(
        input_queue=queue.Queue(),
        aborts_queue=queue.Queue(),
        batch_queue=None,
        scheduler=_scheduler([_request("a"), _request("b")]),
    )
    early_next_pass.register_engine_core(core)
    return core


def _ask(emitted=None, *, rows=("a", "b"), live_rows=None):
    gate = EarlyNextPassGate(list(rows), live_rows, WIDTH)
    if emitted is None:
        emitted = {row: [1, 2] for row in range(len(rows))}
    return gate(emitted)


def test_a_steady_step_may_start_the_next_verify(engine):
    assert _ask() is None


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda core: core.input_queue.put(("ADD", None)), "engine queue"),
        (lambda core: core.aborts_queue.put(["a"]), "engine queue"),
        (lambda core: setattr(core, "batch_queue", [1]), "batch queue"),
        (
            lambda core: setattr(
                core.scheduler.vllm_config.parallel_config, "data_parallel_size", 2
            ),
            "data parallel",
        ),
        (
            lambda core: setattr(
                core.scheduler.scheduler_config, "async_scheduling", True
            ),
            "async scheduling",
        ),
        (
            lambda core: setattr(
                core.scheduler, "_forced_mode", TTSchedulingMode.DECODE_ONLY
            ),
            "forced mode",
        ),
        (
            lambda core: setattr(core.scheduler, "_pause_state", PauseState.PAUSED_NEW),
            "paused",
        ),
        (lambda core: core.scheduler.waiting.append(_request("w")), "pending prefill"),
        (
            lambda core: core.scheduler.kv_holding_waiting.append(_request("w")),
            "pending prefill",
        ),
        (
            lambda core: setattr(core.scheduler.running[1], "is_prefill_chunk", True),
            "pending prefill",
        ),
        (
            lambda core: setattr(core.scheduler, "_deferred_prefill", object()),
            "deferred prefill",
        ),
        (
            lambda core: setattr(
                core.scheduler, "_pending_forced_reset_discard_counts", {"a": 1}
            ),
            "forced reset",
        ),
        (lambda core: core.scheduler.running.pop(), "running set"),
        (
            lambda core: setattr(
                core.scheduler,
                "kv_cache_manager",
                SimpleNamespace(
                    block_pool=SimpleNamespace(get_num_free_blocks=lambda: 7)
                ),
            ),
            "kv blocks",
        ),
    ],
)
def test_anything_that_can_change_the_next_schedule_refuses(engine, change, reason):
    change(engine)
    assert _ask() == reason


@pytest.mark.parametrize(
    "request_,emitted,reason",
    [
        (_request("a"), [1, 7], "stop token"),  # eos
        (_request("a", stops=(3,)), [3, 4], "stop token"),
        (_request("a", outputs=93, max_tokens=100), [1, 2], "max_tokens"),
        (_request("a", outputs=92, max_tokens=100), [1, 2], None),
        (_request("a", outputs=10, prompt=982), [1, 2], "max_model_len"),
        (_request("a", outputs=10, prompt=981), [1, 2], None),
        (_request("a", repetition_detection=object()), [1, 2], "repetition detection"),
        (_request("a", logprobs=2), [1, 2], "logprobs"),
        (_request("a", structured=True), [1, 2], "structured output"),
        (_request("a", eos=None), [1, 2], None),
    ],
)
def test_a_row_that_may_finish_refuses(engine, request_, emitted, reason):
    scheduler = engine.scheduler
    scheduler.requests["a"] = request_
    scheduler.running[0] = request_
    assert _ask({0: emitted, 1: [5]}) == reason


def test_rows_map_through_live_rows_and_must_all_answer(engine):
    # a lane decode: requests at their slots, padding between
    assert _ask({3: [1], 1: [2]}, rows=("a", "b"), live_rows=(3, 1)) is None
    assert _ask({0: [1]}, rows=("a", "b")) == "rows"
    engine.scheduler.requests["b"] = _request("b", stops=(9,))
    assert _ask({3: [1], 1: [9]}, rows=("a", "b"), live_rows=(3, 1)) == "stop token"


def test_without_its_engine_core_the_gate_refuses(engine, monkeypatch):
    monkeypatch.setattr(early_next_pass, "_ENGINE_CORES", set())
    assert _ask() == "engine core"
    early_next_pass.register_engine_core(engine)
    other = _Core(scheduler=SimpleNamespace(requests={"a": 1, "b": 2}))
    early_next_pass.register_engine_core(other)  # two engines hold the ids: ambiguous
    assert _ask() == "engine core"


def test_a_non_tt_scheduler_refuses(engine):
    engine.scheduler = SimpleNamespace(
        requests=engine.scheduler.requests,
        vllm_config=engine.scheduler.vllm_config,
    )
    assert _ask() == "scheduler"


def test_the_gate_answers_once():
    gate = EarlyNextPassGate(["a"], None, WIDTH)
    gate({0: [1]})
    with pytest.raises(RuntimeError, match="once per submission"):
        gate({0: [1]})


def test_the_registry_records_the_engine_core_at_its_busy_loop(monkeypatch):
    import vllm.v1.engine.core as engine_core

    monkeypatch.setattr(early_next_pass, "_ENGINE_CORES", set())
    calls = []

    def run_busy_loop(self):
        calls.append(self)

    monkeypatch.setattr(engine_core.EngineCoreProc, "run_busy_loop", run_busy_loop)
    early_next_pass.install_engine_core_registry()
    early_next_pass.install_engine_core_registry()  # idempotent
    core = object.__new__(engine_core.EngineCoreProc)
    engine_core.EngineCoreProc.run_busy_loop(core)
    assert calls == [core] and {core} == early_next_pass._ENGINE_CORES


def _verify_model(capabilities):
    calls = []

    class Model:
        decode_input_update_contract = 1
        model_capabilities = {"supports_async_decode": False, **capabilities}

        def decode_forward(self, **kwargs):
            calls.append(kwargs)
            return VerifyOutput(
                spec_mode=kwargs["spec_mode"],
                argmax_ids=torch.zeros(kwargs["tokens"].shape, dtype=torch.int32),
            )

    return Model(), calls


@pytest.mark.parametrize("declared", [True, False])
def test_a_declaring_model_gets_the_gate_on_an_argmax_ids_verify(declared):
    batch = _batch()
    requests = {req_id: _add_decoding_request(batch, req_id) for req_id in ("a", "b")}
    runner = _fake_runner(batch, requests)
    model_input = _decode(runner, "a", "b", drafts=_drafts(a=[11, 12, 13], b=[21]))
    assert model_input.spec_mode == "argmax_ids"
    model, calls = _verify_model({"supports_early_next_pass": True} if declared else {})

    _submit(runner, model, model_input)

    gate = calls[0].get("early_next_pass")
    if not declared:
        assert gate is None
        return
    assert isinstance(gate, EarlyNextPassGate)
    rows = (
        range(len(model_input.row_req_ids))
        if model_input.live_rows is None
        else model_input.live_rows
    )
    assert gate.req_id_of_row == dict(zip(rows, model_input.row_req_ids))
    assert gate.width == model_input.input_tokens.shape[-1]
