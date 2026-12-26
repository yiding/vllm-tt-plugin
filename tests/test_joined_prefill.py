# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Short prompts of a model that declares ``joined_prefill_limits`` share a
prefill step. Driven through the real vLLM scheduler."""

import logging
import random
from types import SimpleNamespace

import pytest
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import Request, RequestStatus

from tests.test_mamba_state_lifecycle import BLOCK_SIZE, _Harness, _prompt
from tests.test_one_prefill_per_step import (
    CHUNK,
    _ChunkModel,
    _prefilling,
    _request,
    _scheduler,
    _step,
    _WholeSequenceModel,
)
from tests.test_prefill_hint import _Hint
from vllm_tt_plugin import prefill_hint
from vllm_tt_plugin import scheduler as scheduler_module
from vllm_tt_plugin.config import (
    get_tt_joined_prefill_limits,
    store_tt_joined_prefill_limits,
)
from vllm_tt_plugin.prefill_join import PLAIN, REASONING, STRUCTURED, first_token_kind


def _model(prompts=4, tokens=200, **more):
    class Model:
        model_capabilities = {
            **_WholeSequenceModel.model_capabilities,
            "joined_prefill_limits": {"prompts": prompts, "tokens": tokens},
            **more,
        }

    return Model


@pytest.fixture(autouse=True)
def _no_model_left():
    yield
    prefill_hint.register_prefill_hint(None)


def _add(scheduler, **lengths):
    for name, length in lengths.items():
        scheduler.add_request(_request(name, length))


def _budget(scheduler, tokens):
    scheduler.max_num_scheduled_tokens = tokens
    scheduler.scheduler_config.max_num_batched_tokens = tokens


def test_short_prompts_share_a_step_whole():
    scheduler = _scheduler(_model(), max_num_seqs=4)
    _add(scheduler, A=50, B=60, C=70)
    assert _step(scheduler) == {"A": 50, "B": 60, "C": 70}
    assert len(scheduler.running) == 3 and not scheduler.waiting


def test_a_joined_prompt_may_be_longer_than_a_chunk():
    scheduler = _scheduler(_model(tokens=2 * CHUNK), max_num_seqs=4)
    _add(scheduler, A=CHUNK + 20, B=30)
    assert _step(scheduler) == {"A": CHUNK + 20, "B": 30}


def test_the_model_s_limits_bound_the_group_and_nothing_overtakes():
    scheduler = _scheduler(_model(prompts=2, tokens=200), max_num_seqs=4)
    _add(scheduler, A=10, B=10, C=10)
    assert _prefilling(_step(scheduler)) == ["A", "B"]
    scheduler = _scheduler(_model(tokens=100), max_num_seqs=4)
    _add(scheduler, A=60, B=60, C=10)
    # B does not fit beside A; C would, but does not overtake B.
    assert _prefilling(_step(scheduler)) == ["A"]
    grants = []
    for _ in range(4):
        grants += [_prefilling(_step(scheduler))]
    assert ["B", "C"] in grants


def test_free_places_bound_the_group():
    scheduler = _scheduler(_model(), max_num_seqs=3)
    _add(scheduler, D=10)
    _step(scheduler)
    _add(scheduler, A=10, B=10, C=10)
    joined = next(p for p in (_prefilling(_step(scheduler)) for _ in range(4)) if p)
    assert joined == ["A", "B"]


def test_short_prompts_wait_while_a_long_one_is_under_way():
    scheduler = _scheduler(_model(), max_num_seqs=4)
    _add(scheduler, D=16)
    _step(scheduler)
    _add(scheduler, L=3 * CHUNK)
    order = []
    for i in range(12):
        order.append(_prefilling(_step(scheduler)))
        if i == 1:
            _add(scheduler, A=10, B=10)
    assert [p for p in order if p] == [["L"]] * 3 + [["A", "B"]]


def test_the_model_s_count_decides_with_a_long_cached_history():
    model = _Hint(cached=900)  # (the registry holds it weakly)
    prefill_hint.register_prefill_hint(model)
    scheduler = _scheduler(_model(tokens=100), max_num_seqs=4)
    _add(scheduler, A=930, B=940)
    assert _step(scheduler) == {"A": 930, "B": 940}
    # Without the hint vLLM's count holds them apart.
    prefill_hint.register_prefill_hint(None)
    scheduler = _scheduler(_model(tokens=100), max_num_seqs=4)
    _add(scheduler, A=930, B=940)
    assert _prefilling(_step(scheduler)) == ["A"]


def test_the_step_budget_bounds_the_group():
    model = _Hint(cached=900)  # (the registry holds it weakly)
    prefill_hint.register_prefill_hint(model)
    scheduler = _scheduler(_model(tokens=200), max_num_seqs=4)
    _budget(scheduler, 1900)
    _add(scheduler, A=930, B=940, C=950)
    assert _prefilling(_step(scheduler)) == ["A", "B"]


def test_requests_are_asked_about_only_as_far_as_the_walk_goes():
    model = _Hint()
    prefill_hint.register_prefill_hint(model)
    scheduler = _scheduler(_model(tokens=100), max_num_seqs=8)
    _add(scheduler, A=60, B=61, C=62, D=63)
    assert _prefilling(_step(scheduler)) == ["A"]
    assert [len(t) for t in model.asked] == [60, 61]
    # The same objects when the step comes again.
    first = model.asked[1]
    model.asked.clear()
    while not model.asked:
        _step(scheduler)
    assert model.asked[0] is first


def _with(request, **fields):
    for name, value in fields.items():
        setattr(request, name, value)
    return request


@pytest.mark.parametrize(
    "alter",
    [
        lambda r: _with(r, num_preemptions=1),
        lambda r: _with(r, status=RequestStatus.PREEMPTED),
        lambda r: setattr(r.sampling_params, "presence_penalty", 0.5),
        lambda r: setattr(r.sampling_params, "logprobs", 1),
        lambda r: setattr(r.sampling_params, "logit_bias", {3: 1.0}),
        lambda r: setattr(r.sampling_params, "min_p", 0.1),
        lambda r: setattr(r.sampling_params, "min_tokens", 2),
    ],
)
def test_a_prompt_with_its_own_needs_goes_alone(alter):
    scheduler = _scheduler(_model(), max_num_seqs=4)
    odd = _request("B", 10)
    alter(odd)
    _add(scheduler, A=10)
    scheduler.add_request(odd)
    _add(scheduler, C=10, D=10)
    assert _prefilling(_step(scheduler)) == ["A"]


def test_the_kinds_of_first_token():
    plain = _request("P", 8)
    config = _scheduler(_model()).vllm_config
    manager = SimpleNamespace(_get_constraint_start=lambda r, d: r.starts)

    def kind(request, top_k=None):
        return first_token_kind(request, config, top_k, manager)

    assert kind(plain) == PLAIN
    structured = _request("S", 8)
    structured.sampling_params.structured_outputs = StructuredOutputsParams(regex="a")
    structured.structured_output_request = object()
    structured.starts = 0
    assert kind(structured) == STRUCTURED
    structured.starts = 1
    assert kind(structured) == REASONING
    sampled = _request("T", 8)
    sampled.sampling_params = SamplingParams(temperature=1.0, top_k=50)
    assert kind(sampled) == PLAIN
    assert kind(sampled, top_k=32) is None
    config.additional_config["tt"] = {"seeded_sampling_policy": "host"}
    sampled.sampling_params.seed = 7
    assert kind(sampled) is None


def test_only_one_kind_shares_a_step(monkeypatch):
    kinds = {"A": PLAIN, "B": PLAIN, "C": STRUCTURED, "D": STRUCTURED}
    monkeypatch.setattr(
        "vllm_tt_plugin.scheduler.first_token_kind",
        lambda request, *a: kinds[request.request_id],
    )
    scheduler = _scheduler(_model(), max_num_seqs=4)
    _add(scheduler, A=10, B=10, C=10, D=10)
    steps = [_prefilling(_step(scheduler)) for _ in range(4)]
    assert [s for s in steps if s] == [["A", "B"], ["C", "D"]]


def test_a_request_whose_grammar_compiles_is_passed_over():
    scheduler = _scheduler(_model(), max_num_seqs=4)
    slow = _request("S", 10)
    slow.structured_output_request = SimpleNamespace(grammar=None)
    slow.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    _add(scheduler, A=10)
    scheduler.add_request(slow)
    _add(scheduler, B=10)
    assert _prefilling(_step(scheduler)) == ["A", "B"]
    assert "S" in scheduler.requests


@pytest.mark.parametrize("level", [logging.INFO, logging.DEBUG])
def test_a_debug_line_says_who_starts_and_who_waits(level, monkeypatch):
    lines = []
    monkeypatch.setattr(scheduler_module.logger, "level", level)
    scheduler_module.logger.manager._clear_cache()
    monkeypatch.setattr(
        scheduler_module.logger, "debug", lambda text, *args: lines.append(text % args)
    )
    scheduler = _scheduler(_model())
    _add(scheduler, a=50, b=60, c=150)
    _step(scheduler)
    monkeypatch.undo()
    scheduler_module.logger.manager._clear_cache()
    if level == logging.INFO:
        assert lines == []
        return
    (line,) = lines
    starts, waits = line.split("starts ")[1].split(", waits ")
    assert [x.split()[0] for x in starts.strip("[]").split(", ")] == ["a", "b"]
    assert waits.startswith("[c rendered ") and " queued " in waits
    assert "compiling" not in line


def test_a_request_the_walk_did_not_choose_gets_nothing():
    """vLLM reaches one that became ready after the walk: it waits."""
    scheduler = _scheduler(_model(), max_num_seqs=4)
    _add(scheduler, A=10, X=10, B=10)
    scheduler._choose_joined_prompts = lambda free: ["A", "B"]
    assert _prefilling(_step(scheduler)) == ["A"]
    assert not scheduler.requests["X"].is_prefill_chunk
    assert scheduler.requests["X"].num_computed_tokens == 0


def test_aborting_one_member_leaves_the_others_alone():
    """The client of B goes while the joined step runs: the engine handles the
    abort before it commits the step's output."""
    scheduler = _scheduler(_model(), max_num_seqs=4)
    _add(scheduler, A=10, B=11, C=12)
    out = scheduler.schedule()
    assert sorted(out.num_scheduled_tokens) == ["A", "B", "C"]
    scheduler.finish_requests("B", RequestStatus.FINISHED_ABORTED)
    from vllm.v1.outputs import ModelRunnerOutput

    ids = list(out.num_scheduled_tokens)
    outputs = scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={r: i for i, r in enumerate(ids)},
            sampled_token_ids=[[5], [6], [7]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    tokens = {
        o.request_id: list(o.new_token_ids)
        for client in outputs.values()
        for o in client.outputs
        if o.new_token_ids
    }
    assert tokens == {"A": [5], "C": [7]}
    assert [r.request_id for r in scheduler.running] == ["A", "C"]
    rows = _step(scheduler)
    assert sorted(rows) == ["A", "C"] and all(n < 0 for n in rows.values())


def _trace(model_class, seed):
    """The schedules of a random mix of arrivals, with no hint."""
    rng = random.Random(seed)
    scheduler = _scheduler(model_class, max_num_seqs=3)
    trace, n = [], 0
    for _ in range(60):
        while n < 14 and rng.random() < 0.4:
            length = rng.choice([5, 20, 40, CHUNK, 3 * CHUNK + 9])
            request = _request(f"R{n}", length, max_tokens=rng.randint(1, 6))
            scheduler.add_request(request)
            n += 1
        if scheduler.requests:
            trace.append(_step(scheduler))
    return trace


@pytest.mark.parametrize("base", [_WholeSequenceModel, _ChunkModel])
@pytest.mark.parametrize("seed", range(6))
def test_without_the_capability_nothing_changes(base, seed, monkeypatch):
    """The same schedules with the new paths cut out, and none of them used."""
    got = _trace(base, seed)
    monkeypatch.setattr(
        "vllm_tt_plugin.scheduler.TTScheduler._choose_joined_prompts",
        lambda self, free: [],
    )
    monkeypatch.setattr(
        "vllm_tt_plugin.scheduler.TTScheduler._skip_cached_chunks",
        lambda self, request, start, grant: grant,
    )
    assert got == _trace(base, seed)
    if base is _WholeSequenceModel:
        assert all(len(_prefilling(rows)) <= 1 for rows in got)


def test_a_model_with_plain_chunks_is_not_restricted():
    """Several prompts may share its steps anyway; the capability adds nothing."""

    class Model:
        model_capabilities = {
            **_ChunkModel.model_capabilities,
            "joined_prefill_limits": {"prompts": 2, "tokens": 1},
        }

    assert [_trace(Model, s) for s in range(4)] == [
        _trace(_ChunkModel, s) for s in range(4)
    ]


@pytest.mark.parametrize(
    "limits",
    [
        {},
        {"prompts": 4},
        {"prompts": 1, "tokens": 10},
        {"prompts": 4, "tokens": 0},
        {"prompts": True, "tokens": 10},
        {"prompts": 4, "tokens": 10.0},
        {"prompts": 4, "tokens": 10, "rows": 1},
        7,
    ],
)
def test_a_malformed_declaration_is_refused(limits):
    with pytest.raises(ValueError, match="joined_prefill_limits"):
        store_tt_joined_prefill_limits(
            SimpleNamespace(additional_config={}), {"joined_prefill_limits": limits}
        )


def test_the_declaration_is_stored():
    config = _scheduler(_model(3, 77, max_device_top_k=32)).vllm_config
    assert get_tt_joined_prefill_limits(config) == {
        "prompts": 3,
        "tokens": 77,
        "max_device_top_k": 32,
    }
    assert get_tt_joined_prefill_limits(_scheduler(_ChunkModel).vllm_config) is None


# -- a model with recurrent state in MambaSpec blocks and vLLM's prefix cache


def _recurrent_scheduler(limits=None, one_prompt=True):
    scheduler = _Harness(400, 4 * BLOCK_SIZE, mode="align").scheduler
    scheduler._one_prefill_per_step = one_prompt
    if limits:
        scheduler._joined_prefill_limits = {**limits, "max_device_top_k": None}
    return scheduler


def _tokens(request_id, tokens, max_tokens=4):
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    params.update_from_generation_config({}, eos_token_id=2)
    init_none_hash(sha256)
    return Request(
        request_id=request_id,
        prompt_token_ids=list(tokens),
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )


def _drain(scheduler):
    trace = []
    while scheduler.requests:
        trace.append(_step(scheduler))
        assert len(trace) < 200
    return trace


def test_vllm_s_prefix_cache_counts_without_a_hook():
    limits = {"prompts": 4, "tokens": 100}
    scheduler = _recurrent_scheduler(limits)
    texts = [_prompt(seed, 2 * BLOCK_SIZE + 300) for seed in range(3)]
    for i, text in enumerate(texts):
        scheduler.add_request(_tokens(f"T{i}", text))
    _drain(scheduler)
    # Follow-ups with 40 tokens past the last saved state share a step.
    for i, text in enumerate(texts[:2]):
        scheduler.add_request(_tokens(f"F{i}", text[: 2 * BLOCK_SIZE] + [9] * 40))
    assert _step(scheduler) == {"F0": 40, "F1": 40}
    _drain(scheduler)
    # One whose rest crosses a state boundary takes two steps: it goes alone.
    scheduler._joined_prefill_limits["tokens"] = 4 * BLOCK_SIZE
    scheduler.add_request(_tokens("G0", texts[0][:2048] + [8] * 1100))
    scheduler.add_request(_tokens("G1", texts[1][:2048] + [8] * 30))
    assert _step(scheduler) == {"G0": BLOCK_SIZE}


@pytest.mark.parametrize("one_prompt", [True, False])
@pytest.mark.parametrize("seed", range(3))
def test_recurrent_models_without_the_capability_keep_their_schedules(
    seed, one_prompt, monkeypatch
):
    def run():
        rng = random.Random(seed)
        scheduler = _recurrent_scheduler(one_prompt=one_prompt)
        texts = [_prompt(s, 5000) for s in range(3)]
        trace, n = [], 0
        while n < 10 or scheduler.requests:
            if n < 10 and rng.random() < 0.5:
                text = rng.choice(texts)[: rng.randrange(1, 5000)]
                new = [rng.randrange(10, 99) for _ in range(rng.randrange(1, 60))]
                scheduler.add_request(_tokens(f"R{n}", text + new))
                n += 1
            if scheduler.requests:
                trace.append(_step(scheduler))
        return trace

    got = run()
    monkeypatch.setattr(
        "vllm_tt_plugin.scheduler.TTScheduler._choose_joined_prompts",
        lambda self, free: [],
    )
    monkeypatch.setattr(
        "vllm_tt_plugin.scheduler.TTScheduler._skip_cached_chunks",
        lambda self, request, start, grant: grant,
    )
    assert got == run()
