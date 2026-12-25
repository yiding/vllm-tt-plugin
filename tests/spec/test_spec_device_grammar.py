# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Structured output on a speculating launch whose device sampler takes masks.

A model declaring both ``supports_device_grammar`` and ``spec_ids_are_sampled``
is sent the verify with ``defer_device_sampling=True``, holds it until vLLM's
masks arrive, and draws every candidate column under that column's own grammar
row (DEVICE_GRAMMAR_CONTRACT.md section 3a). ``MaskedTarget`` does that over
``SampledTarget``'s rule, so its tokens can be compared with the host's masked
``logits`` walk over the same rule.
"""

from __future__ import annotations

import dataclasses
import re
from collections import Counter

import pytest
import torch
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput

import vllm_tt_plugin  # noqa: F401  (activates tt platform / ttnn import)
from vllm_tt_plugin import model_runner
from vllm_tt_plugin.async_decode import TTAsyncDecodeController
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.scheduler import set_tt_scheduler_output_field
from vllm_tt_plugin.spec_decode import (
    ACCEPT_MODE_ARGMAX_IDS,
    ACCEPT_MODE_LOGITS,
    VerifyOutput,
)
from vllm_tt_plugin.structured_output import TT_UNCONSTRAINED_STRUCTURED_REQ_IDS_ATTR

from . import sampled_sync_harness as harness
from . import test_spec_sampled_controls_runner as controls
from .fake_spec_model import make_fake_spec_model
from .sampled_target import SAMPLED_VOCAB_SIZE, SampledTarget, rule_logits
from .test_spec_platform_integration import _run_hook, _speculative, _validate

WIDTH = 1 + harness.DRAFT_LEN
WORDS = SAMPLED_VOCAB_SIZE // 32
GREEDY = SamplingParams(
    temperature=0.0,
    ignore_eos=True,
    structured_outputs=StructuredOutputsParams(regex="x"),
)
SAMPLED = SamplingParams(
    temperature=1.0,
    ignore_eos=True,
    structured_outputs=StructuredOutputsParams(regex="x"),
)


def _unpack(words: torch.Tensor) -> torch.Tensor:
    bits = (words.unsqueeze(-1) >> torch.arange(32)) & 1
    return bits.reshape(*words.shape[:-1], -1).bool()


class MaskedTarget(SampledTarget):
    """``SampledTarget`` whose ids are the device's draws, masks applied."""

    accept_modes = (ACCEPT_MODE_ARGMAX_IDS,)
    supports_narrow_decode = True
    model_capabilities = {
        "supports_spec_decode": True,
        "spec_requirements": [],
        "supports_sample_on_device": True,
        "supports_device_grammar": True,
        "spec_ids_are_sampled": True,
        "supports_early_next_pass": True,
    }

    def __init__(self) -> None:
        super().__init__()
        self.pending = None
        self.calls: list[tuple] = []  # (spec_mode, deferred) per decode
        self.masks: list[torch.Tensor | None] = []
        self.kwargs: list[dict] = []
        self.hidden = None
        self.generator = torch.Generator().manual_seed(0)

    def _draw(self, logits, sampling_params, mask):
        if mask is not None:
            logits = logits.masked_fill(~_unpack(mask), float("-inf"))
        ids = logits.argmax(dim=-1)
        for row, temperature in enumerate(list(sampling_params.temperature)):
            if temperature:
                ids[row] = torch.multinomial(
                    torch.softmax(logits[row], -1), 1, generator=self.generator
                )[:, 0]
        return ids.to(torch.int32)

    def _finish(self, spec_mode, logits, sampling_params, mask):
        ids = self._draw(logits, sampling_params, mask)
        if spec_mode is None:
            self.hidden = None
            return ids
        self.hidden = object()
        return VerifyOutput(spec_mode=spec_mode, argmax_ids=ids, hidden=self.hidden)

    def decode_forward(self, tokens, start_pos, spec_mode=None, **kwargs):
        assert self.pending is None, "a second decode over a pending payload"
        rows = int(tokens.shape[0])
        deferred = kwargs.get("defer_device_sampling", False)
        self.calls.append((spec_mode, deferred))
        self.kwargs.append(kwargs)
        logits = rule_logits(tokens.reshape(rows, -1), start_pos.reshape(rows, -1))
        if deferred:
            assert "sampling_params" not in kwargs
            self.pending = (spec_mode, logits)
            return self.pending
        if "sampling_params" not in kwargs:
            return logits
        return self._finish(spec_mode, logits, kwargs["sampling_params"], None)

    def sample_deferred_decode(self, payload, *, sampling_params, grammar_bitmask):
        assert payload is self.pending
        self.pending = None
        self.masks.append(grammar_bitmask)
        spec_mode, logits = payload
        mask = grammar_bitmask
        if mask is not None and mask.dim() == 2:
            mask = mask.unsqueeze(1)
        return self._finish(spec_mode, logits, sampling_params, mask)

    def process_decode_output_host(self, tt_out, is_tokens=False):
        return tt_out


def _runner(model=None, *, k: int = harness.DRAFT_LEN, grammar: bool = True):
    runner = controls._runner(model or MaskedTarget(), k)
    del runner.check_perform_device_sampling
    runner.check_perform_device_sampling = (
        TTModelRunner.check_perform_device_sampling.__get__(runner)
    )
    runner.sample_on_device_mode = "all"
    runner.supports_device_grammar = grammar
    runner.supports_topk_logprobs = False
    runner.seeded_sampling_policy = None
    runner.num_devices = 1
    runner.model_config.logits_processors = None
    runner.scheduler_config = type("S", (), {"async_scheduling": False})()
    runner.async_decode = TTAsyncDecodeController(runner)
    return runner


def _step(runner, *req_ids, drafts=None, unconstrained=frozenset()):
    """``execute_model`` then ``sample_tokens``, as the synchronous engine calls
    them; returns the model input and the committed ids."""
    drafts = dict(drafts or {})
    structured = [
        r
        for r in req_ids
        if runner.requests[r].sampling_params.structured_outputs is not None
        and r not in unconstrained
    ]
    for r in structured:
        if r in drafts:
            drafts[r] = controls._validated(harness._output(runner, r), drafts[r])
    model_input = harness._build(
        runner, *req_ids, drafts=drafts, unconstrained=unconstrained
    )
    grammar = None
    if structured:
        rows = [
            controls._scheduler_rows(harness._output(runner, r), drafts.get(r, []))
            for r in structured
        ]
        grammar = controls.GrammarOutput(structured, torch.cat(rows).numpy())
    fwd = runner._forward_with_model_input(model_input)
    output = runner._finish_front_packed_sync(grammar, fwd=fwd)
    return model_input, {
        r: list(output.sampled_token_ids[output.req_id_to_index[r]]) for r in req_ids
    }


def _obeys(tokens: list[int]) -> bool:
    return all(controls._grammar_allows(tokens[:i], t) for i, t in enumerate(tokens))


def _run(runner, count, *req_ids, wrong=0):
    accepted = 0
    index = 0
    while any(len(harness._output(runner, r)) < count for r in req_ids):
        drafts = {r: harness._argmax_drafts(runner, r) for r in req_ids}
        if wrong and index % 2:
            for d in drafts.values():
                d[wrong - 1] = (d[wrong - 1] + 1) % SAMPLED_VOCAB_SIZE
        index += 1
        _, committed = _step(runner, *req_ids, drafts=drafts)
        accepted += sum(len(c) - 1 for c in committed.values())
    return accepted


@pytest.mark.parametrize("wrong", [0, 1, 2, 3])
@pytest.mark.parametrize("first", [1, 5, 9])
def test_a_greedy_grammar_request_commits_the_host_walk_s_tokens(first, wrong):
    reference, _ = controls._run_plain(GREEDY, 30, first)
    runner = _runner()
    harness._add_request(runner, "r", GREEDY, first)
    accepted = _run(runner, 30, "r", wrong=wrong)
    assert harness._output(runner, "r")[:30] == reference
    assert _obeys(reference)
    model = runner.model
    # every step held its verify for the masks, one mask row per column
    assert all(deferred for _, deferred in model.calls)
    wide = [m for (mode, _), m in zip(model.calls, model.masks) if mode is not None]
    assert wide and all(m.shape == (harness.MAX_NUM_REQS, WIDTH, WORDS) for m in wide)
    assert all(m.dtype == torch.int32 for m in model.masks)
    if not wrong:
        assert accepted > 0


def test_the_masks_follow_the_drafts_and_pad_with_all_ones():
    """Row ``[b, j]`` is the grammar after draft ``j``; a column past the
    request's scheduled drafts, a plain row and a padding row are all ones."""
    runner = _runner()
    harness._add_request(runner, "p", harness.GREEDY, 3)
    harness._add_request(runner, "s", GREEDY, 1)
    _step(runner, "p", "s")
    history = harness._output(runner, "s")
    drafts = {"p": harness._argmax_drafts(runner, "p"), "s": []}
    state = list(history)
    for _ in range(2):  # two drafts the grammar allows, of a possible three
        token = next(
            t for t in range(SAMPLED_VOCAB_SIZE) if controls._grammar_allows(state, t)
        )
        drafts["s"].append(token)
        state.append(token)
    model_input, _ = _step(runner, "p", "s", drafts=drafts)
    assert model_input.spec_mode == ACCEPT_MODE_ARGMAX_IDS
    assert model_input.num_valid_drafts.tolist()[:2] == [3, 2]
    mask = runner.model.masks[-1]
    rows = {r: runner.input_batch.req_id_to_index[r] for r in ("p", "s")}
    for column in range(3):
        allowed = controls._allowlist(history + drafts["s"][:column]).bool()
        assert torch.equal(_unpack(mask[rows["s"], column]), allowed)
    assert bool((mask[rows["s"], 3] == -1).all())
    assert bool((mask[rows["p"]] == -1).all())
    assert bool((mask[2:] == -1).all())


def test_a_sampled_grammar_request_speculates_and_never_leaves_its_grammar():
    counts: Counter = Counter()
    accepted = 0
    for first in range(1, 9):
        runner = _runner()
        runner.model.generator.manual_seed(first)
        harness._add_request(runner, "s", SAMPLED, first)
        harness._add_request(runner, "p", harness.GREEDY, first)
        accepted += _run(runner, 60, "s", "p")
        tokens = harness._output(runner, "s")
        assert _obeys(tokens)
        counts.update(runner.model.calls)
        # the plain neighbour's tokens do not depend on the masks beside it
        plain = harness._output(runner, "p")
        assert plain == harness._run_plain(harness.GREEDY, len(plain), first)
    assert accepted > 0
    assert set(counts) == {(ACCEPT_MODE_ARGMAX_IDS, True), (None, True)} or set(
        counts
    ) == {(ACCEPT_MODE_ARGMAX_IDS, True)}


def test_a_held_verify_s_law_is_the_masked_target():
    """Fixed state, many steps: the two-token prefix follows the masked rule,
    whether the draft was accepted or replaced."""
    trials = 4000
    seen: Counter = Counter()
    model = MaskedTarget()
    for _ in range(trials // harness.MAX_NUM_REQS):
        runner = _runner(model)
        names = [f"r{i}" for i in range(harness.MAX_NUM_REQS)]
        for name in names:
            harness._add_request(runner, name, SAMPLED, 1)
        drafts = {r: harness._argmax_drafts(runner, r) for r in names}
        _, committed = _step(runner, *names, drafts=drafts)
        seen.update(c[0] for c in committed.values())
    runner = _runner(model)
    harness._add_request(runner, "r", SAMPLED, 1)
    token, position = harness._tail(runner, "r")
    law = torch.softmax(
        rule_logits(torch.tensor(token), torch.tensor(position)).masked_fill(
            ~controls._allowlist([]).bool(), float("-inf")
        ),
        -1,
    )
    assert abs(sum(seen.values()) - trials) == 0
    support = [t for t in range(SAMPLED_VOCAB_SIZE) if law[t] > 0]
    assert set(seen) <= set(support)
    chi2 = sum(
        (seen[t] - trials * float(law[t])) ** 2 / (trials * float(law[t]))
        for t in support
    )
    assert chi2 < 25  # at most 3 degrees of freedom: p < 2e-5


def test_a_request_still_reasoning_is_not_held():
    runner = _runner()
    harness._add_request(runner, "s", SAMPLED, 1)
    drafts = {"s": harness._argmax_drafts(runner, "s")}
    model_input, _ = _step(runner, "s", drafts=drafts, unconstrained=frozenset({"s"}))
    assert model_input.spec_mode == ACCEPT_MODE_ARGMAX_IDS
    assert not model_input.defer_device_sampling
    assert runner.model.calls == [(ACCEPT_MODE_ARGMAX_IDS, False)]
    # an immediate verify keeps its overlap hint, a held one never gets it
    assert "early_next_pass" in runner.model.kwargs[-1]
    _step(runner, "s", drafts={"s": harness._argmax_drafts(runner, "s")})
    assert runner.model.calls[-1][1] is True
    assert "early_next_pass" not in runner.model.kwargs[-1]


def _prefill(runner, *req_ids, unconstrained=frozenset()):
    """The model input of the step that prefills ``req_ids`` (one whole chunk)."""
    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens = dict.fromkeys(req_ids, harness.PROMPT_LEN)
    output.total_num_scheduled_tokens = harness.PROMPT_LEN * len(req_ids)
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=list(req_ids),
        resumed_req_ids=set(),
        new_token_ids=[[] for _ in req_ids],
        all_token_ids={},
        new_block_ids=[None for _ in req_ids],
        num_computed_tokens=[0 for _ in req_ids],
        num_output_tokens=[0 for _ in req_ids],
    )
    for req_id in req_ids:
        row = runner.input_batch.req_id_to_index[req_id]
        runner.input_batch.num_computed_tokens_cpu[row] = 0
    set_tt_scheduler_output_field(
        output, TT_UNCONSTRAINED_STRUCTURED_REQ_IDS_ATTR, frozenset(unconstrained)
    )
    model_input = TTModelRunner._prepare_model_inputs(runner, output, None)
    assert model_input.prompt_lens is not None
    return model_input


@pytest.mark.parametrize("neighbour", [None, "first", "last"])
def test_the_prefill_of_a_request_still_reasoning_announces_its_grammar(neighbour):
    """nc95, 2026-12-25: a ``choice`` request thinks first, so its prefill had no
    constrained token and was sampled on the device. The model took it for a
    plain request and refused the mask that came after the thinking, which
    stopped the engine for both streams."""
    runner = _runner()
    names = {None: ["s"], "first": ["p", "s"], "last": ["s", "p"]}[neighbour]
    for name in names:
        harness._add_request(runner, name, SAMPLED if name == "s" else harness.GREEDY)
    model_input = _prefill(runner, *names, unconstrained={"s"})
    assert not model_input.perform_device_sampling
    # nothing is masked and no mask is asked for: the scheduler fills none
    assert not model_input.structured_output_req_ids
    assert model_input.grammar_bitmask == [None]


@pytest.mark.parametrize("case", ["plain", "no speculation", "no device masks"])
def test_the_other_prefills_keep_the_device_sampler(case):
    """Only a speculating launch whose device takes masks reads the prefill as the
    announcement; a reasoning request elsewhere keeps the full-speed one."""
    runner = _runner(
        k=0 if case == "no speculation" else harness.DRAFT_LEN,
        grammar=case != "no device masks",
    )
    params = harness.GREEDY if case == "plain" else SAMPLED
    harness._add_request(runner, "s", params)
    free = set() if case == "plain" else {"s"}
    assert _prefill(runner, "s", unconstrained=free).perform_device_sampling


@pytest.mark.parametrize("neighbour", [False, True])
@pytest.mark.parametrize("free", [False, True])
def test_a_launch_without_device_masks_builds_the_same_prefill(
    monkeypatch, neighbour, free
):
    """Field by field what the runner built before the announcement existed."""

    def built():
        runner = _runner(grammar=False)
        names = ["s", "p"] if neighbour else ["s"]
        for name in names:
            harness._add_request(
                runner, name, SAMPLED if name == "s" else harness.GREEDY
            )
        return _prefill(runner, *names, unconstrained={"s"} if free else set())

    after = built()
    monkeypatch.setattr(model_runner, "prefill_announces_a_grammar", lambda *_: False)
    before = built()
    assert after.perform_device_sampling is free
    for field in dataclasses.fields(before):
        values = [repr(getattr(built, field.name)) for built in (after, before)]
        after_text, before_text = (re.sub(r" at 0x[0-9a-f]+", "", v) for v in values)
        assert after_text == before_text, field.name


def test_the_proposal_after_a_held_verify_gets_its_hidden_handle():
    class Drafting(harness._DraftingTarget, MaskedTarget):
        model_capabilities = {
            **MaskedTarget.model_capabilities,
            **harness._DraftingTarget.model_capabilities,
        }

    runner = _runner(Drafting())
    runner._spec_drafts_from_model = True
    runner._spec_method = "custom_class"
    harness._add_request(runner, "r", SAMPLED, 1)
    offered = harness._argmax_drafts(runner, "r")
    verified = 0
    for _ in range(8):
        # propose_draft_tokens asserts the handle it is given
        model_input, _ = _step(runner, "r", drafts={"r": offered})
        assert model_input.perform_device_sampling
        verified += model_input.spec_mode is not None
        offered = runner._proposed_draft_token_ids["r"]
        assert len(offered) == harness.DRAFT_LEN
    assert verified and runner.model.proposals == 8


# region What stays as it was


def _capabilities(**changes):
    declared = {**MaskedTarget.model_capabilities, **changes}
    return type("Configured", (MaskedTarget,), {"model_capabilities": declared})


def test_without_sampled_ids_a_grammar_request_decodes_unspeculated():
    """Device grammar alone masks the ordinary decode, one row per request."""
    runner = _runner(_capabilities(spec_ids_are_sampled=False)())
    harness._add_request(runner, "r", GREEDY, 1)
    model_input, _ = _step(
        runner, "r", drafts={"r": harness._argmax_drafts(runner, "r")}
    )
    assert model_input.spec_mode is None and model_input.defer_device_sampling
    assert runner.model.masks[-1].shape == (harness.MAX_NUM_REQS, WORDS)


@pytest.mark.parametrize("params", [GREEDY, SAMPLED], ids=["greedy", "sampled"])
def test_a_runtime_without_the_masks_decodes_on_the_host_mask(params):
    """``device_grammar_enabled`` false: the ordinary decode, masked by vLLM."""
    runner = _runner(grammar=False)
    harness._add_request(runner, "r", params, 1)
    for _ in range(6):
        model_input, _ = _step(
            runner, "r", drafts={"r": harness._argmax_drafts(runner, "r")}
        )
        assert model_input.spec_mode is None
        assert not model_input.perform_device_sampling
    assert _obeys(harness._output(runner, "r"))
    assert set(runner.model.calls) == {(None, False)}


def test_a_launch_that_does_not_speculate_keeps_one_mask_row_per_request():
    runner = _runner(k=0)
    harness._add_request(runner, "r", GREEDY, 1)
    for _ in range(12):
        model_input, _ = _step(runner, "r")
        assert model_input.spec_mode is None and model_input.defer_device_sampling
        assert runner.model.masks[-1].shape == (harness.MAX_NUM_REQS, WORDS)
    assert harness._output(runner, "r") == controls._run_plain(GREEDY, 12, 1)[0]


@pytest.mark.parametrize("device_sampled", [False, True])
def test_a_logits_model_without_device_grammar_keeps_the_host_walk(device_sampled):
    """Sampled ids plus the ``logits`` mode, no device masks: the grammar row
    still makes the step a ``logits`` verify, whose accept walk masks it."""
    model = type(
        "Both",
        (SampledTarget,),
        {
            "model_capabilities": {
                "supports_spec_decode": True,
                "spec_requirements": [],
                "supports_sample_on_device": True,
                "spec_ids_are_sampled": True,
            }
        },
    )()
    runner = _runner(model, grammar=False)
    harness._add_request(runner, "r", SAMPLED, 1)
    assert runner._spec_mode_for_step(["r"], device_sampled) == ACCEPT_MODE_LOGITS
    assert not runner._request_is_argmax_certifiable("r", device_sampled)
    model_input, _ = _step(
        runner, "r", drafts={"r": harness._argmax_drafts(runner, "r")}
    )
    assert model_input.spec_mode == ACCEPT_MODE_LOGITS
    assert not model_input.defer_device_sampling


@pytest.mark.parametrize(
    "control",
    [
        {"logprobs": 0},
        {"presence_penalty": 0.5},
        {"allowed_token_ids": [1, 2]},
        {"bad_words": []},
    ],
    ids=["logprobs", "penalty", "allowlist", "none"],
)
def test_only_the_grammar_is_lifted(control):
    runner = _runner()
    params = SamplingParams(
        temperature=1.0,
        structured_outputs=StructuredOutputsParams(regex="x"),
        **control,
    )
    harness._add_request(runner, "r", params, 1)
    assert runner._request_is_argmax_certifiable("r", True) is (
        control == {"bad_words": []}
    )
    # and never on a host-sampled or an asynchronous step
    assert not runner._request_is_argmax_certifiable("r", False)
    runner.async_decode_scheduling = True
    assert not runner._request_is_argmax_certifiable("r", True)


# endregion

# region A model that breaks the contract


def _broken_step(model):
    poisoned = []
    runner = _runner(model)
    runner._poison_device_grammar = lambda: poisoned.append(True)
    harness._add_request(runner, "r", GREEDY, 1)
    return runner, poisoned


def test_a_verify_answered_before_its_masks_is_refused():
    class Eager(MaskedTarget):
        def decode_forward(self, *args, **kwargs):
            super().decode_forward(*args, **kwargs)
            ids = torch.zeros((harness.MAX_NUM_REQS, WIDTH), dtype=torch.int32)
            return VerifyOutput(spec_mode=ACCEPT_MODE_ARGMAX_IDS, argmax_ids=ids)

    runner, _ = _broken_step(Eager())
    with pytest.raises(TypeError, match="at submission"):
        _step(runner, "r", drafts={"r": harness._argmax_drafts(runner, "r")})


def test_a_held_verify_must_return_a_verify_output():
    class Plain(MaskedTarget):
        def sample_deferred_decode(self, *args, **kwargs):
            return super().sample_deferred_decode(*args, **kwargs).argmax_ids

    runner, poisoned = _broken_step(Plain())
    with pytest.raises(TypeError, match="VerifyOutput"):
        _step(runner, "r", drafts={"r": harness._argmax_drafts(runner, "r")})
    assert poisoned


# endregion

# region Admission


def _platform(monkeypatch, vllm_config, *, grammar=True, narrow=True):
    model = make_fake_spec_model(
        max_supported_num_seqs=4,
        supports_narrow_decode=narrow,
        accept_modes=(ACCEPT_MODE_ARGMAX_IDS,),
    )
    model.model_capabilities = {
        **model.model_capabilities,
        "supports_sample_on_device": True,
        "spec_ids_are_sampled": True,
        "supports_device_grammar": grammar,
    }
    _run_hook(monkeypatch, _speculative(vllm_config), model)


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_a_grammar_request_is_admitted_where_the_device_masks(
    monkeypatch, vllm_config, temperature
):
    _platform(monkeypatch, vllm_config)
    _validate(
        SamplingParams(
            temperature=temperature,
            structured_outputs=StructuredOutputsParams(regex="[a-z]+"),
        )
    )


@pytest.mark.parametrize(
    "field, value",
    [("min_tokens", 4), ("bad_words", ["no"]), ("allowed_token_ids", [1, 2, 3])],
)
def test_the_token_filters_stay_refused_beside_a_grammar(
    monkeypatch, vllm_config, field, value
):
    _platform(monkeypatch, vllm_config)
    params = SamplingParams(
        structured_outputs=StructuredOutputsParams(regex="[a-z]+"), **{field: value}
    )
    with pytest.raises(VLLMValidationError) as excinfo:
        _validate(params)
    assert field in str(excinfo.value)
    assert "structured_outputs" not in str(excinfo.value)


@pytest.mark.parametrize("missing", ["grammar", "narrow", "sync"])
def test_a_launch_that_cannot_mask_every_step_refuses_a_grammar(
    monkeypatch, vllm_config, missing
):
    _platform(
        monkeypatch,
        vllm_config,
        grammar=missing != "grammar",
        narrow=missing != "narrow",
    )
    if missing == "sync":
        vllm_config.scheduler_config.async_scheduling = True
    params = SamplingParams(structured_outputs=StructuredOutputsParams(regex="[a-z]+"))
    with pytest.raises(VLLMValidationError, match="structured_outputs"):
        _validate(params)


# endregion
