# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""A structured request that is still reasoning runs as an unconstrained one.

vLLM constrains no token before the end-of-reasoning marker, so until then a
step need not take the host walk. ``TTScheduler`` attaches the structured
requests whose grammar constrains no token the step can commit, and the runner
treats them as if they carried no grammar. The decision itself is vLLM's
``StructuredOutputManager._get_constraint_start``, which these tests call for
real, over a reasoner that ends at one marker token.

The end-to-end cases drive the runner over ``SampledTarget`` with the marker
turning up as an accepted draft, a rejected draft, the last committed token and
the first one, and compare with a runner told nothing: the same greedy tokens,
no token past the marker that the grammar forbids, and an ``argmax_ids`` verify
only where nothing could be constrained.
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.structured_output import StructuredOutputManager

import vllm_tt_plugin  # noqa: F401  (activates tt platform / ttnn import)
from tests.test_block_scheduler import _request, _scheduler
from vllm_tt_plugin.async_decode import TTAsyncDecodeController
from vllm_tt_plugin.model_runner import TTModelRunner, _SyncForward
from vllm_tt_plugin.scheduler import set_tt_scheduler_output_field
from vllm_tt_plugin.spec_decode import ACCEPT_MODE_ARGMAX_IDS, ACCEPT_MODE_LOGITS
from vllm_tt_plugin.structured_output import (
    TT_UNCONSTRAINED_STRUCTURED_REQ_IDS_ATTR,
    get_tt_unconstrained_structured_req_ids,
    has_structured_outputs,
    scheduled_structured_output_request_ids,
    unconstrained_structured_request_ids,
)

from . import sampled_sync_harness as harness
from . import test_spec_sampled_controls_runner as controls
from .sampled_reference import _pack
from .sampled_target import SAMPLED_VOCAB_SIZE, SampledTarget, base_token

END = 2


class _Reasoner:
    """Ends the reasoning at ``END``; no engine-adapter fast path."""

    def is_reasoning_end(self, ids) -> bool:
        return END in ids

    def is_reasoning_end_streaming(self, input_ids, delta_ids) -> bool:
        return END in delta_ids


def _manager(*, enable_in_reasoning: bool = False, reasoner=_Reasoner):
    manager = object.__new__(StructuredOutputManager)
    manager.enable_in_reasoning = enable_in_reasoning
    manager._get_reasoner = lambda request: reasoner() if reasoner else None
    return manager


def _structured_request(output=(), prompt=(7, 8), ended=None):
    return SimpleNamespace(
        use_structured_output=True,
        structured_output_request=SimpleNamespace(reasoning_ended=ended),
        prompt_token_ids=list(prompt),
        all_token_ids=[*prompt, *output],
        is_prefill_chunk=False,
    )


def _step_output(drafts: dict[str, list[int]]) -> SchedulerOutput:
    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens = {req: 1 + len(d) for req, d in drafts.items()}
    output.scheduled_spec_decode_tokens = {r: d for r, d in drafts.items() if d}
    output.has_structured_output_requests = True
    return output


# region The scheduler's fact


@pytest.mark.parametrize(
    ("drafts", "unconstrained"),
    [
        ([], True),
        ([5, 6, 9, 11], True),
        ([END, 6, 9, 11], False),
        ([5, END, 9, 11], False),
        # The marker as the last draft: the bonus after it is constrained.
        ([5, 6, 9, END], False),
        # Drafts the scheduler does not hold.
        ([-1, -1, -1, -1], False),
        ([5, 6, -1, -1], False),
    ],
)
def test_a_reasoning_request_is_unconstrained_until_a_draft_can_end_it(
    drafts, unconstrained
):
    requests = {"r": _structured_request(output=[20, 21], ended=False)}
    found = unconstrained_structured_request_ids(
        _manager(), requests, _step_output({"r": drafts})
    )
    assert found == (frozenset({"r"}) if unconstrained else frozenset())


@pytest.mark.parametrize(
    "case",
    [
        dict(request=dict(ended=True)),
        # Thinking off: the chat template already closed the reasoning.
        dict(request=dict(prompt=(7, END))),
        dict(manager=dict(enable_in_reasoning=True)),
        dict(manager=dict(reasoner=None)),
    ],
)
def test_a_request_past_its_reasoning_or_without_one_stays_constrained(case):
    requests = {"r": _structured_request(**case.get("request", {}))}
    manager = _manager(**case.get("manager", {}))
    for drafts in ([], [5, 6]):
        assert not unconstrained_structured_request_ids(
            manager, requests, _step_output({"r": drafts})
        )


def _reasoning_scheduler(*, async_scheduling: bool):
    scheduler = _scheduler(output_width=1, async_scheduling=async_scheduling)
    scheduler.structured_output_manager = _manager()
    request = _request(8)
    request.structured_output_request = _structured_request().structured_output_request
    scheduler.add_request(request)
    # vLLM reads ``structured_output_request`` for this property.
    assert request.use_structured_output
    return scheduler, request


def test_a_synchronous_step_carries_the_fact_and_fills_no_bitmask():
    scheduler, request = _reasoning_scheduler(async_scheduling=False)
    step = scheduler.schedule()
    assert get_tt_unconstrained_structured_req_ids(step) == {request.request_id}
    # The manager has no backend: filling a bitmask here would raise.
    assert scheduler.get_grammar_bitmask(step) is None


def test_an_asynchronous_step_never_carries_the_fact():
    scheduler, _ = _reasoning_scheduler(async_scheduling=True)
    step = scheduler.schedule()
    assert not hasattr(step, TT_UNCONSTRAINED_STRUCTURED_REQ_IDS_ATTR)


def test_the_bitmask_covers_the_constrained_requests_alone():
    scheduler = _scheduler(output_width=1)
    scheduler.requests = {
        "t": _structured_request(ended=False),
        "j": _structured_request(ended=True),
        "p": SimpleNamespace(use_structured_output=False, is_prefill_chunk=False),
    }
    asked = []

    class _Manager:
        def grammar_bitmask(self, requests, ids, drafts):
            asked.append(list(ids))
            return "bitmask"

    scheduler.structured_output_manager = _Manager()
    step = _step_output({"t": [5, 6], "j": [9], "p": [3]})
    set_tt_scheduler_output_field(
        step, TT_UNCONSTRAINED_STRUCTURED_REQ_IDS_ATTR, frozenset({"t"})
    )
    output = scheduler.get_grammar_bitmask(step)
    assert output.structured_output_request_ids == ["j"] and asked == [["j"]]


# endregion
# region The runner


def _structured_params(**kwargs) -> SamplingParams:
    return SamplingParams(
        ignore_eos=True,
        structured_outputs=StructuredOutputsParams(json={"type": "object"}),
        **{"temperature": 0.0, **kwargs},
    )


def test_the_runner_reads_a_grammar_only_where_it_constrains():
    runner = harness._runner(SampledTarget())
    harness._add_request(runner, "t", _structured_params())
    harness._add_request(runner, "p", harness.GREEDY)
    step = _step_output({"t": [5], "p": [6]})
    assert scheduled_structured_output_request_ids(runner.requests, step) == {"t"}
    set_tt_scheduler_output_field(
        step, TT_UNCONSTRAINED_STRUCTURED_REQ_IDS_ATTR, frozenset({"t"})
    )
    assert not scheduled_structured_output_request_ids(runner.requests, step)
    assert not has_structured_outputs(runner.requests, step, None)
    assert runner._spec_mode_for_step(["t", "p"]) == ACCEPT_MODE_LOGITS
    assert runner._spec_mode_for_step(["t", "p"], False, {"t"}) == (
        ACCEPT_MODE_ARGMAX_IDS
    )


@pytest.mark.parametrize("control", [{"logprobs": 1}, {"presence_penalty": 0.5}])
def test_the_other_controls_of_a_reasoning_request_still_count(control):
    runner = harness._runner(SampledTarget())
    harness._add_request(runner, "t", _structured_params(**control))
    assert runner._spec_mode_for_step(["t"], False, {"t"}) == ACCEPT_MODE_LOGITS


def _allows(after: list[int], token: int) -> bool:
    """The grammar, whose state is the tokens after the marker."""
    return token % 3 != len(after) % 3


def _after_marker(tokens: list[int]) -> list[int] | None:
    return tokens[tokens.index(END) + 1 :] if END in tokens else None


def _bitmask_rows(output: list[int], drafts: list[int]) -> torch.Tensor:
    rows = []
    for j in range(len(drafts) + 1):
        after = _after_marker(output + drafts[:j])
        rows.append(
            [after is None or _allows(after, t) for t in range(SAMPLED_VOCAB_SIZE)]
        )
    return _pack(torch.tensor(rows))


def _validated(output: list[int], drafts: list[int]) -> list[int]:
    valid: list[int] = []
    for token in drafts:
        after = _after_marker(output + valid)
        if after is not None and not _allows(after, token):
            break
        valid.append(token)
    return valid


def _drive(req_ids, count, *, params, first_token, wrong=0, told=True):
    """Step to ``count`` tokens each; ``wrong``: every such step drafts one wrong
    token at that column. Returns the outputs and ``(mode, constrained)`` per step."""
    model = SampledTarget()
    runner = controls._runner(model)
    for index, req_id in enumerate(req_ids):
        harness._add_request(runner, req_id, params[req_id], first_token + index)
    structured = [r for r in req_ids if params[r].structured_outputs is not None]
    manager, modes, step_index = _manager(), [], 0
    while any(len(harness._output(runner, r)) < count for r in req_ids):
        drafts = {}
        for req_id in req_ids:
            draft = harness._argmax_drafts(runner, req_id)
            if wrong and step_index % 2:
                draft[wrong - 1] = (draft[wrong - 1] + 1) % SAMPLED_VOCAB_SIZE
            output = harness._output(runner, req_id)
            drafts[req_id] = (
                _validated(output, draft) if req_id in structured else draft
            )
        step_index += 1
        step = _step_output(drafts)
        requests = {
            r: _structured_request(
                output=harness._output(runner, r),
                ended=END in harness._output(runner, r),
            )
            for r in structured
        }
        free = unconstrained_structured_request_ids(manager, requests, step)
        model_input = harness._build(
            runner,
            *req_ids,
            drafts=drafts,
            unconstrained=free if told else frozenset(),
        )
        masked = [r for r in structured if not told or r not in free]
        grammar = None
        if masked:
            rows = [
                _bitmask_rows(harness._output(runner, r), drafts[r]) for r in masked
            ]
            grammar = GrammarOutput(masked, torch.cat(rows).numpy())
        submission = TTAsyncDecodeController(runner).submit_decode(
            model_input, read_from_device=True
        )
        fwd = _SyncForward(
            tt_out=submission.tt_out,
            tt_log_probs=None,
            sampling_params=model_input.tt_sampling_params,
            model_input=model_input,
            batch_size_per_dp=[len(req_ids)],
            perform_device_sampling=model_input.perform_device_sampling,
            is_decode=True,
            spec_hidden=submission.spec_hidden,
        )
        TTModelRunner._finish_front_packed_sync(runner, grammar, fwd=fwd)
        modes.append((model_input.spec_mode, bool(set(structured) - free)))
    return {r: harness._output(runner, r)[:count] for r in req_ids}, modes


def _starts_reaching_the_marker(limit: int) -> list[int]:
    """First prompt tokens whose greedy chain emits ``END`` within ``limit``."""
    starts = []
    for first in range(SAMPLED_VOCAB_SIZE):
        token = (first + harness.PROMPT_LEN - 1) % SAMPLED_VOCAB_SIZE
        chain = harness._base_chain(token, harness.PROMPT_LEN - 1, limit)
        if END in chain[1:]:
            starts.append(first)
    return starts


def test_the_marker_turns_up_at_every_column():
    """The cases below cover what they claim: the marker at output 1, 2, 3, ..."""
    places = set()
    for first in _starts_reaching_the_marker(12):
        token = (first + harness.PROMPT_LEN - 1) % SAMPLED_VOCAB_SIZE
        places.add(harness._base_chain(token, harness.PROMPT_LEN - 1, 12).index(END))
    assert len({place % (harness.DRAFT_LEN + 1) for place in places}) == (
        harness.DRAFT_LEN + 1
    )
    assert base_token(0, 0) == 11  # the rule the chains follow


@pytest.mark.parametrize("wrong", [0, 1, 2, 3])
def test_a_reasoning_request_commits_what_the_masked_walk_commits(wrong):
    for first in _starts_reaching_the_marker(12):
        params = {"t": _structured_params()}
        told, modes = _drive(["t"], 24, params=params, first_token=first, wrong=wrong)
        reference, all_logits = _drive(
            ["t"], 24, params=params, first_token=first, wrong=wrong, told=False
        )
        assert told == reference
        after = _after_marker(told["t"])
        assert after and all(_allows(after[:i], t) for i, t in enumerate(after))
        assert {mode for mode, _ in all_logits} == {ACCEPT_MODE_LOGITS}
        for mode, constrained in modes:
            assert mode == (
                ACCEPT_MODE_LOGITS if constrained else ACCEPT_MODE_ARGMAX_IDS
            )
        assert modes[-1][1]


def test_a_plain_neighbour_leaves_the_host_walk_with_the_reasoning_request():
    first = _starts_reaching_the_marker(12)[0]
    params = {"t": _structured_params(), "p": harness.GREEDY}
    told, modes = _drive(["t", "p"], 24, params=params, first_token=first)
    reference, _ = _drive(["t", "p"], 24, params=params, first_token=first, told=False)
    assert told == reference
    assert told["p"] == harness._run_plain(harness.GREEDY, 24, first + 1)
    assert {mode for mode, constrained in modes if not constrained} <= {
        ACCEPT_MODE_ARGMAX_IDS
    }


# endregion
