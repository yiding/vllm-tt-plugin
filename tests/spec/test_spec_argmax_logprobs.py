# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""A model that answers logprobs with its verify ids (``spec_argmax_logprobs``).

A step whose rows are all greedy, and which needs logits only for a row's
logprobs, stays an ``argmax_ids`` verify on such a model: the model returns
``ColumnLogprobs`` for every verify column, and the runner publishes the
committed columns' entries. Held here to the ``logits`` walk of the same
target, exactly: the same ids and the same logprob tensors, value for value.
A random row keeps the whole step on ``logits``.
"""

from __future__ import annotations

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.sampler import Sampler

import vllm_tt_plugin  # noqa: F401  (activates tt platform / ttnn import)
from vllm_tt_plugin.async_decode import TTAsyncDecodeController
from vllm_tt_plugin.model_runner import _SyncForward
from vllm_tt_plugin.spec_decode import (
    ACCEPT_MODE_ARGMAX_IDS,
    ACCEPT_MODE_LOGITS,
    CAPABILITY_SPEC_ARGMAX_LOGPROBS,
    ColumnLogprobs,
    VerifyOutput,
)

from . import sampled_sync_harness as sync_harness
from .sampled_target import SampledTarget, rule_logits


class LogprobsTarget(SampledTarget):
    """``SampledTarget`` that answers an id verify's logprobs (``spec_logprobs``)."""

    model_capabilities = {
        **SampledTarget.model_capabilities,
        CAPABILITY_SPEC_ARGMAX_LOGPROBS: True,
    }
    corrupt = False

    def __init__(self) -> None:
        super().__init__()
        self.spec_logprobs: list[int | None] = []

    def decode_forward(self, tokens, start_pos, spec_mode=None, **kwargs):
        self.spec_logprobs.append(kwargs.pop("spec_logprobs", None))
        self._last = (tokens, start_pos)
        return super().decode_forward(tokens, start_pos, spec_mode=spec_mode, **kwargs)

    def answer(self, spec_mode, logits):
        out = super().answer(spec_mode, logits)
        n = self.spec_logprobs[-1]
        if spec_mode != ACCEPT_MODE_ARGMAX_IDS or n is None:
            return out
        rows, width, vocab = logits.shape
        flat = logits.reshape(rows * width, vocab).to(torch.float32)
        ids = flat.argmax(dim=-1).to(torch.int64)
        if self.corrupt:
            ids = (ids + 1) % vocab
        gathered = Sampler.gather_logprobs(Sampler.compute_logprobs(flat), n, ids)
        column = ColumnLogprobs(
            gathered.logprob_token_ids.reshape(rows, width, -1),
            gathered.logprobs.reshape(rows, width, -1),
            gathered.selected_token_ranks.reshape(rows, width),
        )
        return VerifyOutput(
            spec_mode=spec_mode, argmax_ids=out.argmax_ids, logprobs=column
        )


def _step(runner, *req_ids, drafts=None):
    model_input = sync_harness._build(runner, *req_ids, drafts=drafts or {})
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
        decode_submission=submission,
        spec_hidden=submission.spec_hidden,
    )
    output = runner._finish_front_packed_sync(None, fwd=fwd)
    out = {}
    for req_id in req_ids:
        index = output.req_id_to_index[req_id]
        tokens = list(output.sampled_token_ids[index])
        rows = None
        if output.logprobs is not None:
            sliced = output.logprobs.slice_request(index, len(tokens))
            rows = (
                [list(map(int, r)) for r in sliced.logprob_token_ids],
                [list(map(float, r)) for r in sliced.logprobs],
                [int(r) for r in sliced.sampled_token_ranks],
            )
        out[req_id] = (tokens, rows)
    return out


def _run(model, specs, count, drafted=("g", "lp")):
    """Every request in ``specs`` stepped together until each has ``count`` tokens; the
    greedy ones draft their own argmax chain, one draft in three bent."""
    runner = sync_harness._runner(model)
    for req_id, (params, first) in specs.items():
        sync_harness._add_request(runner, req_id, params, first_token=first)
    ids = tuple(specs)
    history = {req_id: [] for req_id in ids}
    step = 0
    while min(len(sync_harness._output(runner, r)) for r in ids) < count:
        drafts = {}
        if step:
            for req_id in ids:
                if req_id in drafted:
                    chain = sync_harness._argmax_drafts(runner, req_id)
                    if step % 3 == 0 and len(chain) > 1:
                        chain[1] = (chain[1] + 1) % model.vocab_size
                    drafts[req_id] = chain
        for req_id, (tokens, rows) in _step(runner, *ids, drafts=drafts).items():
            history[req_id].append((tokens, rows))
        step += 1
    return history, runner


GREEDY_LP = SamplingParams(temperature=0.0, logprobs=3, ignore_eos=True, max_tokens=64)
GREEDY = SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=64)


@pytest.mark.parametrize("neighbor", [None, "greedy", "greedy-lp0"])
def test_greedy_logprobs_steps_verify_by_ids_and_match_the_logits_walk(neighbor):
    specs = {"lp": (GREEDY_LP, 1)}
    if neighbor == "greedy":
        specs["g"] = (GREEDY, 21)
    elif neighbor == "greedy-lp0":
        specs["g"] = (
            SamplingParams(temperature=0.0, logprobs=0, ignore_eos=True, max_tokens=64),
            21,
        )
    model = LogprobsTarget()
    answered, _ = _run(model, specs, 30)
    reference, _ = _run(SampledTarget(), specs, 30)

    assert answered == reference
    verifies = [mode for mode in model.verify_modes]
    assert verifies and set(verifies) == {ACCEPT_MODE_ARGMAX_IDS}
    assert any(len(tokens) > 1 for tokens, _ in answered["lp"])
    assert all(
        rows is not None and len(rows[0]) == len(tokens)
        for tokens, rows in answered["lp"]
    )
    assert 3 in model.spec_logprobs


def test_a_random_row_keeps_the_step_on_the_logits_walk():
    specs = {
        "lp": (GREEDY_LP, 1),
        "s": (
            SamplingParams(temperature=1.0, seed=5, ignore_eos=True, max_tokens=64),
            9,
        ),
    }
    model = LogprobsTarget()
    answered, _ = _run(model, specs, 20)
    reference, _ = _run(SampledTarget(), specs, 20)

    assert answered == reference
    assert set(model.verify_modes) == {ACCEPT_MODE_LOGITS}
    assert all(n is None for n in model.spec_logprobs)


def test_a_model_without_the_capability_keeps_logits():
    model = SampledTarget()
    _run(model, {"lp": (GREEDY_LP, 1)}, 10)
    assert set(model.verify_modes) == {ACCEPT_MODE_LOGITS}


def test_column_logprobs_for_other_ids_are_refused():
    model = type("Corrupt", (LogprobsTarget,), {"corrupt": True})()
    with pytest.raises(RuntimeError, match="not for the committed ids"):
        _run(model, {"lp": (GREEDY_LP, 1)}, 10)


def test_logprobs_belong_to_an_argmax_verify():
    logits = rule_logits(
        torch.zeros(1, 2, dtype=torch.int64), torch.zeros(1, 2, dtype=torch.int64)
    )
    column = ColumnLogprobs(
        torch.zeros(1, 2, 1), torch.zeros(1, 2, 1), torch.zeros(1, 2)
    )
    with pytest.raises(ValueError, match="argmax_ids"):
        VerifyOutput(spec_mode=ACCEPT_MODE_LOGITS, logits=logits, logprobs=column)
