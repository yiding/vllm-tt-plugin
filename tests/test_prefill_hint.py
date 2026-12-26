# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""A model that tells how much of a prompt it has left: its chunks up to the
cached start are not scheduled. Driven through the real vLLM scheduler."""

import gc

import pytest
from tests.test_one_prefill_per_step import (
    CHUNK,
    _ChunkModel,
    _prefilling,
    _request,
    _scheduler,
    _step,
    _WholeSequenceModel,
)

from vllm_tt_plugin import prefill_hint


class _Hint:
    """A loaded model with ``cached`` tokens of every prompt."""

    def __init__(self, cached=0, answer=None):
        self.cached, self.answer, self.asked = cached, answer, []

    def prefill_tokens_left(self, tokens):
        self.asked.append(tokens)
        if self.answer is not None:
            return self.answer(tokens)
        return max(1, len(tokens) - self.cached)


@pytest.fixture(autouse=True)
def _no_model_left():
    yield
    prefill_hint.register_prefill_hint(None)


def _chunks(model_class, model, length, *, decoding=True, steps=60):
    """The prefill grants of one ``length``-token prompt, step by step."""
    prefill_hint.register_prefill_hint(model)
    scheduler = _scheduler(model_class)
    if decoding:
        scheduler.add_request(_request("A", 16))
        _step(scheduler)
        if model is not None:
            model.asked.clear()
    scheduler.add_request(_request("B", length))
    out = []
    for _ in range(steps):
        rows = _step(scheduler)
        if rows.get("B", 0) > 0:
            out.append(rows["B"])
        if scheduler.requests["B"].num_computed_tokens >= length:
            return out
    raise AssertionError(out)


@pytest.mark.parametrize("cached", [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 5 * CHUNK, 900])
def test_only_the_empty_chunks_go(cached):
    length = 8 * CHUNK + 7
    today = _chunks(_WholeSequenceModel, None, length)
    assert len(today) == 9
    got = _chunks(_WholeSequenceModel, _Hint(cached), length)

    def ends(grants):
        return [sum(grants[: i + 1]) for i in range(len(grants))]

    assert ends(got) == [e for e in ends(today) if e > cached]


def test_a_prompt_cached_up_to_its_last_chunk_takes_one_step():
    assert _chunks(_WholeSequenceModel, _Hint(1000), 1020) == [1020]


@pytest.mark.parametrize(
    "answer",
    [
        lambda t: None,
        lambda t: 0,
        lambda t: len(t) + 1,
        lambda t: "7",
        lambda t: True,
        lambda t: 1 / 0,
    ],
)
def test_no_usable_answer_leaves_the_chunks_alone(answer):
    length = 4 * CHUNK
    today = _chunks(_WholeSequenceModel, None, length)
    assert _chunks(_WholeSequenceModel, _Hint(answer=answer), length) == today


def test_a_model_that_gets_plain_chunks_is_never_asked():
    model = _Hint(3 * CHUNK)
    assert _chunks(_ChunkModel, model, 4 * CHUNK) == _chunks(
        _ChunkModel, None, 4 * CHUNK
    )
    assert model.asked == []


def test_the_question_is_asked_once_with_one_object():
    model = _Hint(3 * CHUNK)
    _chunks(_WholeSequenceModel, model, 6 * CHUNK)
    assert len(model.asked) == 1
    request = _request("R", 40)
    first = prefill_hint.request_token_array(request)
    assert first is prefill_hint.request_token_array(request)
    assert not first.flags.writeable
    request.append_output_token_ids(7)
    again = prefill_hint.request_token_array(request)
    assert again is not first and list(again) == [1] * 40 + [7]


def test_waiting_requests_are_not_asked_about_without_a_free_place():
    model = _Hint(CHUNK)
    prefill_hint.register_prefill_hint(model)
    scheduler = _scheduler(_WholeSequenceModel, max_num_seqs=1)
    scheduler.add_request(_request("A", 16))
    _step(scheduler)
    scheduler.add_request(_request("B", 5 * CHUNK))
    for _ in range(5):
        assert _prefilling(_step(scheduler)) == []
    assert model.asked == []


def test_the_model_is_not_kept_alive():
    prefill_hint.register_prefill_hint(_Hint(5))
    gc.collect()
    assert prefill_hint.model_tokens_left(_request("R", 40)) is None


def test_a_chunk_that_does_not_fit_the_step_stays_as_it_was():
    model = _Hint(4 * CHUNK)  # (the registry holds it weakly)
    prefill_hint.register_prefill_hint(model)
    scheduler = _scheduler(_WholeSequenceModel)
    scheduler.max_num_scheduled_tokens = 2 * CHUNK
    scheduler.add_request(_request("A", 16))
    _step(scheduler)
    scheduler.add_request(_request("B", 6 * CHUNK))
    grants = []
    for _ in range(4):
        rows = _step(scheduler)
        grants += [rows[r] for r in _prefilling(rows)]
    assert grants[0] == CHUNK
