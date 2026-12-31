# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The per-step host work of a speculative decode, over random batches.

The runner builds each step at the wire capacity in one go and walks the
verify over Python lists. Every case here states the expected value cell by
cell from the contract, on batches of 1 to 4 live rows with padding, 0 to K
drafts per row, stale tokens in unowned rows and requests next to the model's
length limit.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import GrammarOutput

import vllm_tt_plugin  # noqa: F401  (activates tt platform / ttnn import)
from vllm_tt_plugin.input_batch import SamplingInputBatch
from vllm_tt_plugin.model_input import replace_fields, slice_tt_sampling_params
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.spec_chain import chained_rows
from vllm_tt_plugin.spec_decode import PLACEHOLDER_TOKEN_ID, accept_greedy_drafts
from vllm_tt_plugin.structured_output import (
    LastGrammarBlock,
    spec_grammar_bitmask_for_tt_batch,
)

from . import sampled_sync_harness as harness
from .sampled_target import SAMPLED_VOCAB_SIZE, SampledTarget

SEEDS = range(40)
K = harness.DRAFT_LEN


def _int32(rows) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.int32)


def _assert_same(got: torch.Tensor, want: torch.Tensor) -> None:
    assert got.dtype == want.dtype
    assert got.shape == want.shape
    assert got.tolist() == want.tolist()


@pytest.mark.parametrize("seed", SEEDS)
def test_the_walk_commits_the_accepted_prefix_and_one_token(seed):
    rng = random.Random(seed)
    rows, num_drafts = rng.randint(1, 4), rng.randint(0, K)
    ids = [[rng.randrange(3) for _ in range(num_drafts + 1)] for _ in range(rows)]
    drafts = [[rng.randrange(3) for _ in range(num_drafts)] for _ in range(rows)]
    valid = [rng.randint(0, num_drafts) for _ in range(rows)]
    for row, count in enumerate(valid):
        drafts[row][count:] = [PLACEHOLDER_TOKEN_ID] * (num_drafts - count)

    committed, counts = accept_greedy_drafts(
        _int32(ids), _int32(drafts).reshape(rows, num_drafts), _int32(valid)
    )

    want_counts = []
    for row in range(rows):
        accepted = 0
        while accepted < valid[row] and ids[row][accepted] == drafts[row][accepted]:
            accepted += 1
        want_counts.append(accepted + 1)
    _assert_same(counts, _int32(want_counts))
    _assert_same(
        committed,
        _int32(
            [
                [
                    token if column < want_counts[row] else PLACEHOLDER_TOKEN_ID
                    for column, token in enumerate(ids[row])
                ]
                for row in range(rows)
            ]
        ),
    )


def _random_runner(rng: random.Random, num_drafts: int = K):
    """1 to 4 requests at random depths, some of them next to the length limit."""
    runner = harness._runner(SampledTarget(), num_drafts)
    batch = runner.input_batch
    for index in range(rng.randint(1, harness.MAX_NUM_REQS)):
        req_id = f"r{index}"
        params = SamplingParams(
            temperature=rng.choice([0.0, 0.7]),
            top_p=rng.choice([1.0, 0.9]),
            seed=rng.choice([None, 7]),
        )
        harness._add_request(runner, req_id, params, rng.randrange(SAMPLED_VOCAB_SIZE))
        row = batch.req_id_to_index[req_id]
        length = rng.choice(
            [harness.PROMPT_LEN, rng.randint(5, 60), harness.MAX_MODEL_LEN - 1]
        )
        batch.token_ids_cpu[row, :length] = [
            rng.randrange(SAMPLED_VOCAB_SIZE) for _ in range(length)
        ]
        batch.num_tokens[row] = length
        runner._req_accepted_counts[req_id] = rng.randint(1, K + 1)
    return runner


@pytest.mark.parametrize("seed", SEEDS)
def test_a_step_is_built_at_the_wire_capacity(seed):
    rng = random.Random(seed)
    runner = _random_runner(rng)
    batch = runner.input_batch
    req_ids = list(batch.req_ids[: batch.num_reqs])
    counts = [runner._req_accepted_counts[r] for r in req_ids]
    drafts = {}
    for req_id in req_ids:
        room = harness.MAX_MODEL_LEN - 1 - harness._tail(runner, req_id)[1]
        drafts[req_id] = [
            rng.randrange(SAMPLED_VOCAB_SIZE)
            for _ in range(min(rng.randint(0, K), room))
        ]
    tails = [harness._tail(runner, r) for r in req_ids]

    step = harness._build(runner, *req_ids, drafts=drafts)

    capacity, width = harness.MAX_NUM_REQS, K + 1
    tokens = [[0] * width for _ in range(capacity)]
    positions = [[-1] * width for _ in range(capacity)]
    block = [[PLACEHOLDER_TOKEN_ID] * K for _ in range(capacity)]
    padding = capacity - len(req_ids)
    for row, req_id in enumerate(req_ids):
        token, position = tails[row]
        for column in range(width):
            in_use = column <= len(drafts[req_id])
            tokens[row][column] = (
                [token, *drafts[req_id]][column] if in_use else PLACEHOLDER_TOKEN_ID
            )
            positions[row][column] = position + column if in_use else -1
        block[row][: len(drafts[req_id])] = drafts[req_id]
    _assert_same(step.input_tokens, _int32(tokens))
    _assert_same(step.input_positions, _int32(positions))
    _assert_same(step.draft_token_ids, _int32(block))
    _assert_same(
        step.num_valid_drafts, _int32([len(drafts[r]) for r in req_ids] + [0] * padding)
    )
    _assert_same(step.accepted_counts, _int32(counts + [1] * padding))
    assert step.block_tables is step.block_tables_per_group[0]
    assert step.block_tables.shape == (capacity, runner.max_num_blocks_per_req)
    assert step.block_tables.dtype == torch.int32
    assert not step.block_tables[len(req_ids) :].any()
    for name, default in SamplingInputBatch.DEFAULTS.items():
        persistent = getattr(batch.sampling, name)
        _assert_same(
            getattr(step.tt_sampling_params, name),
            torch.tensor(
                persistent[: len(req_ids)].tolist() + [default] * padding,
                dtype=persistent.dtype,
            ),
        )
    assert step.grammar_row_req_ids == (*req_ids, *[None] * padding)


def _tensors(step) -> list[torch.Tensor]:
    held = [*vars(step).values(), *vars(step.tt_sampling_params).values()]
    held += step.block_tables_per_group
    return [value for value in held if isinstance(value, torch.Tensor)]


@pytest.mark.parametrize("num_drafts", [0, K])
@pytest.mark.parametrize("seed", SEEDS)
def test_a_later_step_leaves_an_earlier_one_s_tensors_alone(seed, num_drafts):
    """A model or an asynchronous step may keep what a step handed it, so no
    tensor may be a view of the persistent batch or be reused by the next step."""
    rng = random.Random(seed)
    runner = _random_runner(rng, num_drafts)
    req_ids = list(runner.input_batch.req_ids[: runner.input_batch.num_reqs])
    first = harness._build(runner, *req_ids)
    kept = [(tensor, tensor.clone()) for tensor in _tensors(first)]

    batch = runner.input_batch
    batch.token_ids_cpu[:] = 1
    batch.num_tokens[: len(req_ids)] = 9
    batch.block_table.block_tables[0].get_cpu_tensor()[:] = 5
    for name in SamplingInputBatch.DEFAULTS:
        getattr(batch.sampling, name)[:] = 1
    second = harness._build(runner, *req_ids)

    assert len(kept) > 12
    for tensor, before in kept:
        assert torch.equal(tensor, before)
    storages = {tensor.untyped_storage().data_ptr() for tensor, _ in kept}
    assert not storages & {
        tensor.untyped_storage().data_ptr() for tensor in _tensors(second)
    }


@pytest.mark.parametrize("seed", SEEDS)
def test_rows_no_request_owns_become_padding_wherever_they_sit(seed):
    """The lane layout: live rows anywhere in the block, stale tokens between."""
    rng = random.Random(seed)
    runner = harness._runner(SampledTarget())
    live = sorted(rng.sample(range(6), rng.randint(1, 4)))
    req_ids = [f"r{row}" for row in live]
    for req_id in req_ids:
        harness._add_request(runner, req_id, harness.GREEDY)
    tokens = _int32([[rng.randrange(1, 50)] for _ in range(6)])
    positions = _int32([rng.randrange(1, 50) for _ in range(6)])
    before = tokens.clone(), positions.clone()
    drafts = {r: [rng.randrange(50) for _ in range(rng.randint(0, K))] for r in req_ids}
    output = harness.SchedulerOutput.make_empty()
    output.scheduled_spec_decode_tokens = drafts
    output.num_scheduled_tokens = dict.fromkeys(req_ids, 1)

    rows = runner._spec_decode_rows(output, req_ids, tokens, positions, live)

    for row in range(6):
        if row in live:
            offered = drafts[f"r{row}"]
            unused = K - len(offered)
            first = int(before[1][row])
            assert rows.input_tokens[row].tolist() == [
                int(before[0][row]),
                *offered,
                *[PLACEHOLDER_TOKEN_ID] * unused,
            ]
            assert rows.input_positions[row].tolist() == [
                *range(first, first + 1 + len(offered)),
                *[-1] * unused,
            ]
        else:
            assert rows.input_tokens[row].tolist() == [0] * (K + 1)
            assert rows.input_positions[row].tolist() == [-1] * (K + 1)
    # The caller's plain decode is not rewritten.
    assert torch.equal(tokens, before[0]) and torch.equal(positions, before[1])


def test_padding_rows_of_a_chained_step_carry_no_drafts():
    tokens, positions, drafts, valid, counts = chained_rows(_int32([8, -1]), 2, 1)
    assert tokens[1].tolist() == [0, 0, 0] and positions[1].tolist() == [-1, -1, -1]
    assert valid.tolist() == [1, 0] and counts.tolist() == [1, 1]
    assert drafts[1].tolist() == [PLACEHOLDER_TOKEN_ID] * 2
    alone = chained_rows(_int32([8]), 2, 1)
    for block, row in zip((tokens, positions, drafts, valid, counts), alone):
        _assert_same(block[:1], row)


@pytest.mark.parametrize("seed", SEEDS)
def test_every_word_of_the_grammar_block_is_written(seed, monkeypatch):
    """The block starts uninitialised; here it starts poisoned, so that a word
    the loop forgot is seen."""
    monkeypatch.setattr(
        np, "empty", lambda shape, dtype: np.full(shape, 0x5A5A5A5A, dtype)
    )
    rng = random.Random(seed)
    width, words, batch_length = K + 1, 64, rng.randint(1, 6)
    req_ids = [f"r{i}" for i in range(rng.randint(1, 4))]
    rows_per_request = {r: rng.randint(1, width) for r in req_ids}
    first, total = {}, 0
    for r in req_ids:
        first[r] = total
        total += rows_per_request[r]
    bitmask = torch.arange(total * words, dtype=torch.int32).reshape(total, words)
    order = [*req_ids, None, "unconstrained"]
    rng.shuffle(order)

    got = spec_grammar_bitmask_for_tt_batch(
        bitmask=bitmask,
        structured_output_request_ids=req_ids,
        row_req_ids=order,
        batch_length=batch_length,
        rows_per_request=rows_per_request,
        width=width,
    )

    assert got.shape == (batch_length, width, words)
    for row in range(batch_length):
        req_id = order[row] if row < len(order) else None
        for column in range(width):
            if req_id in first and column < rows_per_request[req_id]:
                want = bitmask[first[req_id] + column]
            else:
                want = torch.full((words,), -1, dtype=torch.int32)
            assert torch.equal(got[row, column], want), (row, column)


@pytest.mark.parametrize("seed", SEEDS)
def test_an_equal_grammar_block_is_the_last_one_s_object(seed):
    """Steps over one buffer that is filled again each time, as vLLM's is. The
    block is the last step's object exactly when it has the same shape and words
    and comes from the same columns, and a block handed on never changes."""
    rng = random.Random(seed)
    words, last = 16, LastGrammarBlock()
    buffer = torch.zeros((4 * (K + 1), words), dtype=torch.int32)
    sets = [[rng.randrange(-(2**31), 2**31) for _ in range(words)] for _ in range(2)]
    req_ids, counts, chosen = ["a", "b", "c"], {}, {}
    handed, reused = [], 0
    for step in range(60):
        change = rng.choice(["none"] * 4 + ["bit", "swap", "rows", "sets", "width"])
        if step == 0 or change == "rows":
            counts = {r: rng.randint(1, K + 1) for r in req_ids}
        if step == 0 or change == "sets":
            chosen = {(r, j): rng.randrange(2) for r in req_ids for j in range(K + 1)}
        order = [*req_ids, None]
        if change == "swap":
            rng.shuffle(order)
        total = sum(counts.values())
        rows = [sets[chosen[r, j]] for r in req_ids for j in range(counts[r])]
        buffer[:] = -7  # what an earlier step left
        buffer[:total] = _int32(rows)
        if change == "bit":
            row, word = rng.randrange(total), rng.randrange(words)
            buffer[row, word] ^= 1 << rng.randrange(31)
        arguments = dict(
            bitmask=buffer[:total],
            structured_output_request_ids=req_ids,
            rows_per_request=counts,
            row_req_ids=order,
            batch_length=4,
            width=None if change == "width" else K + 1,
        )
        before = last.bitmask, last.layout
        got = spec_grammar_bitmask_for_tt_batch(**arguments, last=last)

        want = spec_grammar_bitmask_for_tt_batch(**arguments)
        _assert_same(got, want)
        assert want is not got
        if got is before[0]:
            reused += 1
        else:
            assert (
                before[0] is None
                or before[1] != last.layout
                or not torch.equal(before[0], got)
            )
            handed.append((got, want))
    assert reused > 5 and len(handed) > 5
    for block, words_then in handed:
        assert torch.equal(block, words_then)


@pytest.mark.parametrize("width", [None, 2])
def test_a_grammar_block_never_shares_the_schedulers_buffer(width):
    """Also when the buffer already has the block's rows in the block's order,
    where a view of it would do for this step."""
    buffer = torch.arange(8, dtype=torch.int32).view(4, 2)
    counts = {"a": width or 1, "b": width or 1}
    last = LastGrammarBlock()

    def block():
        return spec_grammar_bitmask_for_tt_batch(
            bitmask=buffer[: sum(counts.values())],
            structured_output_request_ids=["a", "b"],
            rows_per_request=counts,
            row_req_ids=["a", "b"],
            batch_length=2,
            width=width,
            last=last,
        )

    first = block()
    then = first.clone()
    buffer += 1
    assert torch.equal(first, then)
    assert torch.equal(block(), then + 1)


def test_the_runner_hands_on_the_same_block_until_a_set_changes():
    runner = SimpleNamespace(_last_grammar_block=LastGrammarBlock())
    step = SimpleNamespace(
        structured_output_req_ids=frozenset({"a"}),
        grammar_row_req_ids=("a", None),
        grammar_rows_per_request={"a": 2},
        spec_mode="argmax_ids",
        input_tokens=torch.zeros((2, 3), dtype=torch.int32),
    )
    grammar = GrammarOutput(["a"], np.array([[1, 2], [3, 4]], dtype=np.int32))

    def block():
        return TTModelRunner._reorder_grammar_bitmask(
            runner, grammar, step, lane_total=None
        )

    first = block()
    assert block() is first
    grammar.grammar_bitmask[1, 0] = 5
    second = block()
    assert second is not first and block() is second
    assert first.tolist() == [[[1, 2], [3, 4], [-1, -1]], [[-1, -1]] * 3]
    assert second[0].tolist() == [[1, 2], [5, 4], [-1, -1]]


def test_sampling_rows_are_copies_in_the_order_asked_for():
    sampling = SamplingInputBatch(max_num_reqs=4)
    sampling.temperature[:] = torch.tensor([0.1, 0.2, 0.3, 0.4])
    sampling.num_logprobs[:] = _int32([0, -2, 3, -2])
    rows = slice_tt_sampling_params(sampling, [2, 0], pad_to=3)
    assert rows.temperature.tolist() == pytest.approx([0.3, 0.1, 0.0])
    assert rows.enable_log_probs.tolist() == [True, True, False]
    assert slice_tt_sampling_params(sampling, [1]).temperature.shape == (1,)
    rows.temperature[:] = 9
    assert sampling.temperature.tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4])


def test_replace_fields_matches_dataclasses_replace():
    @dataclass(frozen=True)
    class Record:
        a: int
        b: list
        c: str = "c"

    record = Record(1, [2])
    copy = replace_fields(record, a=5)
    assert copy == replace(record, a=5) and copy.b is record.b
    assert record == Record(1, [2])
    with pytest.raises(TypeError, match="missing"):
        replace_fields(record, missing=1)
