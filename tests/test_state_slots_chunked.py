# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Host-only tests: per-request state slots under chunked prefill.

A chunked prompt gets its slot at its first chunk; decode gathers between its chunks
move that slot, and other requests end and free theirs. Every later chunk has to
name the slot the prompt's state is in NOW, or the model writes the chunk into a
slot that holds nothing (or another request's state).

The model stand-in below keeps the contract a model with a prompt under way keeps
(the nc95 adapter's: one prompt under way, a chunk on another slot is refused, a
gather moves the prompt's slot with it, ``note_state_slots_moved`` must match the
gather it applied). The runner side is the real ``TTModelRunner`` bookkeeping:
``_alloc_prefill_state_slots``, ``_decode_state_slot_remap``,
``note_decode_state_slots_settled``, ``_release_model_request`` and
``_release_dead_state_slots``. After every step both sides must agree on which
request each slot holds.
"""

import itertools
import random
from types import SimpleNamespace

import pytest

from vllm_tt_plugin.model_runner import TTModelRunner

SLOTS = 4


class SlotModel:
    """Per-slot state with at most one prompt under way (chunked prefill)."""

    def __init__(self, n):
        self.n = n
        self.owner = [None] * n  # slot -> request whose finished prefill sits there
        self.partial = None  # [req_id, slot] of the prompt under way
        self.last_moves = None

    def prefill(self, req_id, slot, final):
        pa = self.partial
        if pa is not None and pa[0] != req_id:
            raise RuntimeError(
                f"a prefill of {req_id} while {pa[0]}'s prompt is under way"
            )
        if pa is not None and pa[1] != slot:
            raise RuntimeError(
                f"a prefill on slot {slot} while slot {pa[1]}'s prompt is under way"
            )
        if pa is None and self.owner[slot] is not None:
            raise RuntimeError(f"slot {slot} still holds {self.owner[slot]}")
        if final:
            self.partial = None
            self.owner[slot] = req_id
        elif pa is None:
            self.partial = [req_id, slot]

    def decode(self, remap):
        if remap is None:
            self.last_moves = {}
            return
        remap = [int(v) for v in remap]
        if sorted(remap) != list(range(self.n)):
            raise RuntimeError(f"not a permutation: {remap}")
        self.last_moves = {old: new for new, old in enumerate(remap) if old != new}
        self.owner = [self.owner[old] for old in remap]
        if self.partial is not None:
            self.partial[1] = remap.index(self.partial[1])

    def note_state_slots_moved(self, moves):
        if moves != self.last_moves:
            raise RuntimeError(
                f"moves {moves} are not the gather applied ({self.last_moves})"
            )
        self.last_moves = None

    def release_request(self, slot):
        if self.partial is not None and self.partial[1] == slot:
            self.partial = None
        self.owner[slot] = None

    def holder(self, slot):
        if self.partial is not None and self.partial[1] == slot:
            return self.partial[0]
        return self.owner[slot]


def _runner(model):
    return SimpleNamespace(
        tt_per_lane_max_num_seqs=SLOTS,
        _req_state_slot={},
        _proposed_draft_token_ids={},
        _pending_state_slot_settle=None,
        _pending_state_slot_moves=None,
        requests={},
        model=model,
    )


def _agree(runner, model):
    """Slot -> request is the same on both sides."""
    plugin = {slot: req for req, slot in runner._req_state_slot.items()}
    assert len(plugin) == len(runner._req_state_slot), runner._req_state_slot
    device = {s: model.holder(s) for s in range(SLOTS) if model.holder(s) is not None}
    assert plugin == device, f"runner {plugin} vs model {device}"


def _prefill(runner, model, req_id, final):
    runner.requests.setdefault(req_id, None)
    (slot,) = TTModelRunner._alloc_prefill_state_slots(runner, [req_id])
    model.prefill(req_id, slot, final)
    return slot


def _decode(runner, model, rows):
    remap = TTModelRunner._decode_state_slot_remap(runner, list(rows))
    model.decode(None if remap is None else remap.tolist())
    TTModelRunner.note_decode_state_slots_settled(runner)
    for row, req_id in enumerate(rows):  # row i decodes from slot i after the gather
        assert model.holder(row) == req_id, (row, req_id, model.owner)


def _end(runner, model, finished=(), preempted=()):
    for req_id in (*finished, *preempted):
        TTModelRunner._release_model_request(runner, req_id)
    TTModelRunner._release_dead_state_slots(
        runner,
        SimpleNamespace(
            finished_req_ids=set(finished), preempted_req_ids=set(preempted)
        ),
    )
    for req_id in finished:
        runner.requests.pop(req_id, None)


def test_a_chunk_after_a_gather_and_an_end_keeps_the_prompts_slot():
    """The nc95 soak's sequence (2026-12-25): chunk 1 lands in slot 2, the next
    decode's gather moves it to slot 3, the request in slot 1 ends; chunk 2 must go to
    slot 3, not to the lowest free slot 1."""
    m = SlotModel(SLOTS)
    r = _runner(m)
    for req_id in ("A", "B", "X", "C"):
        _prefill(r, m, req_id, final=True)
    _end(r, m, finished=["X"])
    assert _prefill(r, m, "P", final=False) == 2
    _decode(r, m, ["A", "B", "C"])  # row 2 reads slot 3, so slot 2 (P) goes to 3
    assert r._req_state_slot["P"] == 3 and m.partial == ["P", 3]
    _agree(r, m)
    _end(r, m, finished=["B"])
    assert _prefill(r, m, "P", final=False) == 3
    assert _prefill(r, m, "P", final=True) == 3
    _agree(r, m)


@pytest.mark.parametrize("perm", list(itertools.permutations(range(SLOTS))))
def test_every_gather_moves_the_prompt_under_way_with_it(perm):
    """All 24 row orders of four slots (swaps, 3-cycles, 4-cycles), with a prompt under
    way in each slot in turn, then a request ending, then the prompt's next chunk."""
    for prompt_slot in range(SLOTS):
        m = SlotModel(SLOTS)
        r = _runner(m)
        names = {}
        for s in range(SLOTS):
            names[s] = f"r{s}"
            if s == prompt_slot:
                continue
            r._req_state_slot[names[s]] = s
            r.requests[names[s]] = None
            m.owner[s] = names[s]
        r._req_state_slot["P"] = prompt_slot
        r.requests["P"] = None
        m.partial = ["P", prompt_slot]
        del names[prompt_slot]
        _agree(r, m)
        # the decode batch: the three finished requests, ordered by perm
        order = [s for s in perm if s != prompt_slot]
        _decode(r, m, [names[s] for s in order])
        _agree(r, m)
        assert m.partial[1] == r._req_state_slot["P"]
        for gone in list(names.values()):  # each finished request ends in turn
            _end(r, m, finished=[gone])
            _agree(r, m)
            _prefill(r, m, "P", final=False)
            _agree(r, m)
        _prefill(r, m, "P", final=True)
        _agree(r, m)


@pytest.mark.parametrize("seed", range(40))
def test_random_arrivals_ends_cancels_and_chunked_loads(seed):
    """vLLM-shaped traffic on four slots: one prompt under way at a time, loaded in
    1-4 chunks with decode steps between them; decode rows in any order; requests
    finish, are cancelled (also mid-prompt) and are preempted (resumed later from
    zero). Both sides must agree after every step."""
    rng = random.Random(seed)
    m = SlotModel(SLOTS)
    r = _runner(m)
    decoding: list[str] = []
    waiting: list[str] = []
    partial = None  # [req_id, chunks left]
    n_new = 0
    for _ in range(400):
        if (
            len(decoding) + len(waiting) + (partial is not None) < SLOTS
            and rng.random() < 0.4
        ):
            waiting.append(f"q{n_new}")
            n_new += 1
        action = rng.random()
        if action < 0.15 and (decoding or partial):
            pool = decoding + ([partial[0]] if partial else [])
            victim = rng.choice(pool)
            if (
                rng.random() < 0.25
            ):  # preempted: freed now, re-prefilled from zero later
                _end(r, m, preempted=[victim])
                waiting.insert(0, victim)
            else:  # finished or cancelled
                _end(r, m, finished=[victim])
            if partial and partial[0] == victim:
                partial = None
            else:
                decoding.remove(victim)
        elif action < 0.55 and (partial or waiting):
            if partial is None:
                partial = [waiting.pop(0), rng.randint(1, 4)]
            partial[1] -= 1
            final = partial[1] == 0
            _prefill(r, m, partial[0], final)
            if final:
                decoding.append(partial[0])
                partial = None
        elif decoding:
            rows = list(decoding)
            rng.shuffle(rows)
            _decode(r, m, rows)
        _agree(r, m)
