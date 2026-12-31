# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request
    from vllm.v1.structured_output import StructuredOutputManager
    from vllm.v1.worker.gpu_input_batch import CachedRequestState


# Attached to a ``SchedulerOutput`` by ``TTScheduler``: the scheduled requests that
# carry structured-output parameters but whose grammar constrains no token this
# step can commit (``unconstrained_structured_request_ids``).
TT_UNCONSTRAINED_STRUCTURED_REQ_IDS_ATTR = "_tt_unconstrained_structured_req_ids"


def get_tt_unconstrained_structured_req_ids(
    scheduler_output: SchedulerOutput,
) -> frozenset[str]:
    """The step's structured requests to run as if they had no grammar.

    Empty when the scheduler attached nothing, which is the conservative answer:
    every structured request is then masked on the host.
    """
    return getattr(
        scheduler_output, TT_UNCONSTRAINED_STRUCTURED_REQ_IDS_ATTR, frozenset()
    )


def unconstrained_structured_request_ids(
    manager: StructuredOutputManager,
    requests: Mapping[str, Request],
    scheduler_output: SchedulerOutput,
) -> frozenset[str]:
    """Scheduled structured requests no token of this step can be constrained for.

    A reasoning model's grammar starts after the end-of-reasoning marker. vLLM's
    ``_get_constraint_start`` answers ``len(drafts) + 1`` when no token stays
    constrained after every scheduled draft is accepted: neither the committed
    output nor a draft ends the reasoning. The one token of the step that can end
    it is then the last one it commits, which nothing follows, so no constrained
    token is sampled without its mask. The next step sees the marker in the
    committed output and is masked.

    Valid only when the scheduler holds the drafts the step verifies. A row with a
    placeholder draft is never reported, and the caller must not ask on an
    asynchronous launch, whose committed output lags the step.
    """
    unconstrained = set()
    for req_id in scheduler_output.num_scheduled_tokens:
        request = requests.get(req_id)
        if request is None or not request.use_structured_output:
            continue
        drafts = scheduler_output.scheduled_spec_decode_tokens.get(req_id) or []
        if any(token < 0 for token in drafts):
            continue
        if manager._get_constraint_start(request, drafts) > len(drafts):
            unconstrained.add(req_id)
    return frozenset(unconstrained)


def scheduled_structured_output_request_ids(
    requests: Mapping[str, CachedRequestState],
    scheduler_output: SchedulerOutput,
) -> frozenset[str]:
    """Scheduled requests whose tokens a structured-output grammar constrains.

    A request the scheduler reported as unconstrained this step (still reasoning,
    ``unconstrained_structured_request_ids``) is not one of them.
    Decode callers require rows for all returned IDs. Prefill callers can
    exclude intermediate chunks, which must not sample a token.
    """
    unconstrained = get_tt_unconstrained_structured_req_ids(scheduler_output)
    return frozenset(
        req_id
        for req_id in scheduler_output.num_scheduled_tokens
        if req_id not in unconstrained
        and (req := requests.get(req_id)) is not None
        and req.sampling_params is not None
        and req.sampling_params.structured_outputs is not None
    )


def prefill_announces_a_grammar(runner: Any, row_req_ids: Collection[str]) -> bool:
    """Whether a prefill samples on the host only because a grammar comes later.

    A request that still reasons has no constrained token at its prefill, so its
    first token could come from the device. The model would then take it for a
    plain request, whose verify it may answer ahead of vLLM's commit (tokens past
    a short draft row, kept for the next step). Tokens drawn ahead have met no
    mask when the reasoning ends inside them. The host prefill is what tells a
    model that masks its verifies (``supports_device_grammar`` on a speculating
    launch) that masks may follow (DEVICE_GRAMMAR_CONTRACT.md, section 3a).
    Every other launch keeps the device prefill.
    """
    if not (
        getattr(runner, "supports_device_grammar", False)
        and getattr(runner, "_num_speculative_tokens", 0)
    ):
        return False
    return any(
        (req := runner.requests.get(req_id)) is not None
        and req.sampling_params is not None
        and req.sampling_params.structured_outputs is not None
        for req_id in row_req_ids
    )


def has_scheduled_structured_outputs(
    requests: Mapping[str, CachedRequestState],
    scheduler_output: SchedulerOutput,
) -> bool:
    """Whether a grammar constrains a request scheduled this step."""
    return bool(scheduled_structured_output_request_ids(requests, scheduler_output))


def has_structured_outputs(
    requests: Mapping[str, CachedRequestState],
    scheduler_output: SchedulerOutput,
    bitmask: torch.Tensor | None,
) -> bool:
    """True if any request scheduled this step constrains its tokens via
    structured outputs: a grammar bitmask, pending structured tokens, or a
    scheduled request carrying ``structured_outputs`` sampling params that the
    scheduler did not report as unconstrained."""
    if bitmask is not None or scheduler_output.pending_structured_output_tokens:
        return True
    return has_scheduled_structured_outputs(requests, scheduler_output)


def capture_structured_decode_request_ids(
    scheduled_request_ids: Collection[str],
    row_req_ids: Sequence[str | None],
) -> frozenset[str]:
    """Capture every scheduled structured decode row before submission."""
    captured_ids = frozenset(scheduled_request_ids)
    local_row_ids = {req_id for req_id in row_req_ids if req_id is not None}
    missing_ids = sorted(captured_ids - local_row_ids)
    if missing_ids:
        raise RuntimeError(
            "scheduled structured requests are absent from the submitted TT "
            f"decode rows: {missing_ids}"
        )
    return captured_ids


def reorder_grammar_bitmask_for_tt_batch(
    *,
    bitmask: torch.Tensor,
    structured_output_request_ids: Sequence[str],
    row_req_ids: Sequence[str | None],
    batch_length: int,
    expected_structured_output_request_ids: Collection[str] | None = None,
) -> torch.Tensor:
    """Reorder scheduler bitmask rows into TT row order.

    Supplying ``expected_structured_output_request_ids`` enables strict mode
    and requires complete source and destination coverage. With ``None``, only
    source IDs present in the submitted rows are mapped; other rows remain
    all-allowed for stale async outputs that will be discarded.
    """
    if bitmask.ndim != 2:
        raise ValueError(
            f"grammar bitmask must be rank 2, got shape={tuple(bitmask.shape)}"
        )
    if bitmask.shape[0] != len(structured_output_request_ids):
        raise ValueError(
            "grammar bitmask row count must match request IDs, got "
            f"rows={bitmask.shape[0]}, request_ids={len(structured_output_request_ids)}"
        )
    duplicate_source_ids = sorted(
        req_id
        for req_id, count in Counter(structured_output_request_ids).items()
        if count > 1
    )
    if duplicate_source_ids:
        raise ValueError(
            f"grammar output contains duplicate request IDs: {duplicate_source_ids}"
        )

    strict_identity = expected_structured_output_request_ids is not None
    local_rows = list(row_req_ids[:batch_length])
    if strict_identity and len(local_rows) != batch_length:
        raise ValueError(
            "grammar row identity must cover the full TT batch, got "
            f"rows={len(local_rows)}, batch_length={batch_length}"
        )
    local_rows.extend([None] * (batch_length - len(local_rows)))
    local_row_ids = {req_id for req_id in local_rows if req_id is not None}
    expected_local_ids = (
        set(expected_structured_output_request_ids)
        if strict_identity
        else set(structured_output_request_ids) & local_row_ids
    )
    absent_expected_ids = sorted(expected_local_ids - local_row_ids)
    if absent_expected_ids:
        raise RuntimeError(
            "captured structured request IDs are absent from the submitted TT "
            f"row identity: {absent_expected_ids}"
        )
    duplicate_expected_rows = sorted(
        req_id
        for req_id, count in Counter(
            req_id for req_id in local_rows if req_id in expected_local_ids
        ).items()
        if count > 1
    )
    if duplicate_expected_rows:
        raise RuntimeError(
            "structured requests appear more than once in the TT batch: "
            f"{duplicate_expected_rows}"
        )

    # region Reorder rows
    grammar_bitmask_length = bitmask.shape[1]
    reordered_bitmask = torch.full(
        (batch_length, grammar_bitmask_length),
        -1,
        dtype=bitmask.dtype,
        device=bitmask.device,
    )

    req_id_to_bitmask_row: dict[str, int] = {
        req_id: i for i, req_id in enumerate(structured_output_request_ids)
    }
    missing_ids = sorted(expected_local_ids - req_id_to_bitmask_row.keys())
    if missing_ids:
        raise RuntimeError(
            f"sample-time grammar output is missing TT batch request IDs: {missing_ids}"
        )

    for local_row, req_id in enumerate(local_rows):
        if req_id not in expected_local_ids:
            continue
        scheduler_bitmask_row = req_id_to_bitmask_row.get(req_id)
        if scheduler_bitmask_row is not None:
            reordered_bitmask[local_row, :] = bitmask[scheduler_bitmask_row, :]
    # endregion

    return reordered_bitmask


@dataclass
class LastGrammarBlock:
    """The last block ``spec_grammar_bitmask_for_tt_batch`` built for a runner.

    ``layout`` is its shape and how many columns of each batch row came from
    the scheduler's bitmask; every other column is all ones. The block is a
    copy, so vLLM filling its own buffer again does not reach it, and nothing
    may write into it after it was handed on.
    """

    bitmask: torch.Tensor | None = None
    layout: tuple | None = None


def spec_grammar_bitmask_for_tt_batch(
    *,
    bitmask: torch.Tensor,
    structured_output_request_ids: Sequence[str],
    rows_per_request: Mapping[str, int],
    row_req_ids: Sequence[str | None],
    batch_length: int,
    width: int | None,
    last: LastGrammarBlock | None = None,
) -> torch.Tensor:
    """Unpack a speculating launch's bitmask into the TT batch layout.

    On a launch with ``num_speculative_tokens`` set, vLLM's
    ``StructuredOutputManager.grammar_bitmask`` writes each structured request
    ``1 + len(scheduled_spec_decode_tokens[req])`` consecutive rows: row ``j``
    is the grammar after the request's first ``j`` scheduled drafts, and the
    last row is the bonus. An asynchronous launch schedules ``-1``
    placeholders there, and every step of it reserves them, prefill and plain
    decode included, so a request owns several rows even on a step that
    verifies nothing. Row 0 is always the grammar at the request's committed
    output, whatever was scheduled.

    ``width=None`` returns ``[batch_length, W]``, each request's row 0, for a
    step that commits one token per row. ``width=w`` returns
    ``[batch_length, w, W]``: column ``j`` is the request's row ``j`` while it
    has one and all ones past that. A row with no structured request is all
    ones throughout, which is -1.

    Raises when ``rows_per_request`` does not account for the bitmask exactly,
    because a request whose row count is wrong shifts the mask of every
    structured request after it.

    ``last`` holds the block of the call before. If this one would have the
    same shape and words, that same tensor is returned: a grammar's row often
    stays what it was, and the caller can then tell by the object.
    """
    first_row: dict[str, int] = {}
    offset = 0
    for req_id in structured_output_request_ids:
        count = rows_per_request.get(req_id)
        if count is None or count < 1:
            raise RuntimeError(
                f"structured request {req_id} has a grammar bitmask but this "
                f"step recorded {count!r} bitmask rows for it, so its rows "
                "cannot be located"
            )
        first_row[req_id] = offset
        offset += count
    if offset != int(bitmask.shape[0]):
        raise RuntimeError(
            f"the grammar bitmask has {int(bitmask.shape[0])} rows, but the "
            f"scheduled drafts account for {offset} across "
            f"{list(structured_output_request_ids)}; the scheduler and this "
            "step disagree about how many rows each request owns"
        )

    # NumPy views: each slice copied or compared below costs several times more
    # as a torch call.
    source = bitmask.numpy()
    columns = 1 if width is None else width
    shape = (batch_length, columns, source.shape[1])
    # Per batch row that owns bitmask rows: the first of them, and how many.
    owned = {
        row: (first_row[req_id], min(columns, rows_per_request[req_id]))
        for row, req_id in enumerate(row_req_ids[:batch_length])
        if req_id in first_row
    }
    layout = (shape, width is None, {row: count for row, (_, count) in owned.items()})
    if last is not None and last.layout == layout:
        kept = last.bitmask.numpy().reshape(shape)
        if all(
            (kept[row, :count] == source[start : start + count]).all()
            for row, (start, count) in owned.items()
        ):
            return last.bitmask

    unpacked = np.empty(shape, dtype=source.dtype)
    for row in range(batch_length):
        start, count = owned.get(row, (0, 0))
        unpacked[row, :count] = source[start : start + count]
        unpacked[row, count:] = -1
    block = torch.from_numpy(unpacked[:, 0] if width is None else unpacked)
    if last is not None:
        last.bitmask, last.layout = block, layout
    return block
