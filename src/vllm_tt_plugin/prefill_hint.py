# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""How many tokens of a waiting request the model still has to compute.

A model may keep a prefix cache of its own, which vLLM knows nothing about, so
vLLM's count of the tokens left is then too high. Such a model defines the
optional method named by ``PREFILL_TOKENS_LEFT_HOOK``::

    def prefill_tokens_left(self, tokens) -> int | None

``tokens`` is the request's whole sequence, a read-only int32 array. The same
object is passed for as long as the sequence is unchanged, so the model can
keep what it derives from it (prefix hashes). The answer is the number of
tokens a prefill would still compute, 1 to ``len(tokens)``, or ``None`` for "no
statement"; vLLM's count then applies.

The call comes from the scheduler, between two model calls. The model must not
touch the device. The answer is a hint: the model decides again when the
prefill runs, so a wrong one costs time and never correctness. A model should
still keep the cached state it counted on until its next call, because the
scheduler may hand it the whole uncached rest in one step.
"""

import weakref
from typing import Any

import numpy as np
from vllm.v1.request import Request

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)

PREFILL_TOKENS_LEFT_HOOK = "prefill_tokens_left"

# The model loaded in this process, if it defines the hook. The scheduler lives
# in the engine core process, as does the worker of the ``uni`` executor that TT
# launches run with. With another executor nothing is registered there and the
# scheduler uses vLLM's count.
_model: "weakref.ref[Any] | None" = None
_refused_answers: set[str] = set()


def register_prefill_hint(model: Any) -> None:
    """Called by the worker once its model is loaded; replaces the last one."""
    global _model
    _refused_answers.clear()
    defined = callable(getattr(model, PREFILL_TOKENS_LEFT_HOOK, None))
    _model = weakref.ref(model) if defined else None


def request_token_array(request: Request) -> np.ndarray:
    """The request's whole sequence, the same array while it is unchanged."""
    kept = getattr(request, "_tt_prefill_tokens", None)
    if kept is None or len(kept) != request.num_tokens:
        kept = np.array(request._all_token_ids, dtype=np.int32)
        kept.flags.writeable = False
        request._tt_prefill_tokens = kept
    return kept


def model_tokens_left(request: Request) -> int | None:
    """The model's answer for ``request``, or ``None`` when it makes none.

    An answer that is not a count of the request's tokens, or a call that
    raises, is logged once and counts as no answer: a hint must not end the
    engine.
    """
    model = _model() if _model is not None else None
    if model is None:
        return None
    try:
        left = getattr(model, PREFILL_TOKENS_LEFT_HOOK)(request_token_array(request))
        if left is None:
            return None
        if isinstance(left, bool) or int(left) != left:
            raise ValueError(f"not a number of tokens: {left!r}")
        if not 1 <= left <= request.num_tokens:
            raise ValueError(f"{left} of {request.num_tokens} tokens")
        return int(left)
    except Exception as error:  # noqa: BLE001
        what = type(error).__name__
        if what not in _refused_answers:
            _refused_answers.add(what)
            logger.warning(
                "%s of the model is ignored (%s: %s); vLLM's own count applies",
                PREFILL_TOKENS_LEFT_HOOK,
                what,
                error,
            )
        return None
