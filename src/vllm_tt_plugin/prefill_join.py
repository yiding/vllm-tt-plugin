# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Which requests may share a prefill step, by how their first token is sampled.

A step samples all its rows on the device or all on the host
(``TTModelRunner.check_perform_device_sampling``). One row that needs the host
would therefore change how its companions' first tokens are drawn. This is that
rule read from a single waiting request, before any batch exists.
"""

from typing import TYPE_CHECKING, Any

from vllm.v1.request import Request

from vllm_tt_plugin.config import get_tt_device_min_p, get_tt_seeded_sampling_policy

if TYPE_CHECKING:
    from vllm.config import VllmConfig

PLAIN = "plain"
STRUCTURED = "structured"
# structured, but no grammar holds for the first token yet: a step of these alone
# may sample on the device
REASONING = "reasoning"


def first_token_kind(
    request: Request,
    vllm_config: "VllmConfig",
    max_device_top_k: int | None,
    structured_output_manager: Any,
) -> str | None:
    """``PLAIN``, ``STRUCTURED``, ``REASONING``, or ``None`` for a request that
    shares its step with no other: one that needs the host for a reason of its
    own, or that is not a generation."""
    params = request.sampling_params
    if params is None:
        return None
    needs_host = (
        params.logprobs is not None
        or params.prompt_logprobs is not None
        or params.presence_penalty != 0.0
        or params.frequency_penalty != 0.0
        or params.repetition_penalty != 1.0
        or params.min_tokens > 0
        or bool(params.logit_bias)
        or bool(params.bad_words)
        or params.allowed_token_ids is not None
        or bool(params.extra_args)
        or (params.min_p > 0.0 and not get_tt_device_min_p(vllm_config))
        or (
            params.seed is not None
            and get_tt_seeded_sampling_policy(vllm_config) == "host"
        )
        or (
            max_device_top_k is not None
            and params.temperature != 0.0
            and not 1 <= params.top_k <= max_device_top_k
        )
    )
    if needs_host:
        return None
    if not request.use_structured_output:
        return PLAIN
    constrained_from = structured_output_manager._get_constraint_start(request, [])
    return REASONING if constrained_from > 0 else STRUCTURED
