# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""A model declaring ``prefill_reads_whole_sequence`` gets at most one
prefilling request per step: the next chunk of the prompt under way, or one
newly admitted prompt. Driven through the real vLLM scheduler."""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_tt_plugin.config import get_tt_prefill_reads_whole_sequence
from vllm_tt_plugin.scheduler import TTScheduler

BLOCK_SIZE = 16
MAX_MODEL_LEN = 2048
CHUNK = 128  # the default prefill_chunk_alignment
LOCAL_MODEL_CONFIG = Path(__file__).parent / "model_configs" / "qwen2"


class _WholeSequenceModel:
    model_capabilities = {
        "supports_chunked_prefill": True,
        "prefill_reads_whole_sequence": True,
    }


class _ChunkModel:
    model_capabilities = {"supports_chunked_prefill": True}


@contextmanager
def _resolve(model_class):
    with (
        patch("vllm_tt_plugin.platform.TTPlatform._tt_vllm_config", None),
        patch("vllm_tt_plugin.platform.register_tt_models"),
        patch(
            "vllm_tt_plugin.platform._resolve_standard_dp_visible_device_groups",
            return_value=None,
        ),
        patch(
            "vllm.model_executor.models.registry.ModelRegistry.get_supported_archs",
            return_value=["TTQwen2ForCausalLM"],
        ),
        patch(
            "vllm.model_executor.model_loader.utils.get_model_architecture",
            return_value=(model_class, None),
        ),
    ):
        yield


def _scheduler(model_class, max_num_seqs=3) -> TTScheduler:
    model_config = ModelConfig(
        model=str(LOCAL_MODEL_CONFIG),
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    model_config.max_model_len = MAX_MODEL_LEN
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_model_len=MAX_MODEL_LEN,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=CHUNK,
        async_scheduling=False,
        is_encoder_decoder=model_config.is_encoder_decoder,
    )
    cache_config = CacheConfig(
        block_size=BLOCK_SIZE,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=False,
    )
    with _resolve(model_class):
        config = VllmConfig(
            scheduler_config=scheduler_config,
            model_config=model_config,
            cache_config=cache_config,
            parallel_config=ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
        )
    config.scheduler_config.async_scheduling = False
    num_blocks = max_num_seqs * MAX_MODEL_LEN // BLOCK_SIZE + 2
    cache_config.num_gpu_blocks = num_blocks
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )
    return TTScheduler(
        vllm_config=config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK_SIZE,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(config),
    )


def _request(request_id: str, prompt_length: int, max_tokens: int = 64) -> Request:
    init_none_hash(sha256)
    sampling_params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    sampling_params.update_from_generation_config({}, eos_token_id=2)
    return Request(
        request_id=request_id,
        prompt_token_ids=[1] * prompt_length,
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )


def _step(scheduler: TTScheduler) -> dict[str, int]:
    """Schedule and commit one step; every request whose prompt is done
    samples a token. Returns the prefilling requests' scheduled tokens (and
    the decodes', marked by a negative count)."""
    out = scheduler.schedule()
    ids = list(out.num_scheduled_tokens)
    sampled = []
    rows = {}
    for req_id in ids:
        request = scheduler.requests[req_id]
        n = out.num_scheduled_tokens[req_id]
        # num_computed_tokens already counts this step's tokens.
        before = request.num_computed_tokens - n
        prefilling = before < request.num_prompt_tokens
        rows[req_id] = n if prefilling else -n
        done = request.num_computed_tokens >= request.num_prompt_tokens
        sampled.append([5] if done else [])
    scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={r: i for i, r in enumerate(ids)},
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    return rows


def _prefilling(rows):
    return sorted(r for r, n in rows.items() if n > 0)


def test_the_platform_stores_the_declaration_for_the_scheduler():
    assert get_tt_prefill_reads_whole_sequence(
        _scheduler(_WholeSequenceModel).vllm_config
    )
    assert not get_tt_prefill_reads_whole_sequence(_scheduler(_ChunkModel).vllm_config)


def test_a_second_prompt_waits_until_the_prompt_under_way_is_done():
    """Two prompts arriving while a third request decodes: B's chunks all run
    before C gets any, never in the same step, with decode steps between."""
    scheduler = _scheduler(_WholeSequenceModel)
    scheduler.add_request(_request("A", 32))
    assert _prefilling(_step(scheduler)) == ["A"]
    scheduler.add_request(_request("B", 5 * CHUNK))
    scheduler.add_request(_request("C", 3 * CHUNK))
    order = []
    decode_steps = 0
    for _ in range(40):
        rows = _step(scheduler)
        prefilling = _prefilling(rows)
        assert len(prefilling) <= 1, rows
        if prefilling:
            assert rows[prefilling[0]] <= CHUNK
            order.append(prefilling[0])
        else:
            decode_steps += 1
        if scheduler.requests["C"].num_computed_tokens >= 3 * CHUNK:
            break
    assert order == ["B"] * 5 + ["C"] * 3
    assert decode_steps >= 3  # the running request still decodes between chunks


def test_a_lone_waiting_queue_admits_one_prompt_per_step():
    """Two short prompts that would fit one step's budget run in two steps."""
    scheduler = _scheduler(_WholeSequenceModel)
    scheduler.add_request(_request("A", 16))
    scheduler.add_request(_request("B", 16))
    assert _prefilling(_step(scheduler)) == ["A"]
    rows = _step(scheduler)
    assert _prefilling(rows) == ["B"]


def test_a_model_without_the_declaration_keeps_vllm_s_admission():
    """The rule is gated on the declaration: two prompts share a step."""
    scheduler = _scheduler(_ChunkModel)
    scheduler.add_request(_request("A", 32))
    _step(scheduler)
    scheduler.add_request(_request("B", 5 * CHUNK))
    scheduler.add_request(_request("C", 3 * CHUNK))
    shared = False
    for _ in range(20):
        if len(_prefilling(_step(scheduler))) > 1:
            shared = True
            break
    assert shared


@pytest.mark.parametrize("held", [1, 2])
def test_extra_partial_prompts_are_held_and_finish_in_turn(held):
    """Partial prompts left over (e.g. from before the model's plan dropped
    one) are advanced one at a time, oldest first, and none is lost."""
    scheduler = _scheduler(_WholeSequenceModel, max_num_seqs=held + 1)
    names = [f"P{i}" for i in range(held + 1)]
    for name in names:
        scheduler.add_request(_request(name, 2 * CHUNK))
    # Admit them all as partials through vLLM's own rule, then switch the
    # TT rule on.
    scheduler._one_prefill_per_step = False
    _step(scheduler)
    assert all(scheduler.requests[n].is_prefill_chunk for n in names)
    scheduler._one_prefill_per_step = True
    order = []
    for _ in range(10):
        prefilling = _prefilling(_step(scheduler))
        assert len(prefilling) <= 1
        order += prefilling
        if not any(scheduler.requests[n].is_prefill_chunk for n in names):
            break
    assert order == names
    assert sorted(r.request_id for r in scheduler.running) == names
