# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

import sys
from types import SimpleNamespace

import pytest
import torch

# `TTPlatform.check_and_update_config` records its results on the class rather
# than on the config it is handed, so one test that calls it configures every
# test that runs after it, across files.
_TT_PLATFORM_CONFIG_ATTRS = (
    "_standard_dp_visible_device_groups",
    "_standard_dp_mesh_grids",
    "sample_on_device_mode",
    "always_compat_sampling",
    "_tt_vllm_config",
)


@pytest.fixture(autouse=True)
def host_top_k_top_p_without_triton(monkeypatch):
    # vLLM's apply_top_k_top_p takes Triton whenever the package imports, on
    # any device. The references and harnesses here run vLLM's own Sampler on
    # CPU logits under the TT platform, which a venv with CUDA and Triton would
    # send to a GPU kernel that fails in num_compute_units. Pin them to the
    # PyTorch path a Triton-free host takes; the plugin's own host sampler does
    # not read the flag (test_host_logits_never_take_the_triton_filter).
    from vllm.v1.sample.ops import topk_topp_sampler

    monkeypatch.setattr(topk_topp_sampler, "HAS_TRITON", False)


@pytest.fixture(autouse=True)
def reset_tt_platform_class_state():
    # Deferred: importing the platform from conftest runs before vLLM has
    # finished resolving its platform plugins, and that import is circular.
    import vllm.v1.engine.async_llm as async_llm
    import vllm.v1.engine.core as engine_core
    import vllm.v1.engine.core_client as core_client
    import vllm.v1.engine.input_processor as input_processor
    from vllm.config.speculative import SpeculativeConfig
    from vllm.entrypoints.launchers.utils import server_utils

    from vllm_tt_plugin.platform import TTPlatform

    saved_lifespan = server_utils.lifespan
    saved_lifespan_aliases = {
        name: module.lifespan
        for name in ("vllm.entrypoints.launchers.app",)
        if (module := sys.modules.get(name)) is not None and hasattr(module, "lifespan")
    }
    saved_empty_cache = torch.accelerator.empty_cache

    unset = object()
    saved = {
        name: TTPlatform.__dict__.get(name, unset) for name in _TT_PLATFORM_CONFIG_ATTRS
    }
    saved_process_inputs = input_processor.InputProcessor.process_inputs
    saved_original_process_inputs = input_processor.__dict__.get(
        "_tt_original_process_inputs", unset
    )
    from vllm.sampling_params import SamplingParams

    saved_validate_spec_decode = SamplingParams.__dict__["_validate_spec_decode"]
    saved_add_streaming_input_request = async_llm.AsyncLLM._add_streaming_input_request
    saved_generate = async_llm.AsyncLLM.generate
    saved_original_add_streaming_input_request = async_llm.__dict__.get(
        "_tt_original_add_streaming_input_request", unset
    )
    # The engine-core patches read the strict width accessor, so a wrapper
    # leaked across tests raises for any config lacking the TT setup key.
    saved_reset_prefix_cache = engine_core.EngineCore.reset_prefix_cache
    saved_pause_scheduler = engine_core.EngineCore.pause_scheduler
    saved_proc_pause_scheduler = engine_core.EngineCoreProc.pause_scheduler
    saved_original_reset_prefix_cache = engine_core.__dict__.get(
        "_tt_original_reset_prefix_cache", unset
    )
    saved_original_pause_scheduler = engine_core.__dict__.get(
        "_tt_original_pause_scheduler", unset
    )
    # The early-next-pass engine-core registry (``early_next_pass``).
    saved_run_busy_loop = engine_core.EngineCoreProc.__dict__["run_busy_loop"]
    saved_original_run_busy_loop = engine_core.__dict__.get(
        "_tt_original_run_busy_loop", unset
    )
    # The DP routing patch wraps one method the load-balancing client defines
    # and one it inherits, so each is restored to its own class dict state.
    dp_client = core_client.DPLBAsyncMPClient
    saved_dp_client_methods = {
        name: dp_client.__dict__.get(name, unset)
        for name in ("get_core_engine_for_request", "reset_prefix_cache_async")
    }
    saved_dp_client_markers = {
        name: core_client.__dict__.get(name, unset)
        for name in (
            "_tt_original_get_core_engine_for_request",
            "_tt_original_dp_reset_prefix_cache_async",
        )
    }

    # The Tekken pieces patch (``_install_tt_mistral_detok_patch``).
    import vllm.tokenizers.mistral as mistral_tokenizers

    saved_convert_ids_to_tokens = mistral_tokenizers.MistralTokenizer.__dict__[
        "convert_ids_to_tokens"
    ]
    saved_original_convert_ids_to_tokens = mistral_tokenizers.__dict__.get(
        "_tt_original_convert_ids_to_tokens", unset
    )

    # The mtp draft-config mapping (``_install_tt_mtp_model_type_patch``).
    spec_config = SpeculativeConfig
    saved_spec_config_attrs = {
        name: spec_config.__dict__.get(name, unset)
        for name in ("hf_config_override", "_tt_original_hf_config_override")
    }

    yield

    mistral_tokenizers.MistralTokenizer.convert_ids_to_tokens = (
        saved_convert_ids_to_tokens
    )
    if saved_original_convert_ids_to_tokens is unset:
        mistral_tokenizers.__dict__.pop("_tt_original_convert_ids_to_tokens", None)
    else:
        mistral_tokenizers._tt_original_convert_ids_to_tokens = (
            saved_original_convert_ids_to_tokens
        )
    for name, value in saved_spec_config_attrs.items():
        if value is unset:
            if name in spec_config.__dict__:
                delattr(spec_config, name)
        else:
            setattr(spec_config, name, value)
    for name, value in saved_dp_client_methods.items():
        if value is unset:
            if name in dp_client.__dict__:
                delattr(dp_client, name)
        else:
            setattr(dp_client, name, value)
    for name, value in saved_dp_client_markers.items():
        if value is unset:
            core_client.__dict__.pop(name, None)
        else:
            setattr(core_client, name, value)

    server_utils.lifespan = saved_lifespan
    for name in ("vllm.entrypoints.launchers.app",):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "lifespan"):
            if name in saved_lifespan_aliases:
                module.lifespan = saved_lifespan_aliases[name]
            elif getattr(module.lifespan, "_tt_lifespan_gc_patch", False):
                module.lifespan = saved_lifespan
    torch.accelerator.empty_cache = saved_empty_cache

    engine_core.EngineCore.reset_prefix_cache = saved_reset_prefix_cache
    engine_core.EngineCore.pause_scheduler = saved_pause_scheduler
    engine_core.EngineCoreProc.pause_scheduler = saved_proc_pause_scheduler
    if saved_original_reset_prefix_cache is unset:
        engine_core.__dict__.pop("_tt_original_reset_prefix_cache", None)
    else:
        engine_core._tt_original_reset_prefix_cache = saved_original_reset_prefix_cache
    if saved_original_pause_scheduler is unset:
        engine_core.__dict__.pop("_tt_original_pause_scheduler", None)
    else:
        engine_core._tt_original_pause_scheduler = saved_original_pause_scheduler
    engine_core.EngineCoreProc.run_busy_loop = saved_run_busy_loop
    if saved_original_run_busy_loop is unset:
        engine_core.__dict__.pop("_tt_original_run_busy_loop", None)
    else:
        engine_core._tt_original_run_busy_loop = saved_original_run_busy_loop

    async_llm.AsyncLLM._add_streaming_input_request = saved_add_streaming_input_request
    async_llm.AsyncLLM.generate = saved_generate
    if saved_original_add_streaming_input_request is unset:
        async_llm.__dict__.pop("_tt_original_add_streaming_input_request", None)
    else:
        async_llm._tt_original_add_streaming_input_request = (
            saved_original_add_streaming_input_request
        )

    SamplingParams._validate_spec_decode = saved_validate_spec_decode
    input_processor.InputProcessor.process_inputs = saved_process_inputs
    if saved_original_process_inputs is unset:
        input_processor.__dict__.pop("_tt_original_process_inputs", None)
    else:
        input_processor._tt_original_process_inputs = saved_original_process_inputs

    for name, value in saved.items():
        if value is unset:
            if name in TTPlatform.__dict__:
                delattr(TTPlatform, name)
        else:
            setattr(TTPlatform, name, value)


@pytest.fixture
def vllm_config() -> SimpleNamespace:
    return SimpleNamespace(
        additional_config={},
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            data_parallel_size_local=1,
            data_parallel_rank=0,
            data_parallel_rank_local=0,
            data_parallel_index=0,
            data_parallel_external_lb=False,
            data_parallel_hybrid_lb=False,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            world_size=1,
            local_world_size=1,
            assigned_physical_gpu_ids=None,
            worker_cls="auto",
            data_parallel_backend="mp",
            nnodes=1,
            node_rank=0,
            # Seeded with vLLM's own default so the assertions below catch a
            # plugin-side override rather than the absence of one.
            dp_engine_core_proc_cls="vllm.v1.engine.core.DPEngineCoreProc",
        ),
        model_config=SimpleNamespace(
            model="dummy",
            hf_config=SimpleNamespace(architectures=["DummyModel"]),
            max_logprobs=10,
            max_model_len=4,
            original_max_model_len=None,
            is_moe=False,
            multimodal_config=None,
            get_sliding_window=lambda: None,
        ),
        scheduler_config=SimpleNamespace(
            enable_chunked_prefill=False,
            async_scheduling=False,
            scheduler_cls=None,
            max_num_seqs=4,
            max_num_batched_tokens=4,
            verify_max_model_len=lambda _max_model_len: None,
        ),
        speculative_config=None,
        lora_config=None,
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        structured_outputs_config=SimpleNamespace(disable_any_whitespace=False),
    )
