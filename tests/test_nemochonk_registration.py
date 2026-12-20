# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

import json

import vllm.config  # noqa: F401  # finish vLLM init before the plugin package

import vllm_tt_plugin.platform as tt_platform

# The fields the tt-metal model writes into the served config.json (from the
# checkpoint's params.json): what vLLM's ModelConfig reads for a TT launch.
CONFIG = {
    "model_type": "nemochonk",
    "architectures": ["NemoChonkForCausalLM"],
    "hidden_size": 3072,
    "num_hidden_layers": 72,
    "num_attention_heads": 16,
    "num_key_value_heads": 1,
    "head_dim": 256,
    "vocab_size": 262144,
    "max_position_embeddings": 1048576,
    "num_nextn_predict_layers": 1,
}


def test_nemochonk_config_type_is_loadable_by_autoconfig():
    from transformers import AutoConfig

    tt_platform._register_nemochonk_hf_config()
    # Registering again must not raise (general plugins run in every process).
    tt_platform._register_nemochonk_hf_config()

    config = AutoConfig.for_model(**CONFIG)
    assert config.model_type == "nemochonk"
    assert (config.hidden_size, config.head_dim, config.num_key_value_heads) == (
        3072,
        256,
        1,
    )


def test_nemochonk_config_json_loads_through_vllm_model_config(tmp_path, monkeypatch):
    from vllm import ModelRegistry
    from vllm.config import ModelConfig

    tt_platform._register_nemochonk_hf_config()
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    # vLLM resolves the architecture while building ModelConfig; the TT launch
    # registers the adapter, here any text-generation class stands in for it.
    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    ModelRegistry.register_model(
        "NemoChonkForCausalLM", "vllm.model_executor.models.llama:LlamaForCausalLM"
    )
    model_config = ModelConfig(
        model=str(tmp_path), config_format="hf", max_model_len=32768
    )
    assert model_config.hf_config.model_type == "nemochonk"
    assert model_config.get_head_size() == 256
    assert model_config.get_vocab_size() == 262144
