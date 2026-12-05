# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

import vllm.config  # noqa: F401  # finish vLLM init before the plugin package

import vllm_tt_plugin.platform as tt_platform

TEXT_CONFIG = {
    "model_type": "qwen4_moe_text",
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "hc_count": 4,
    "mtp_num_hidden_layers": 1,
}


def _qwen4_moe_config():
    from transformers import AutoConfig

    return AutoConfig.for_model(
        "qwen4_moe",
        architectures=["Qwen4MoeForConditionalGeneration"],
        text_config=dict(TEXT_CONFIG),
        vision_config={"model_type": "qwen4_moe_vision"},
    )


def test_qwen4_moe_config_types_are_loadable_by_autoconfig():
    from transformers import AutoConfig

    tt_platform._register_qwen4_moe_hf_configs()
    # Registering again must not raise (general plugins run in every process).
    tt_platform._register_qwen4_moe_hf_configs()

    config = _qwen4_moe_config()
    assert config.model_type == "qwen4_moe"
    assert config.text_config.model_type == "qwen4_moe_text"
    assert config.vision_config.model_type == "qwen4_moe_vision"
    # The text fields pass through the shared schema.
    assert (config.text_config.hidden_size, config.text_config.num_hidden_layers) == (
        2048,
        40,
    )
    for model_type in ("qwen4_moe_text", "qwen4_moe_vision"):
        assert AutoConfig.for_model(model_type).model_type == model_type
    # The family's existing type is untouched.
    assert AutoConfig.for_model("qwen4_exp").model_type == "qwen4_exp"
