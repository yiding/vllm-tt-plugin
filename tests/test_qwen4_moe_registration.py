# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

import pickle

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


def test_mtp_draft_config_maps_qwen4_moe_to_the_upstream_mtp_branch():
    from vllm.config.speculative import SpeculativeConfig

    tt_platform._register_qwen4_moe_hf_configs()
    tt_platform._install_tt_mtp_model_type_patch()
    tt_platform._install_tt_mtp_model_type_patch()  # idempotent

    draft = SpeculativeConfig.hf_config_override(_qwen4_moe_config())
    assert draft.model_type == "qwen4_exp_mtp"
    assert draft.architectures == ["Qwen4ExpMTP"]
    assert (draft.n_predict, draft.hc_mult) == (1, 4)

    # The draft override vLLM hands the draft ModelConfig stays picklable.
    override = SpeculativeConfig.compose_draft_hf_overrides(None)
    assert (
        pickle.loads(pickle.dumps(override))(_qwen4_moe_config()).model_type
        == "qwen4_exp_mtp"
    )


def test_mtp_draft_config_mapping_leaves_other_model_types_alone():
    from transformers import AutoConfig
    from vllm.config.speculative import SpeculativeConfig

    # upstream's override, whether or not an earlier import installed the patch
    upstream = getattr(
        SpeculativeConfig,
        "_tt_original_hf_config_override",
        SpeculativeConfig.hf_config_override,
    )
    tt_platform._register_qwen4_moe_hf_configs()

    def configs():
        return (
            AutoConfig.for_model(
                "qwen4_exp",
                architectures=["Qwen4ExpForConditionalGeneration"],
                text_config={"hc_count": 4, "mtp_num_hidden_layers": 1},
            ),
            AutoConfig.for_model("llama", architectures=["LlamaForCausalLM"]),
        )

    def view(config):
        # to_dict reports the class's model_type; the override sets the instance's
        return config.model_type, config.to_dict()

    before = [view(upstream(config)) for config in configs()]
    tt_platform._install_tt_mtp_model_type_patch()
    after = [view(SpeculativeConfig.hf_config_override(config)) for config in configs()]
    assert after == before
    assert [model_type for model_type, _ in before] == ["qwen4_exp_mtp", "llama"]
