# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""A refused request raises when ``AsyncLLM.generate`` is called.

The OpenAI servers call ``generate`` without awaiting it and, for a streaming
request, hand the returned generator to the response body. A refusal raised
only once that generator runs reaches the client inside a ``200`` stream.
"""

import asyncio
from types import SimpleNamespace

import pytest
import vllm.platforms
import vllm.v1.engine.async_llm as async_llm
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams

from vllm_tt_plugin.platform import (
    TTPlatform,
    _install_tt_eager_request_validation_patch,
    _tt_request_vllm_config,
)

PROMPT = {"type": "token", "prompt_token_ids": [1, 2, 3]}


class _Processor:
    def __init__(self, calls):
        self.calls = calls
        parallel = SimpleNamespace(
            data_parallel_size=1, data_parallel_size_local=1, local_engines_only=False
        )
        self.vllm_config = SimpleNamespace(parallel_config=parallel)

    def _validate_params(self, params, supported_tasks):
        self.calls.append(("params", supported_tasks))
        if params.logit_bias:
            raise VLLMValidationError("logit_bias refused by vLLM")

    def _validate_lora(self, lora_request):
        self.calls.append(("lora", lora_request))

    def _validate_model_inputs(self, encoder_input, decoder_input):
        self.calls.append(("model_inputs", decoder_input))


@pytest.fixture
def engine(monkeypatch):
    """An AsyncLLM whose upstream ``generate`` records whether it ran."""
    calls = []

    async def upstream_generate(self, prompt, sampling_params, request_id, **kw):
        calls.append(("upstream_started", request_id))
        yield "output"

    monkeypatch.setattr(async_llm.AsyncLLM, "generate", upstream_generate)

    def validate_request(processed_inputs, params):
        calls.append(("platform", _tt_request_vllm_config.get()))
        TTPlatform.validate_request(processed_inputs, params)

    monkeypatch.setattr(
        vllm.platforms,
        "current_platform",
        SimpleNamespace(validate_request=validate_request),
    )
    monkeypatch.setattr(TTPlatform, "_tt_vllm_config", None)
    _install_tt_eager_request_validation_patch()

    llm = object.__new__(async_llm.AsyncLLM)
    llm.input_processor = _Processor(calls)
    llm._supported_tasks = ("generate",)
    return llm, calls


def _drain(gen):
    async def run():
        return [item async for item in gen]

    return asyncio.run(run())


def test_platform_refusal_raises_before_the_generator_exists(engine):
    llm, calls = engine
    with pytest.raises(VLLMValidationError, match="prompt_logprobs"):
        llm.generate(PROMPT, SamplingParams(prompt_logprobs=1), "r0")
    assert ("upstream_started", "r0") not in calls


def test_vllm_params_refusal_raises_before_the_platform_check(engine):
    llm, calls = engine
    with pytest.raises(VLLMValidationError, match="logit_bias"):
        llm.generate(PROMPT, SamplingParams(logit_bias={1: 1.0}), "r0")
    assert [c[0] for c in calls] == ["params"]


def test_served_request_runs_upstream_generate_unchanged(engine):
    llm, calls = engine
    gen = llm.generate(PROMPT, SamplingParams(max_tokens=4), "r0", lora_request=None)
    processor = llm.input_processor
    assert calls == [
        ("params", ("generate",)),
        ("lora", None),
        ("platform", processor.vllm_config),
        ("model_inputs", PROMPT),
    ]
    assert _tt_request_vllm_config.get() is None
    assert _drain(gen) == ["output"]
    assert calls[-1] == ("upstream_started", "r0")


def test_raw_prompts_keep_the_lazy_path(engine):
    llm, calls = engine
    gen = llm.generate("hello", SamplingParams(prompt_logprobs=1), "r0")
    assert calls == []
    assert _drain(gen) == ["output"]


def test_install_is_idempotent(engine):
    patched = async_llm.AsyncLLM.generate
    _install_tt_eager_request_validation_patch()
    assert async_llm.AsyncLLM.generate is patched
