# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""``device_min_p``: a model whose device sampler applies each row's min_p.

Declared, min_p reaches the model in ``TTMinPSamplingParams``, does not route a
step to host sampling, and is admitted on a speculating launch whose plan
serves only ``argmax_ids``. Undeclared (every model before this capability),
nothing changes: models receive the plain ``TTSamplingParams``, min_p routes to
the host, and vLLM refuses min_p under speculation.
"""

from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams
from vllm.utils import torch_utils
from vllm.v1.sample.logits_processor import build_logitsprocs
from vllm.v1.sample.logits_processor.builtin import MinPLogitsProcessor
from vllm.v1.worker.gpu_input_batch import CachedRequestState

import vllm_tt_plugin  # noqa: F401  (activates tt platform / ttnn import)
from tests.test_block_request_validation import (
    ARModel,
    _ar_config,
    _patch_model_resolution,
)
from vllm_tt_plugin.config import (
    get_tt_device_min_p,
    store_tt_device_min_p,
    store_tt_spec_plan,
)
from vllm_tt_plugin.input_batch import InputBatch, SamplingInputBatch
from vllm_tt_plugin.model_input import (
    TTMinPSamplingParams,
    TTSamplingParams,
    model_sampling_fields,
    slice_tt_sampling_params,
)
from vllm_tt_plugin.model_runner import TTModelRunner, add_host_min_p_processor
from vllm_tt_plugin.platform import (
    TTPlatform,
    _install_tt_spec_min_p_patch,
    _tt_request_vllm_config,
)
from vllm_tt_plugin.spec_decode import (
    ACCEPT_MODE_ARGMAX_IDS,
    ACCEPT_MODE_LOGITS,
    SpecPlan,
)

VOCAB = 16
BLOCK = 16
MAX_MODEL_LEN = 128


@pytest.fixture(autouse=True)
def _disable_pinned_memory(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)


# --- the model-call parameters ------------------------------------------------


def _rows(min_p=(0.0, 0.005, 0.1)):
    n = len(min_p)
    return TTMinPSamplingParams(
        temperature=torch.ones(n),
        top_k=torch.full((n,), VOCAB, dtype=torch.int32),
        top_p=torch.ones(n),
        presence_penalty=torch.zeros(n),
        frequency_penalty=torch.zeros(n),
        repetition_penalty=torch.ones(n),
        seed=torch.full((n,), 7, dtype=torch.int64),
        num_logprobs=torch.full((n,), -2, dtype=torch.int32),
        enable_log_probs=torch.zeros(n, dtype=torch.bool),
        min_p=torch.tensor(min_p),
    )


def test_an_undeclaring_model_gets_the_plain_params_without_min_p():
    cls, values = model_sampling_fields(_rows(), device_min_p=False)
    assert cls is TTSamplingParams
    assert "min_p" not in values
    built = cls(**values)
    assert type(built) is TTSamplingParams
    assert {f.name for f in fields(built)} == {f.name for f in fields(TTSamplingParams)}
    assert built.temperature == [1.0, 1.0, 1.0]


def test_a_declaring_model_gets_each_row_s_min_p():
    cls, values = model_sampling_fields(_rows(), device_min_p=True)
    assert cls is TTMinPSamplingParams
    built = cls(**values)
    assert isinstance(built, TTSamplingParams)
    assert built.min_p == pytest.approx([0.0, 0.005, 0.1])


def test_a_declaring_model_refuses_rows_without_min_p():
    plain = TTSamplingParams(
        temperature=torch.ones(2), top_k=torch.ones(2), top_p=torch.ones(2)
    )
    with pytest.raises(ValueError, match="TTSamplingParams"):
        model_sampling_fields(plain, device_min_p=True)


# --- the persistent batch carries min_p per row ----------------------------------


def _batch(*, speculative: bool = False) -> InputBatch:
    config = SimpleNamespace(
        speculative_config=object() if speculative else None,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )
    return InputBatch(
        max_num_reqs=4,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        vocab_size=VOCAB,
        block_sizes=[BLOCK],
        kernel_block_sizes=[BLOCK],
        logitsprocs=build_logitsprocs(
            config, torch.device("cpu"), is_pin_memory=False, is_pooling_model=False
        ),
    )


def _request(req_id: str, **params) -> CachedRequestState:
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=SamplingParams(**params),
        generator=None,
        block_ids=([],),
        num_computed_tokens=0,
        output_token_ids=[],
    )


def test_rows_carry_their_min_p_through_add_slice_and_condense():
    batch = _batch()
    batch.add_request(_request("a", temperature=1.0, min_p=0.005))
    batch.add_request(_request("b", temperature=1.0, min_p=0.0))
    batch.add_request(_request("c", temperature=1.0, min_p=0.2))
    rows = [batch.req_id_to_index[r] for r in ("a", "b", "c")]
    sliced = slice_tt_sampling_params(batch.sampling, torch.tensor(rows))
    assert isinstance(sliced, TTMinPSamplingParams)
    assert sliced.min_p.tolist() == pytest.approx([0.005, 0.0, 0.2])

    removed = batch.remove_request("a")
    batch.condense([removed])
    row_c = batch.req_id_to_index["c"]
    assert batch.sampling.min_p[row_c].item() == pytest.approx(0.2)


def test_the_default_row_has_min_p_off():
    sampling = SamplingInputBatch(2)
    assert sampling.min_p.tolist() == [0.0, 0.0]


# --- routing ------------------------------------------------------------------------


def _routing_runner(batch: InputBatch, capabilities: dict):
    runner = SimpleNamespace(
        sample_on_device_mode="all",
        seeded_sampling_policy="auto",
        num_devices=2,
        tt_data_parallel_size=1,
        model=SimpleNamespace(model_capabilities=capabilities),
        model_config=SimpleNamespace(logits_processors=[]),
        input_batch=batch,
    )
    return runner


@pytest.mark.parametrize("declared", [False, True])
def test_min_p_routes_to_host_only_for_an_undeclaring_model(declared):
    batch = _batch()
    batch.add_request(_request("a", temperature=1.0, min_p=0.005))
    batch.refresh_logitsprocs()
    capabilities = {"supports_sample_on_device": True}
    if declared:
        capabilities["device_min_p"] = True
    runner = _routing_runner(batch, capabilities)
    assert TTModelRunner.check_perform_device_sampling(runner, True, False) is declared


def test_logit_bias_still_routes_to_host_for_a_declaring_model():
    batch = _batch()
    batch.add_request(_request("a", temperature=1.0, min_p=0.005, logit_bias={1: 2.0}))
    batch.refresh_logitsprocs()
    runner = _routing_runner(
        batch, {"supports_sample_on_device": True, "device_min_p": True}
    )
    assert TTModelRunner.check_perform_device_sampling(runner, True, False) is False


def test_has_active_logitsprocs_ignores_min_p_only_when_asked():
    batch = _batch()
    batch.add_request(_request("a", temperature=1.0, min_p=0.1))
    batch.refresh_logitsprocs()
    assert batch.sampling.has_active_logitsprocs() is True
    assert batch.sampling.has_active_logitsprocs(ignore_min_p=True) is False


# --- host-sampled steps of a speculating launch keep min_p ----------------------


@pytest.mark.parametrize(
    ("declared", "speculative", "added"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_load_model_adds_the_host_min_p_processor_only_where_vllm_built_none(
    monkeypatch, declared, speculative, added
):
    config = SimpleNamespace(
        speculative_config=object() if speculative else None,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )
    procs = build_logitsprocs(
        config, torch.device("cpu"), is_pin_memory=False, is_pooling_model=False
    )
    before = sum(isinstance(p, MinPLogitsProcessor) for p in procs.all)
    model = SimpleNamespace(
        model_capabilities={"device_min_p": True} if declared else {}
    )

    class _Loader:
        def __init__(self, _load_config):
            pass

        def load_model(self, **_kwargs):
            return model

    monkeypatch.setattr("vllm_tt_plugin.model_runner.TTModelLoader", _Loader)
    runner = SimpleNamespace(
        load_config=None,
        model_config=None,
        supports_device_grammar=False,
        speculative_config=config.speculative_config,
        vllm_config=config,
        _host_logitsprocs=procs,
    )
    TTModelRunner.load_model(runner)
    assert runner.model is model
    after = sum(isinstance(p, MinPLogitsProcessor) for p in procs.all)
    assert after - before == (1 if added else 0)


def test_the_added_processor_applies_min_p_on_a_speculating_batch():
    config = SimpleNamespace(
        speculative_config=object(),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )
    procs = build_logitsprocs(
        config, torch.device("cpu"), is_pin_memory=False, is_pooling_model=False
    )
    add_host_min_p_processor(procs, config)
    add_host_min_p_processor(procs, config)  # idempotent
    assert sum(isinstance(p, MinPLogitsProcessor) for p in procs.all) == 1
    batch = InputBatch(
        max_num_reqs=4,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        vocab_size=VOCAB,
        block_sizes=[BLOCK],
        kernel_block_sizes=[BLOCK],
        logitsprocs=procs,
    )
    batch.add_request(_request("a", temperature=1.0, min_p=0.5))
    batch.refresh_logitsprocs()
    (proc,) = [p for p in procs.all if isinstance(p, MinPLogitsProcessor)]
    logits = torch.zeros(4, VOCAB)
    row = batch.req_id_to_index["a"]
    logits[row, 0] = 5.0  # p(others) << 0.5 * p(token 0)
    out = proc.apply(logits.clone())
    assert torch.isinf(out[row, 1:]).all() and out[row, 0] == 5.0


# --- request admission on a speculating launch ------------------------------------


def _plan(*modes: str) -> SpecPlan:
    return SpecPlan(
        effective_k=2,
        lanes_per_request=1,
        extra_bytes_per_seq=0,
        extra_bytes_per_token=0,
        accept_modes=modes,
        drafter_state="internal",
        supports_narrow_decode=True,
    )


def _engine_config(*, declared: bool, modes=(ACCEPT_MODE_ARGMAX_IDS,)):
    config = SimpleNamespace(additional_config={}, speculative_config=object())
    store_tt_device_min_p(config, declared)
    store_tt_spec_plan(config, _plan(*modes))
    return config


def _validate(params: SamplingParams, engine_config) -> None:
    _install_tt_spec_min_p_patch()
    token = _tt_request_vllm_config.set(engine_config)
    try:
        params._validate_spec_decode(object())
    finally:
        _tt_request_vllm_config.reset(token)


def test_a_declaring_argmax_launch_admits_min_p():
    params = SamplingParams(temperature=1.0, min_p=0.005)
    _validate(params, _engine_config(declared=True))
    assert params.min_p == 0.005  # the caller's params are untouched


def test_a_declaring_launch_still_refuses_logit_bias():
    params = SamplingParams(temperature=1.0, min_p=0.005, logit_bias={1: 1.0})
    with pytest.raises(VLLMValidationError, match="not yet supported"):
        _validate(params, _engine_config(declared=True))


@pytest.mark.parametrize(
    ("declared", "modes"),
    [
        (False, (ACCEPT_MODE_ARGMAX_IDS,)),
        (True, (ACCEPT_MODE_LOGITS,)),
        (True, (ACCEPT_MODE_ARGMAX_IDS, ACCEPT_MODE_LOGITS)),
    ],
)
def test_min_p_stays_refused_elsewhere(declared, modes):
    params = SamplingParams(temperature=1.0, min_p=0.005)
    with pytest.raises(VLLMValidationError, match="min_p"):
        _validate(params, _engine_config(declared=declared, modes=modes))


def test_min_p_stays_refused_outside_a_request():
    _install_tt_spec_min_p_patch()
    with pytest.raises(VLLMValidationError, match="min_p"):
        SamplingParams(temperature=1.0, min_p=0.005)._validate_spec_decode(object())


def test_a_non_speculating_launch_is_unaffected():
    params = SamplingParams(temperature=1.0, min_p=0.005)
    _install_tt_spec_min_p_patch()
    params._validate_spec_decode(None)


# --- the declaration -------------------------------------------------------------


class DeviceMinPModel(ARModel):
    model_capabilities = {**ARModel.model_capabilities, "device_min_p": True}


class DeviceMinPWithoutSamplerModel(ARModel):
    model_capabilities = {
        **ARModel.model_capabilities,
        "supports_sample_on_device": False,
        "device_min_p": True,
    }


class NonBooleanDeviceMinPModel(ARModel):
    model_capabilities = {**ARModel.model_capabilities, "device_min_p": "yes"}


@pytest.mark.parametrize(
    ("model_class", "stored"), [(ARModel, False), (DeviceMinPModel, True)]
)
def test_startup_stores_the_declaration(monkeypatch, model_class, stored):
    config = _ar_config()
    _patch_model_resolution(monkeypatch, model_class)
    TTPlatform.check_and_update_config(config)
    assert get_tt_device_min_p(config) is stored


@pytest.mark.parametrize(
    ("model_class", "match"),
    [
        (DeviceMinPWithoutSamplerModel, "supports_sample_on_device"),
        (NonBooleanDeviceMinPModel, "as a boolean"),
    ],
)
def test_startup_refuses_an_invalid_declaration(monkeypatch, model_class, match):
    config = _ar_config()
    _patch_model_resolution(monkeypatch, model_class)
    with pytest.raises(ValueError, match=match):
        TTPlatform.check_and_update_config(config)
