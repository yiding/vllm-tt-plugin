# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The worker loads the model under its own vLLM config.

A model class builds itself in ``initialize_vllm_model``, which receives no
``VllmConfig``. Upstream's GPU worker loads under ``set_current_vllm_config``,
so a model constructor can read the launch's settings (for example its
``speculative_config``) through ``get_current_vllm_config``; the TT worker
does the same.
"""

from types import SimpleNamespace

from vllm.config import get_current_vllm_config_or_none

from vllm_tt_plugin.worker import TTWorker


class _Runner:
    def __init__(self):
        self.seen = []

    def load_model(self):
        self.seen.append(get_current_vllm_config_or_none())


def test_the_model_loads_under_the_workers_config(monkeypatch):
    sentinel_config = SimpleNamespace(name="worker config")
    entered = []

    class _SetCurrent:
        def __init__(self, config):
            self.config = config

        def __enter__(self):
            entered.append(self.config)

        def __exit__(self, *exc):
            entered.append(None)
            return False

    monkeypatch.setattr("vllm_tt_plugin.worker.set_current_vllm_config", _SetCurrent)
    worker_instance = object.__new__(TTWorker)
    worker_instance.vllm_config = sentinel_config
    worker_instance.model_runner = _Runner()

    worker_instance.load_model()

    assert entered == [sentinel_config, None]
    assert len(worker_instance.model_runner.seen) == 1


def test_no_config_is_current_after_the_load(monkeypatch):
    # The real context manager restores the previous (absent) config.
    from vllm.config import VllmConfig

    worker_instance = object.__new__(TTWorker)
    worker_instance.vllm_config = VllmConfig()
    worker_instance.model_runner = _Runner()

    worker_instance.load_model()

    assert worker_instance.model_runner.seen == [worker_instance.vllm_config]
    assert get_current_vllm_config_or_none() is None
