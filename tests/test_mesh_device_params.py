# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_tt_plugin import worker

ttnn = worker.ttnn


@pytest.fixture
def open_mesh(monkeypatch, tmp_path):
    """Run ``worker.open_mesh_device`` up to the ttnn call and record its kwargs."""
    monkeypatch.setattr(worker, "get_mesh_grid", lambda: (1, 2))
    monkeypatch.setattr(worker, "get_dispatch_core_config", lambda _cfg: None)
    monkeypatch.setattr(worker, "set_fabric", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        worker, "_device_open_lock_path", lambda: str(tmp_path / "open.lock")
    )
    mesh = SimpleNamespace(get_num_devices=lambda: 2)
    ttnn_open = Mock(return_value=mesh)
    monkeypatch.setattr(ttnn, "open_mesh_device", ttnn_open)
    return ttnn_open


@pytest.mark.parametrize("tt_config", [None, {}, {"l1_small_size": 24576}])
def test_command_queue_count_is_left_to_ttnn_unless_configured(open_mesh, tt_config):
    worker.open_mesh_device(tt_config, "none")
    assert "num_command_queues" not in open_mesh.call_args.kwargs


@pytest.mark.parametrize("num_command_queues", [1, 2])
def test_configured_command_queue_count_reaches_mesh_open(
    open_mesh, num_command_queues
):
    tt_config = {
        "num_command_queues": num_command_queues,
        "l1_small_size": 24576,
        "trace_region_size": 0,
    }
    worker.open_mesh_device(tt_config, "all")
    kwargs = open_mesh.call_args.kwargs
    assert kwargs["num_command_queues"] == num_command_queues
    # The other mesh-open parameters keep flowing alongside it.
    assert kwargs["l1_small_size"] == 24576
    assert kwargs["trace_region_size"] == 0


@pytest.mark.parametrize("num_command_queues", [0, 3, True, "2", 2.0, None])
def test_unsupported_command_queue_count_fails_before_mesh_open(
    open_mesh, num_command_queues
):
    with pytest.raises(ValueError, match="num_command_queues"):
        worker.open_mesh_device({"num_command_queues": num_command_queues}, "none")
    open_mesh.assert_not_called()
