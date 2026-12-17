# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import sys
import types
from types import SimpleNamespace

import pytest

from megatron.training.global_vars import destroy_global_vars, set_args
from megatron.training.training import build_train_valid_test_data_loaders
from tests.unit_tests.test_utilities import Utils


def _args(map_dir):
    return SimpleNamespace(
        iteration=0,
        train_samples=1,
        train_iters=1,
        eval_interval=1,
        eval_iters=1,
        global_batch_size=1,
        consumed_train_samples=0,
        consumed_valid_samples=0,
        dataloader_type="external",
        skip_train=False,
        full_validation=True,
        multiple_validation_sets=True,
        perform_rl_step=False,
        phase_transition_iterations=None,
        dmi_enable=True,
        dmi_validation_dataset_map_dir=str(map_dir),
    )


@pytest.fixture
def written(monkeypatch):
    """Stand-in integration modules that record map writes."""
    calls = []
    package = types.ModuleType("dmi_megatron_integration")
    runtime_module = types.ModuleType("dmi_megatron_integration.schedule_runtime")
    runtime_module.get_active_megatron_schedule_runtime = lambda: SimpleNamespace(
        adaptor=SimpleNamespace(model_id="run")
    )
    map_module = types.ModuleType("dmi_megatron_integration.validation_dataset_map")
    map_module.write_validation_dataset_id_map = lambda output_dir, **kwargs: calls.append(
        (output_dir, kwargs)
    )
    monkeypatch.setitem(sys.modules, "dmi_megatron_integration", package)
    monkeypatch.setitem(sys.modules, runtime_module.__name__, runtime_module)
    monkeypatch.setitem(sys.modules, map_module.__name__, map_module)
    return calls


class TestValidationDatasetMapWrite:
    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)

    def teardown_method(self, method):
        destroy_global_vars()
        Utils.destroy_model_parallel()

    def test_skipped_when_validation_datasets_are_not_built_on_this_stage(
        self, tmp_path, written
    ):
        set_args(_args(tmp_path))

        build_train_valid_test_data_loaders(lambda num_samples: (None, None, None))

        assert written == []

    def test_written_when_validation_datasets_are_built(self, tmp_path, written):
        set_args(_args(tmp_path))
        valid = [iter([1]), iter([2])]

        build_train_valid_test_data_loaders(lambda num_samples: (iter([0]), valid, iter([3])))

        assert len(written) == 1
        output_dir, kwargs = written[0]
        assert output_dir == str(tmp_path)
        assert kwargs["validation_datasets"] == valid
        assert kwargs["run_id"] == "run"
