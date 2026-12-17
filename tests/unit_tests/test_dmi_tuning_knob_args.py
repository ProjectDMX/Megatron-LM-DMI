# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import argparse

import pytest

from megatron.training.arguments import _add_dmi_args

KNOBS = {
    "--dmi-producer-large-blocks": "dmi_producer_large_blocks",
    "--dmi-p2p-copy-threads": "dmi_p2p_copy_threads",
    "--dmi-p2p-copy-parallel-min-bytes": "dmi_p2p_copy_parallel_min_bytes",
}


@pytest.mark.parametrize("flag,dest", sorted(KNOBS.items()))
def test_tuning_knob_unset_by_default(flag, dest):
    # None means "not given", so the integration leaves the RingConfig field
    # unset and the environment variable still applies.
    parser = _add_dmi_args(argparse.ArgumentParser())
    assert getattr(parser.parse_args([]), dest) is None


@pytest.mark.parametrize("flag,dest", sorted(KNOBS.items()))
def test_tuning_knob_parses_an_int(flag, dest):
    parser = _add_dmi_args(argparse.ArgumentParser())
    assert getattr(parser.parse_args([flag, "4"]), dest) == 4


@pytest.mark.parametrize("flag", sorted(KNOBS))
def test_tuning_knob_rejects_a_non_int(flag):
    parser = _add_dmi_args(argparse.ArgumentParser())
    with pytest.raises(SystemExit):
        parser.parse_args([flag, "many"])
