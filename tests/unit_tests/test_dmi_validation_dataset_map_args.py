# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import argparse
import sys

import pytest

from megatron.training.arguments import _add_dmi_args, parse_args, validate_args


def test_validation_dataset_map_dir_argument():
    parser = _add_dmi_args(argparse.ArgumentParser())

    assert parser.parse_args([]).dmi_validation_dataset_map_dir is None
    assert (
        parser.parse_args(
            ["--dmi-validation-dataset-map-dir", "/tmp/validation-maps"]
        ).dmi_validation_dataset_map_dir
        == "/tmp/validation-maps"
    )


_BASE_ARGV = [
    "test_dmi_validation_dataset_map_args.py",
    "--num-layers", "2", "--hidden-size", "64", "--num-attention-heads", "4",
    "--seq-length", "32", "--max-position-embeddings", "32", "--micro-batch-size", "1",
    "--mock-data", "--tokenizer-type", "NullTokenizer", "--vocab-size", "128",
    "--train-iters", "1",
]


def _validated_args(monkeypatch, extra):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(sys, "argv", _BASE_ARGV + extra)
    return validate_args(parse_args())


def test_validation_dataset_map_dir_requires_multiple_validation_sets(monkeypatch):
    with pytest.raises(AssertionError, match="requires --multiple-validation-sets"):
        _validated_args(monkeypatch, ["--dmi-validation-dataset-map-dir", "/tmp/maps"])


def test_validation_dataset_map_dir_with_multiple_validation_sets(monkeypatch):
    args = _validated_args(
        monkeypatch,
        [
            "--dmi-validation-dataset-map-dir", "/tmp/maps",
            "--multiple-validation-sets", "--full-validation",
        ],
    )
    assert args.dmi_validation_dataset_map_dir == "/tmp/maps"
