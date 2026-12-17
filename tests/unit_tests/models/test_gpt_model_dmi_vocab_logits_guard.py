# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.models.gpt.gpt_model import GPTModel


def _model(captured):
    """Only the attributes GPTModel._postprocess reads on this path."""
    return SimpleNamespace(
        training=False,
        share_embeddings_and_output_weights=False,
        post_process=True,
        config=SimpleNamespace(mtp_num_layers=None, config_logger_dir=""),
        dmi_vocab_logits=captured.append,
        dmi_vocab_logits_topk=None,
        output_layer=lambda hidden, weight=None, runtime_gather_output=None: (hidden, None),
        _scale_logits=lambda logits: logits,
    )


def _postprocess(model, labels, runtime_gather_output):
    return GPTModel._postprocess(
        model,
        hidden_states=torch.zeros(3, 2, 4),
        input_ids=None,
        position_ids=None,
        labels=labels,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        runtime_gather_output=runtime_gather_output,
    )


def test_gathered_logits_without_labels_do_not_trip_the_capture_guard():
    captured = []

    logits = _postprocess(_model(captured), labels=None, runtime_gather_output=True)

    assert logits.shape == (2, 3, 4)
    assert captured == []


def test_gathered_logits_with_labels_still_trip_the_capture_guard():
    with pytest.raises(AssertionError, match="vocab-logits capture"):
        _postprocess(_model([]), labels=torch.zeros(2, 3), runtime_gather_output=True)
