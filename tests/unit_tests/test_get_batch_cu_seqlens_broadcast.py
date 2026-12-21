# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

import megatron.training.utils as training_utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

MBS, SEQ = 2, 8


def _args(**overrides):
    values = dict(
        dmi_enable=None,
        sft=False,
        hybrid_context_parallel=False,
        pipeline_model_parallel_size=1,
        micro_batch_size=MBS,
        seq_length=SEQ,
        create_attention_mask_in_dataloader=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture
def tp2(monkeypatch):
    """Two tensor-parallel ranks in one process; broadcasts are recorded, not sent.

    A receiving rank gets zeros, as from a source rank whose batch has no cu_seqlens.
    """
    sent = []
    state = SimpleNamespace(rank=0, sent=sent)

    def broadcast(tensor, src, group=None):
        sent.append(tensor)
        if state.rank != src:
            tensor.zero_()

    monkeypatch.delenv("DMI_ENABLE", raising=False)
    monkeypatch.setattr(training_utils.mpu, "get_tensor_model_parallel_rank", lambda: state.rank)
    monkeypatch.setattr(training_utils.mpu, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(training_utils.mpu, "get_tensor_model_parallel_src_rank", lambda: 0)
    monkeypatch.setattr(training_utils.mpu, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    return state


def _data(**extra):
    tokens = torch.arange(MBS * SEQ, device="cuda").view(MBS, SEQ)
    return dict(
        tokens=tokens,
        labels=tokens + 1,
        loss_mask=torch.ones(MBS, SEQ, device="cuda"),
        position_ids=torch.arange(SEQ, device="cuda").repeat(MBS, 1),
        **extra,
    )


def _get_batch(monkeypatch, args, data=None):
    monkeypatch.setattr(training_utils, "get_args", lambda: args)
    return training_utils.get_batch_on_this_tp_rank(None if data is None else iter([data]))


@pytest.mark.parametrize("rank", [0, 1])
def test_unpacked_batch_broadcasts_no_cu_seqlens(monkeypatch, tp2, rank):
    """Without packing neither side exchanges a cu_seqlens length or buffer."""
    tp2.rank = rank
    batch = _get_batch(monkeypatch, _args(), _data() if rank == 0 else None)

    assert batch["cu_seqlens"] is None
    assert [tuple(t.shape) for t in tp2.sent] == [(MBS, SEQ)] * 4


@pytest.mark.parametrize("rank", [0, 1])
def test_unpacked_batch_is_capturable_in_a_cuda_graph(monkeypatch, tp2, rank):
    """A full-iteration CUDA graph captures get_batch, so it must not copy host values."""
    tp2.rank = rank
    args = _args()
    data = _data() if rank == 0 else None
    _get_batch(monkeypatch, args, data)  # warm up outside capture
    tp2.sent.clear()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        batch = _get_batch(monkeypatch, args, data)
    assert batch["cu_seqlens"] is None


def test_sft_batch_still_broadcasts_cu_seqlens(monkeypatch, tp2):
    """Packed SFT batches keep sending the cu_seqlens length and buffer."""
    cu_seqlens = torch.tensor([[0, 3, SEQ]], dtype=torch.int32, device="cuda")
    batch = _get_batch(
        monkeypatch,
        _args(sft=True, micro_batch_size=1),
        _data(cu_seqlens=cu_seqlens, max_seqlen=torch.tensor([5], device="cuda")),
    )

    assert torch.equal(batch["cu_seqlens"], cu_seqlens)
    lengths = [t for t in tp2.sent if t.dim() == 0 and t.dtype == torch.int64]
    assert [int(t) for t in lengths] == [cu_seqlens.numel()]
    assert any(t.dtype == torch.int32 and t.numel() == cu_seqlens.numel() for t in tp2.sent)
