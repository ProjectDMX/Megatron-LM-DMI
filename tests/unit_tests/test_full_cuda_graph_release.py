# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch

import megatron.core.full_cuda_graph as full_cuda_graph
from megatron.core.full_cuda_graph import FullCudaGraphWrapper

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture
def wrapper_state():
    saved = {
        name: dict(getattr(FullCudaGraphWrapper, name))
        for name in ('curr_iteration', 'cuda_graph', 'result', 'dmi_plans')
    }
    yield
    for name, value in saved.items():
        setattr(FullCudaGraphWrapper, name, value)


def _captured_graph():
    x = torch.ones(4, device='cuda')
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = x * 2
    return graph, y


def test_reset_cuda_graph_releases_captured_graphs(wrapper_state):
    graph, out = _captured_graph()
    FullCudaGraphWrapper.cuda_graph['training'] = graph
    FullCudaGraphWrapper.result['training'] = out
    FullCudaGraphWrapper.curr_iteration['training'] = 3
    FullCudaGraphWrapper.dmi_plans['training'] = object()

    FullCudaGraphWrapper.reset_cuda_graph()

    assert FullCudaGraphWrapper.cuda_graph['training'] is None
    assert FullCudaGraphWrapper.result['training'] is None
    assert FullCudaGraphWrapper.curr_iteration['training'] == 0
    assert FullCudaGraphWrapper.dmi_plans['training'] is None


def test_reset_cuda_graph_can_release_one_stage(wrapper_state):
    training_graph, _ = _captured_graph()
    validation_graph, _ = _captured_graph()
    FullCudaGraphWrapper.cuda_graph['training'] = training_graph
    FullCudaGraphWrapper.cuda_graph['validation'] = validation_graph

    FullCudaGraphWrapper.reset_cuda_graph('training')

    assert FullCudaGraphWrapper.cuda_graph['training'] is None
    assert FullCudaGraphWrapper.cuda_graph['validation'] is validation_graph


def test_graph_release_is_registered_at_exit_once(monkeypatch):
    registered = []
    monkeypatch.setattr(full_cuda_graph.atexit, 'register', registered.append)
    monkeypatch.setattr(FullCudaGraphWrapper, '_release_at_exit_registered', False)

    full_cuda_graph._register_graph_release_at_exit()
    full_cuda_graph._register_graph_release_at_exit()

    assert registered == [FullCudaGraphWrapper.reset_cuda_graph]
