"""Tests of the WebGPU backend.

The device tests use fake adapters and the batch helpers are plain functions, so they need no
GPU and no ``wgpu``. The model tests use the ``device`` fixture of ``conftest.py``: they are
skipped without ``wgpu`` or without any WebGPU adapter, and run on a software one (llvmpipe) when
there is no GPU.
"""

import importlib.util
import itertools

import numpy as np
import pytest

from eclipse.backend._common import WORKGROUP_SIZE, get_model_config
from eclipse.backend.cpu import ECLIPSE
from eclipse.backend.tests.conftest import build_state_dict
from eclipse.backend.wgpu import (
    _U32_LIMIT,
    MAX_GROUPS,
    ECLIPSEWgpu,
    _batches,
    _node_limits,
    _rank_adapters,
    _select_adapter,
    _workgroups,
    list_webgpu_adapters,
    webgpu_device,
)

HAVE_WGPU = importlib.util.find_spec("wgpu") is not None


class FakeAdapter:
    def __init__(self, device, adapter_type="DiscreteGPU", backend_type="Vulkan"):
        self.info = {"device": device, "adapter_type": adapter_type,
                     "backend_type": backend_type}


def names(adapters):
    return [a.info["device"] for a in adapters]


# --------------------------------------------------------------------------- _rank_adapters

def test_rank_discrete_first_then_integrated_then_others():
    adapters = [FakeAdapter("other", "Unknown"), FakeAdapter("igpu", "IntegratedGPU"),
                FakeAdapter("dgpu", "DiscreteGPU")]
    assert names(_rank_adapters(adapters)) == ["dgpu", "igpu", "other"]


def test_rank_is_stable_among_equals():
    adapters = [FakeAdapter("b"), FakeAdapter("a"), FakeAdapter("c")]
    assert names(_rank_adapters(adapters)) == ["b", "a", "c"]


def test_rank_skips_cpu_adapters():
    adapters = [FakeAdapter("llvmpipe", "CPU"), FakeAdapter("gpu")]
    assert names(_rank_adapters(adapters)) == ["gpu"]


def test_rank_only_cpu_adapters_gives_nothing():
    assert _rank_adapters([FakeAdapter("llvmpipe", "CPU")]) == []


def test_rank_drops_opengl_duplicates():
    adapters = [FakeAdapter("gpu (gl)", backend_type="OpenGL"), FakeAdapter("gpu (vk)")]
    assert names(_rank_adapters(adapters)) == ["gpu (vk)"]


def test_rank_keeps_opengl_when_it_is_the_only_backend():
    adapters = [FakeAdapter("igpu", "IntegratedGPU", "OpenGL"), FakeAdapter("dgpu", "DiscreteGPU", "OpenGL")]
    assert names(_rank_adapters(adapters)) == ["dgpu", "igpu"]


def test_rank_missing_info_keys():
    adapter = FakeAdapter("gpu")
    adapter.info = {"device": "gpu"}
    assert _rank_adapters([adapter]) == [adapter]


def test_rank_empty_and_iterator():
    assert _rank_adapters([]) == []
    assert names(_rank_adapters(iter([FakeAdapter("gpu")]))) == ["gpu"]


# --------------------------------------------------------------------------- _select_adapter

def test_select_returns_the_adapter_at_index():
    adapters = [FakeAdapter("a"), FakeAdapter("b")]
    assert _select_adapter(adapters, 0) is adapters[0]
    assert _select_adapter(adapters, 1) is adapters[1]


@pytest.mark.parametrize("index", [2, -1, 10])
def test_select_invalid_index_lists_the_gpus(index):
    with pytest.raises(ValueError, match=rf"GPU {index} not found\. Available GPUs are 0: a, 1: b"):
        _select_adapter([FakeAdapter("a"), FakeAdapter("b")], index)


def test_select_without_gpus():
    with pytest.raises(ValueError, match="Available GPUs are none"):
        _select_adapter([], 0)


# --------------------------------------------------------------------------- missing wgpu

@pytest.mark.skipif(HAVE_WGPU, reason="wgpu is installed")
def test_list_adapters_without_wgpu_raises():
    with pytest.raises(ImportError, match=r"eclipse-py\[wgpu\]"):
        list_webgpu_adapters()


@pytest.mark.skipif(HAVE_WGPU, reason="wgpu is installed")
def test_device_without_wgpu_raises():
    with pytest.raises(ImportError, match=r"eclipse-py\[wgpu\]"):
        webgpu_device()


# --------------------------------------------------------------------------- _workgroups

@pytest.mark.parametrize(("threads", "expected"), [
    (0, (1, 1)),
    (1, (1, 1)),
    (WORKGROUP_SIZE, (1, 1)),
    (WORKGROUP_SIZE + 1, (2, 1)),
    (WORKGROUP_SIZE * MAX_GROUPS, (MAX_GROUPS, 1)),
    (WORKGROUP_SIZE * MAX_GROUPS + 1, (MAX_GROUPS, 2)),
    (WORKGROUP_SIZE * MAX_GROUPS * 3, (MAX_GROUPS, 3)),
])
def test_workgroups(threads, expected):
    assert _workgroups(threads) == expected


@pytest.mark.parametrize("threads", [1, 1000, 10**6, 10**8, 3 * 10**9])
def test_workgroups_cover_the_threads_within_the_limits(threads):
    x, y = _workgroups(threads)
    assert 1 <= x <= MAX_GROUPS and 1 <= y <= MAX_GROUPS
    assert x * y * WORKGROUP_SIZE >= threads
    # no row of workgroups is entirely past the end
    assert (y - 1) * x * WORKGROUP_SIZE < threads


# --------------------------------------------------------------------------- _batches

def test_batches_without_streamlines():
    assert list(_batches([], 10)) == [(0, 0)]


def test_batches_split_on_whole_streamlines():
    assert list(_batches([3, 4, 2, 5, 1], 7)) == [(0, 2), (2, 4), (4, 5)]


def test_batches_fill_up_to_the_limit():
    assert list(_batches([5, 5], 10)) == [(0, 2)]
    assert list(_batches([5, 6], 10)) == [(0, 1), (1, 2)]


def test_batches_streamline_longer_than_the_limit_alone():
    assert list(_batches([2, 50, 3], 10)) == [(0, 1), (1, 2), (2, 3)]
    assert list(_batches([50], 10)) == [(0, 1)]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("limit", [1, 5, 40])
def test_batches_are_full(seed, limit):
    """Each batch fits the limit or is one long streamline, and the next one would not fit."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(0, 12, 200) * (rng.random(200) > 0.2)  # with empty streamlines
    batches = list(_batches(lengths, limit))
    assert batches == list(_batches(list(lengths), limit))
    assert [start for start, _ in batches[1:]] == [end for _, end in batches[:-1]]
    assert batches[0][0] == 0 and batches[-1][1] == len(lengths)
    for start, end in batches:
        nodes = lengths[start:end].sum()
        assert end > start
        assert nodes <= limit or np.count_nonzero(lengths[start:end]) == 1
        if end < len(lengths):
            assert nodes + lengths[end] > limit


def test_batches_empty_streamlines_are_kept():
    assert list(_batches([0, 0, 0], 10)) == [(0, 3)]
    assert list(_batches([10, 0, 0, 1], 10)) == [(0, 3), (3, 4)]


@pytest.mark.parametrize("limit", [1, 7, 30, 1000])
def test_batches_lose_nothing_and_respect_the_limit(limit):
    lengths = list(np.random.default_rng(0).integers(0, 20, 200))
    batches = list(_batches(lengths, limit))
    assert batches[0][0] == 0 and batches[-1][1] == len(lengths)
    for (_, end), (start, _) in itertools.pairwise(batches):
        assert end == start
    for start, end in batches:
        assert end > start
        # over the limit only for one long streamline, with empty ones that add no point
        assert sum(lengths[start:end]) <= limit or np.count_nonzero(lengths[start:end]) == 1


# --------------------------------------------------------------------------- _node_limits

def test_node_limits_keep_max_nodes_on_a_large_device():
    assert _node_limits(1000, 2**30, 10) == (1000, 2**30 // 40)


def test_node_limits_lowered_by_the_device():
    assert _node_limits(1000, 4 * 10 * 100, 10) == (100, 100)


def test_node_limits_stay_within_u32_indices():
    node_limit, hard_limit = _node_limits(2**40, 2**50, 128)
    assert hard_limit == _U32_LIMIT // 128
    assert node_limit == hard_limit
    assert hard_limit * 128 <= _U32_LIMIT


def test_node_limits_at_least_one():
    assert _node_limits(1000, 4, 1000) == (1, 1)
    assert _node_limits(1000, 100, 0) == (25, 25)


# --------------------------------------------------------------------------- model

def test_max_nodes_below_one_raises():
    # checked before wgpu is imported, so no GPU is needed
    with pytest.raises(ValueError, match="max_nodes"):
        ECLIPSEWgpu(build_state_dict(), max_nodes=0)


def random_streamlines(lengths, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, 1, (n, 3)).astype(np.float32) for n in lengths]


LENGTHS = [20, 1, 0, 57, 2, 33, 0, 100]


def assert_close(out, ref, rtol=1e-5):
    """Differences relative to the largest output: forward reaches 3e4 without activation."""
    assert out.shape == ref.shape and out.dtype == np.float32
    assert np.abs(out - ref).max(initial=0) <= rtol * max(np.abs(ref).max(initial=0), 1)


@pytest.mark.wgpu
@pytest.mark.parametrize("activation", ["relu", "leakyrelu", "gelu", None])
@pytest.mark.parametrize("aggr", ["max", "mean", "add", "sum"])
def test_matches_the_cpu_model(device, activation, aggr):
    config = dict(get_model_config("latest"), activation=activation, aggr=aggr)
    state_dict = build_state_dict("custom", config)
    cpu = ECLIPSE(state_dict, "custom", config)
    gpu = ECLIPSEWgpu(state_dict, "custom", config, device=device)
    streamlines = random_streamlines(LENGTHS)
    assert_close(gpu.embed(streamlines), cpu.embed(streamlines))
    assert_close(gpu.embed(streamlines, per_point=True), cpu.embed(streamlines, per_point=True))
    assert_close(gpu.forward(streamlines), cpu.forward(streamlines))


@pytest.mark.wgpu
@pytest.mark.parametrize(("hidden_dims_ec", "hidden_dims_dec"), [
    ([64], [128]),  # one layer per EdgeConv: _pair_source
    ([20, 37], [24, 40]),  # widths that are not multiples of BLOCK: bounds checks
    ([16, 16, 16, 16], [32]),  # more layers: edges0 and edges1 alternate
])
def test_matches_the_cpu_model_for_other_sizes(device, hidden_dims_ec, hidden_dims_dec):
    config = dict(get_model_config("latest"), hidden_dims_ec=hidden_dims_ec,
                  hidden_dims_dec=hidden_dims_dec)
    state_dict = build_state_dict("custom", config)
    cpu = ECLIPSE(state_dict, "custom", config)
    gpu = ECLIPSEWgpu(state_dict, "custom", config, device=device)
    streamlines = random_streamlines(LENGTHS)
    assert_close(gpu.embed(streamlines), cpu.embed(streamlines))
    assert_close(gpu.embed(streamlines, per_point=True), cpu.embed(streamlines, per_point=True))
    assert_close(gpu.forward(streamlines), cpu.forward(streamlines))


@pytest.fixture(scope="module")
def state_dict():
    return build_state_dict()


@pytest.fixture(scope="module")
def model(device, state_dict):
    return ECLIPSEWgpu(state_dict, device=device)


@pytest.mark.wgpu
def test_on_gpu_and_call(model):
    streamlines = random_streamlines([5, 9])
    assert model.on_gpu
    np.testing.assert_array_equal(model(streamlines), model.forward(streamlines))


@pytest.mark.wgpu
@pytest.mark.parametrize("max_nodes", [1, 30, 99])
def test_small_batches_give_the_same_result(device, state_dict, model, max_nodes):
    small = ECLIPSEWgpu(state_dict, device=device, max_nodes=max_nodes)
    streamlines = random_streamlines(LENGTHS)  # 100 points: longer than every max_nodes
    np.testing.assert_array_equal(small.embed(streamlines), model.embed(streamlines))
    np.testing.assert_array_equal(small.embed(streamlines, per_point=True),
                                  model.embed(streamlines, per_point=True))
    np.testing.assert_array_equal(small.forward(streamlines), model.forward(streamlines))


@pytest.mark.wgpu
def test_buffers_grow_for_a_larger_call(device, state_dict):
    cpu = ECLIPSE(state_dict)
    gpu = ECLIPSEWgpu(state_dict, device=device)
    small, large = random_streamlines([4, 6]), random_streamlines(LENGTHS * 20, seed=1)
    assert_close(gpu.embed(small), cpu.embed(small))
    capacity = gpu._capacity
    assert_close(gpu.embed(large), cpu.embed(large))
    assert gpu._capacity[0] > capacity[0] and gpu._capacity[1] > capacity[1]
    assert_close(gpu.forward(small), cpu.forward(small))  # the larger buffers still work


@pytest.mark.wgpu
def test_zero_point_streamlines(model):
    empty = [np.zeros((0, 3), np.float32)] * 3
    np.testing.assert_array_equal(model.embed(empty), np.zeros((3, model.embedding_size)))
    assert model.forward(empty).shape == (0, 3)
    assert model.embed(empty, per_point=True).shape == (0, model.embedding_size)
    embeddings = model.embed(random_streamlines([0, 5, 0]))
    assert embeddings[1].any()
    assert not embeddings[0].any() and not embeddings[2].any()


@pytest.mark.wgpu
def test_no_streamlines(model):
    assert model.embed([]).shape == (0, model.embedding_size)
    assert model.embed([], per_point=True).shape == (0, model.embedding_size)
    assert model.forward([]).shape == (0, 3)


@pytest.mark.wgpu
def test_release_then_call_raises(device, state_dict):
    gpu = ECLIPSEWgpu(state_dict, device=device)
    streamlines = random_streamlines([5])
    gpu.embed(streamlines)
    gpu.release()
    with pytest.raises(RuntimeError, match="release"):
        gpu.embed(streamlines)
    with pytest.raises(RuntimeError, match="release"):
        gpu.forward(streamlines)
