"""Tests of the PyTorch backend.

They are marked ``torch``, which plain ``pytest`` excludes: run them with ``pytest -m torch``.
They are skipped without ``torch`` or ``torch_geometric``, and the CUDA tests without a CUDA GPU.
"""

import itertools

import numpy as np
import pytest

pytestmark = pytest.mark.torch

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from eclipse.backend._common import LEAKY_SLOPE, _graph, get_model_config
from eclipse.backend.cpu import ECLIPSE
from eclipse.backend.tests.conftest import build_state_dict
from eclipse.backend.torch import (
    ECLIPSETorch,
    _activation,
    _edge_index,
    _Network,
    torch_device,
)

HAVE_CUDA = torch.cuda.is_available()
AGGREGATIONS = ("max", "mean", "add", "sum")
ACTIVATIONS = ("relu", "leakyrelu", "gelu", None)
LENGTHS = [20, 1, 0, 57, 2, 33, 0, 100]


def random_streamlines(lengths, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, 1, (n, 3)).astype(np.float32) for n in lengths]


def custom_config(**changes):
    config = get_model_config()
    config.update(changes)
    return config


def assert_close(out, ref, rtol=1e-5):
    """Close within ``rtol`` of the largest output: the error grows with the outputs."""
    assert out.shape == ref.shape
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, ref, rtol=0, atol=rtol * max(np.abs(ref).max(), 1))


def edges(lengths):
    """The edges of ``_edge_index`` as a set of (source, target)."""
    _, flags, _ = _graph(random_streamlines(lengths))
    index = _edge_index(flags)
    assert index.shape[0] == 2 and index.dtype == np.int64
    return set(zip(*index.tolist()))


# --------------------------------------------------------------------------- _edge_index

def test_edge_index_of_one_streamline():
    assert edges([4]) == {(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)}


@pytest.mark.parametrize("lengths", [[1], [0], [0, 1, 0]])
def test_edge_index_without_edges(lengths):
    assert edges(lengths) == set()


def test_edge_index_does_not_link_streamlines():
    assert edges([2, 0, 3, 1, 2]) == {(0, 1), (1, 0), (2, 3), (3, 2), (3, 4), (4, 3), (6, 7), (7, 6)}


# --------------------------------------------------------------------------- _activation

def test_activations():
    assert isinstance(_activation("relu"), torch.nn.ReLU)
    assert isinstance(_activation("GELU"), torch.nn.GELU)
    leaky = _activation("LeakyReLU")
    assert isinstance(leaky, torch.nn.LeakyReLU)
    assert leaky.negative_slope == LEAKY_SLOPE
    assert _activation(None) is None


def test_activations_are_new_modules():
    assert _activation("relu") is not _activation("relu")


def test_unknown_activation_raises():
    with pytest.raises(ValueError, match="'tanh'"):
        _activation("tanh")


# --------------------------------------------------------------------------- network

def test_network_has_the_names_and_shapes_of_the_checkpoint():
    state_dict = build_state_dict()
    params = _Network(get_model_config()).state_dict()
    assert set(params) == set(state_dict)
    for name, value in state_dict.items():
        assert tuple(params[name].shape) == np.shape(value), name


@pytest.mark.parametrize("changes", [
    {"activation": None},
    {"batch_norm": False},
    {"hidden_dims_ec": [20, 37], "hidden_dims_dec": [24, 40]},
])
def test_network_of_custom_configs(changes):
    config = custom_config(**changes)
    state_dict = build_state_dict("custom", config)
    params = _Network(config).state_dict()
    assert set(params) == set(state_dict)
    for name, value in state_dict.items():
        assert tuple(params[name].shape) == np.shape(value), name


def test_network_sizes_of_the_original():
    # the input and output sizes of each Linear of the original ECLIPSE_torch, for ICPR 2026
    expected = {
        "conv1": [(6, 64), (64, 64), (64, 64)],
        "conv2": [(128, 128)],
        "lin1": [(192, 32)],
        "lin2": [(32, 192)],
        "conv3": [(384, 128), (128, 64)],
        "conv4": [(128, 3)],
    }
    network = _Network(get_model_config())
    for name, sizes in expected.items():
        linears = [m for m in getattr(network, name).modules() if isinstance(m, torch.nn.Linear)]
        assert [(m.in_features, m.out_features) for m in linears] == sizes, name


# --------------------------------------------------------------------------- model

@pytest.fixture(scope="module")
def state_dict():
    return build_state_dict()


@pytest.fixture(scope="module")
def model(state_dict):
    return ECLIPSETorch(state_dict)


@pytest.mark.parametrize("activation, aggr", list(itertools.product(ACTIVATIONS, AGGREGATIONS)))
def test_matches_the_cpu_model(activation, aggr):
    config = custom_config(activation=activation, aggr=aggr)
    state_dict = build_state_dict("custom", config)
    streamlines = random_streamlines(LENGTHS)
    model = ECLIPSETorch(state_dict, "custom", config)
    reference = ECLIPSE(state_dict, "custom", config)
    assert_close(model.embed(streamlines), reference.embed(streamlines))
    assert_close(model.embed(streamlines, per_point=True),
                 reference.embed(streamlines, per_point=True))
    assert_close(model.forward(streamlines), reference.forward(streamlines))


@pytest.mark.parametrize("changes", [
    {"batch_norm": False},
    {"hidden_dims_ec": [64], "hidden_dims_dec": [128]},
    {"hidden_dims_ec": [20, 37], "hidden_dims_dec": [24, 40]},
    {"hidden_dims_ec": [16, 16, 16, 16], "hidden_dims_dec": [32], "embedding_size": 8},
])
def test_matches_the_cpu_model_for_other_sizes(changes):
    config = custom_config(**changes)
    state_dict = build_state_dict("custom", config)
    streamlines = random_streamlines(LENGTHS)
    model = ECLIPSETorch(state_dict, "custom", config)
    reference = ECLIPSE(state_dict, "custom", config)
    assert_close(model.embed(streamlines), reference.embed(streamlines))
    assert_close(model.embed(streamlines, per_point=True),
                 reference.embed(streamlines, per_point=True))
    assert_close(model.forward(streamlines), reference.forward(streamlines))


def test_on_the_cpu_and_call(model):
    streamlines = random_streamlines([5, 3])
    assert not model.on_gpu
    assert model.device == torch.device("cpu")
    assert not model.network.training
    np.testing.assert_array_equal(model(streamlines), model.forward(streamlines))


def test_zero_point_streamlines(model):
    embeddings = model.embed(random_streamlines([0, 4, 0]))
    assert embeddings.shape == (3, 32)
    assert not embeddings[0].any() and not embeddings[2].any()
    assert embeddings[1].any()


def test_read_only_array_sequence(model, recwarn):
    from dipy.tracking.streamline import Streamlines

    lines = Streamlines(random_streamlines([5, 3]))
    lines._data.flags.writeable = False  # as a memory-mapped file opened read-only
    np.testing.assert_array_equal(model.embed(lines), model.embed(list(lines)))
    assert not [w for w in recwarn if "not writable" in str(w.message)]


def test_no_streamlines(model):
    assert model.embed([]).shape == (0, 32)
    assert model.embed([], per_point=True).shape == (0, 32)
    assert model.forward([]).shape == (0, 3)


def test_the_state_dict_is_not_changed(state_dict):
    copy = {k: np.array(v, copy=True) for k, v in state_dict.items()}
    model = ECLIPSETorch(state_dict)
    with torch.no_grad():
        for param in model.network.parameters():
            param.add_(1)  # the parameters do not share memory with the arrays
    assert set(state_dict) == set(copy)
    for name, value in copy.items():
        np.testing.assert_array_equal(state_dict[name], value)


def test_missing_key_raises(state_dict):
    broken = dict(state_dict)
    del broken["lin1.0.0.bias"]
    with pytest.raises(KeyError, match="lin1.0.0.bias"):
        ECLIPSETorch(broken)


def test_unexpected_key_raises(state_dict):
    with pytest.raises(KeyError, match="extra"):
        ECLIPSETorch({**state_dict, "extra": np.zeros(1)})


def test_wrong_shape_raises(state_dict):
    broken = {**state_dict, "lin1.0.0.weight": np.zeros((32, 191), np.float32)}
    with pytest.raises(ValueError, match="lin1.0.0.weight"):
        ECLIPSETorch(broken)


# --------------------------------------------------------------------------- devices

def test_torch_device_cpu():
    assert torch_device() == torch.device("cpu")


@pytest.mark.skipif(HAVE_CUDA, reason="CUDA is available")
def test_torch_device_without_cuda_raises():
    with pytest.raises(RuntimeError, match="CUDA"):
        torch_device(0)


@pytest.mark.skipif(not HAVE_CUDA, reason="needs a CUDA GPU")
@pytest.mark.parametrize("index", [-1, 1000, 0.0, True])
def test_torch_device_bad_index_raises(index):
    with pytest.raises(ValueError, match="not found"):
        torch_device(index)


@pytest.mark.skipif(not HAVE_CUDA, reason="needs a CUDA GPU")
def test_matches_the_cpu_model_on_cuda(state_dict):
    streamlines = random_streamlines(LENGTHS)
    model = ECLIPSETorch(state_dict, device=torch_device(0))
    reference = ECLIPSE(state_dict)
    assert model.on_gpu
    assert_close(model.embed(streamlines), reference.embed(streamlines))
    assert_close(model.embed(streamlines, per_point=True),
                 reference.embed(streamlines, per_point=True))
    assert_close(model.forward(streamlines), reference.forward(streamlines))
