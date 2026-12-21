import math

import numpy as np
import pytest

from eclipse.backend._common import (
    _ACTIVATIONS,
    LEAKY_SLOPE,
    _architectures,
    _graph,
    get_blocks,
    get_model_config,
)
from eclipse.backend.cpu import ECLIPSE, _activate_np, _decoders, _encoders, _erf
from eclipse.backend.tests.conftest import build_state_dict

X = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)


def gelu_exact(x):
    return np.array([0.5 * v * (1 + math.erf(v / math.sqrt(2))) for v in x])


# ----------------------------------------------------------------------------- _erf


def test_erf_matches_math_erf():
    grid = np.linspace(-6, 6, 10001)
    expected = np.array([math.erf(v) for v in grid])
    np.testing.assert_allclose(_erf(grid), expected, rtol=0, atol=2e-7)


def test_erf_is_odd_and_saturates():
    grid = np.linspace(0, 6, 101)
    np.testing.assert_array_equal(_erf(-grid), -_erf(grid))
    assert _erf(np.float64(0)) == 0
    assert abs(_erf(np.float64(10)) - 1) < 1e-12


# ----------------------------------------------------------------------------- _activate_np


def test_relu():
    np.testing.assert_array_equal(_activate_np(X, "relu"), [0, 0, 0, 0, 0.5, 1, 2])


def test_leakyrelu():
    expected = np.where(X >= 0, X, LEAKY_SLOPE * X)
    np.testing.assert_array_equal(_activate_np(X, "leakyrelu"), expected)
    np.testing.assert_allclose(_activate_np(X, "leakyrelu"), [-0.4, -0.2, -0.1, 0, 0.5, 1.0, 2.0])


def test_cpu_uses_the_common_leaky_slope():
    assert LEAKY_SLOPE == 0.2
    x = np.array([-1.0], dtype=np.float32)
    np.testing.assert_allclose(_activate_np(x, "leakyrelu"), [-LEAKY_SLOPE])


def test_gelu():
    np.testing.assert_allclose(_activate_np(X, "gelu"), gelu_exact(X), rtol=0, atol=1e-6)
    np.testing.assert_allclose(_activate_np(X, "gelu")[[1, 3, 5]], [-0.158655, 0, 0.841345],
                               atol=1e-6)


def test_no_activation_returns_input():
    assert _activate_np(X, None) is X


@pytest.mark.parametrize("activation", _ACTIVATIONS)
def test_activations_keep_float32_and_shape(activation):
    x = np.random.default_rng(0).normal(size=(5, 4)).astype(np.float32)
    y = _activate_np(x, activation)
    assert y.dtype == np.float32
    assert y.shape == x.shape


@pytest.mark.parametrize("name", ["ReLU", "RELU", "LeakyReLU", "LEAKYRELU", "GELU", "Gelu"])
def test_activation_names_are_case_insensitive(name):
    np.testing.assert_array_equal(_activate_np(X, name), _activate_np(X, name.lower()))


def test_unknown_activation_raises():
    with pytest.raises(ValueError, match="'tanh' is not available"):
        _activate_np(X, "tanh")


def test_activations_cover_all_config_values():
    # Every activation a config may name has a branch here; None is the identity.
    for activation in _ACTIVATIONS:
        if activation is not None:
            assert not np.array_equal(_activate_np(X, activation), X)


# ----------------------------------------------------------------------------- registries


@pytest.mark.parametrize("registry", [_encoders, _decoders], ids=["encoders", "decoders"])
def test_registries_cover_all_architectures(registry):
    assert set(registry) == set(_architectures)


# ----------------------------------------------------------------------------- ECLIPSE


def custom_config(**changes):
    """The latest released config with some values changed."""
    return {**get_model_config("latest"), **changes}


def make_model(seed=0, **changes):
    """ECLIPSE on random weights, for the latest config with ``changes``."""
    if not changes:
        return ECLIPSE(build_state_dict(seed=seed))
    config = custom_config(**changes)
    return ECLIPSE(build_state_dict("custom", config, seed=seed), "custom", config)


def make_streamlines(lengths, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, 1, (n, 3)).astype(np.float32) for n in lengths]


def naive_edgeconv(model, streamlines, layers):
    """EdgeConv written point by point: MLP([x_i, x_j - x_i]) over the previous and next point."""
    out = []
    for line in streamlines:
        for i in range(len(line)):
            messages = []
            for j in (i - 1, i + 1):
                if 0 <= j < len(line):
                    h = np.concatenate([line[i], line[j] - line[i]])[None].astype(np.float64)
                    for layer in layers:
                        h = _activate_np(h @ layer.weight.T + layer.bias, model.activation)
                        h = h * layer.scale + layer.shift
                    messages.append(h[0])
            if not messages:
                out.append(np.zeros(layers[-1].weight.shape[0]))
            elif model.aggr == "max":
                out.append(np.max(messages, axis=0))
            elif model.aggr == "mean":
                out.append(np.mean(messages, axis=0))
            else:
                out.append(np.sum(messages, axis=0))
    return np.array(out)


def test_model_attributes():
    model = make_model()
    assert model.on_gpu is False
    assert model.config == get_model_config("latest")
    assert model.input_size == 3
    assert model.embedding_size == 32
    assert model.aggr == "max"
    assert set(model.layers) == {block.name for block in get_blocks("latest")}


def test_sum_is_add():
    assert make_model(aggr="sum").aggr == "add"


@pytest.mark.parametrize("aggr", ["max", "mean", "add", "sum"])
@pytest.mark.parametrize("activation", ["relu", "gelu", None])
def test_edgeconv_matches_naive_loop(aggr, activation):
    model = make_model(aggr=aggr, activation=activation)
    streamlines = make_streamlines([5, 1, 0, 3, 2])
    points, flags, _ = _graph(streamlines)
    layers = model.layers["conv1"]
    result = model._edgeconv(points, layers, flags)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, naive_edgeconv(model, streamlines, layers), rtol=1e-4, atol=1e-4)


def test_embed_shape_and_dtype():
    embeddings = make_model().embed(make_streamlines([5, 7, 2]))
    assert embeddings.shape == (3, 32)
    assert embeddings.dtype == np.float32


def test_embed_empty_input():
    embeddings = make_model().embed([])
    assert embeddings.shape == (0, 32)
    assert embeddings.dtype == np.float32


@pytest.mark.parametrize("aggr", ["max", "mean", "add"])
def test_embed_together_or_one_by_one(aggr):
    model = make_model(aggr=aggr)
    streamlines = make_streamlines([5, 1, 0, 8, 2])
    together = model.embed(streamlines)
    one_by_one = np.concatenate([model.embed([line]) for line in streamlines])
    np.testing.assert_allclose(together, one_by_one, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("aggr", ["max", "mean", "add"])
def test_embed_is_invariant_to_reversal(aggr):
    model = make_model(aggr=aggr)
    streamlines = make_streamlines([6, 2, 11])
    reversed_ = [line[::-1] for line in streamlines]
    np.testing.assert_allclose(model.embed(streamlines), model.embed(reversed_), atol=1e-4)


@pytest.mark.parametrize("lengths", [[1], [0], [4, 0], [0, 4], [4, 0, 1], [0, 0]])
def test_embed_short_streamlines(lengths):
    embeddings = make_model().embed(make_streamlines(lengths))
    assert embeddings.shape == (len(lengths), 32)
    assert np.all(np.isfinite(embeddings))
    for n, row in zip(lengths, embeddings):
        if n == 0:
            assert not row.any()
        else:
            assert row.any()


def test_embed_per_point_averages_to_the_default():
    model = make_model()
    lengths = [5, 1, 0, 8, 2]
    streamlines = make_streamlines(lengths)
    points = model.embed(streamlines, per_point=True)
    assert points.shape == (sum(lengths), 32)
    assert points.dtype == np.float32

    ends = np.cumsum(lengths)
    means = [points[end - n:end].mean(axis=0) if n else np.zeros(32)
             for n, end in zip(lengths, ends)]
    np.testing.assert_allclose(means, model.embed(streamlines), rtol=1e-5, atol=1e-6)


def test_embed_per_point_keeps_the_order_of_the_points():
    model = make_model()
    line = make_streamlines([9])[0]
    points = model.embed([line], per_point=True)
    np.testing.assert_allclose(model.embed([line[::-1]], per_point=True), points[::-1], atol=1e-4)
    assert not np.allclose(points, points[::-1], atol=1e-2)


@pytest.mark.parametrize("lengths", [[], [0], [0, 0]])
def test_embed_per_point_without_points(lengths):
    points = make_model().embed(make_streamlines(lengths), per_point=True)
    assert points.shape == (0, 32)
    assert points.dtype == np.float32


def test_embed_accepts_float64_lists():
    model = make_model()
    streamlines = make_streamlines([4, 3])
    as_lists = [line.astype(np.float64).tolist() for line in streamlines]
    np.testing.assert_allclose(model.embed(as_lists), model.embed(streamlines), rtol=1e-6)


def test_different_weights_give_different_embeddings():
    streamlines = make_streamlines([5])
    assert not np.allclose(make_model(seed=0).embed(streamlines), make_model(seed=1).embed(streamlines))


@pytest.mark.parametrize(
    ("changes", "message"),
    [({"activation": "tanh"}, "activation"), ({"aggr": "median"}, "aggr")],
)
def test_invalid_config_raises(changes, message):
    config = custom_config(**changes)
    with pytest.raises(ValueError, match=message):
        ECLIPSE(build_state_dict(), "custom", config)


def test_extra_state_dict_key_raises():
    state_dict = build_state_dict()
    state_dict["extra.weight"] = np.zeros(3, np.float32)
    with pytest.raises(KeyError):
        ECLIPSE(state_dict)


def test_missing_state_dict_key_raises():
    state_dict = build_state_dict()
    del state_dict["conv1.nn.0.0.weight"]
    with pytest.raises(KeyError):
        ECLIPSE(state_dict)


# ----------------------------------------------------------------------------- forward


def test_forward_shape_and_dtype():
    reconstruction = make_model().forward(make_streamlines([5, 1, 0, 3]))
    assert reconstruction.shape == (9, 3)
    assert reconstruction.dtype == np.float32


def test_forward_empty_input():
    reconstruction = make_model().forward([])
    assert reconstruction.shape == (0, 3)
    assert reconstruction.dtype == np.float32


def test_call_is_forward():
    model = make_model()
    streamlines = make_streamlines([5, 2])
    np.testing.assert_array_equal(model(streamlines), model.forward(streamlines))


@pytest.mark.parametrize("aggr", ["max", "mean", "add"])
def test_forward_streamlines_do_not_influence_each_other(aggr):
    model = make_model(aggr=aggr)
    streamlines = make_streamlines([5, 1, 0, 8, 2])
    together = model.forward(streamlines)
    one_by_one = np.concatenate([model.forward([line]) for line in streamlines])
    # float32: the batch size changes the order of the sums in the matrix products
    np.testing.assert_allclose(together, one_by_one, rtol=1e-4, atol=1e-4)


def test_forward_matches_naive_decoder():
    model = make_model()
    streamlines = make_streamlines([4, 1, 3])
    points, flags, _ = _graph(streamlines)
    nodes = model._encode(model, points, flags)
    x = model._dense(nodes, model.layers["lin2"][0])
    expected = naive_edgeconv(model, np.split(x, [4, 5]), model.layers["conv3"])
    expected = naive_edgeconv(model, np.split(expected, [4, 5]), model.layers["conv4"])
    np.testing.assert_allclose(model.forward(streamlines), expected, rtol=1e-4, atol=1e-4)
