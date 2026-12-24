import logging

import numpy as np
import pytest
from dipy.tracking.streamline import Streamlines
from nibabel.streamlines import ArraySequence

from eclipse.backend._common import (
    _ACTIVATIONS,
    _AGGREGATIONS,
    _CONFIG_FIELDS,
    BN_EPS,
    LATEST,
    Block,
    Dense,
    _architectures,
    _available_config_keys,
    _graph,
    _lengths,
    _released_configs,
    fold_mlp,
    fold_weights,
    get_blocks,
    get_model_config,
    layer_sizes,
    split_first,
)

ICPR_2026_SIZES = {
    "conv1": [6, 64, 64, 64],
    "conv2": [128, 128],
    "lin1": [192, 32],
    "lin2": [32, 192],
    "conv3": [384, 128, 64],
    "conv4": [128, 3],
}


def custom_config(**changes):
    """The ICPR 2026 architecture with some values changed."""
    return {**get_model_config("icpr_2026"), **changes}


# ---------------------------------------------------------------- released configurations


def test_latest_is_a_released_config():
    assert LATEST in _released_configs


def test_available_keys_list_every_option():
    assert set(_available_config_keys) == {*_released_configs, "latest", "custom"}


@pytest.mark.parametrize("which", list(_released_configs))
def test_released_config_is_valid(which):
    config = _released_configs[which]
    assert set(config) == _CONFIG_FIELDS
    assert config["activation"] in _ACTIVATIONS
    assert config["aggr"] in _AGGREGATIONS
    assert config["architecture"] in _architectures


# ---------------------------------------------------------------- get_model_config


def test_default_is_latest():
    assert get_model_config() == get_model_config(LATEST)


def test_icpr_2026_config():
    assert get_model_config("icpr_2026") == {
        "input_size": 3,
        "hidden_dims_ec": [64, 64, 64],
        "hidden_dims_dec": [128],
        "embedding_size": 32,
        "aggr": "max",
        "batch_norm": True,
        "activation": "relu",
        "architecture": "icpr_2026",
    }


def test_which_is_case_insensitive():
    assert get_model_config("ICPR_2026") == get_model_config("icpr_2026")
    assert get_model_config("Latest") == get_model_config("latest")


def test_returned_config_is_a_copy():
    config = get_model_config("icpr_2026")
    config["embedding_size"] = 1
    config["hidden_dims_ec"].append(1)

    assert get_model_config("icpr_2026")["embedding_size"] == 32
    assert get_model_config("icpr_2026")["hidden_dims_ec"] == [64, 64, 64]


def test_unknown_config_raises():
    with pytest.raises(ValueError, match="The only configurations available"):
        get_model_config("not_a_release")


def test_custom_config():
    config = custom_config(embedding_size=16)
    result = get_model_config("custom", config)

    assert result == config
    assert result is not config


@pytest.mark.parametrize("name", ["ReLU", "LeakyReLU", "GELU"])
def test_custom_activation_is_case_insensitive(name):
    config = custom_config(activation=name)
    result = get_model_config("custom", config)

    assert result["activation"] == name.lower()
    assert config["activation"] == name  # the caller's dict is unchanged


def test_custom_without_config_raises():
    with pytest.raises(ValueError, match="'config' parameter is required"):
        get_model_config("custom")


@pytest.mark.parametrize(
    "config, message",
    [
        ({"aggr": "max"}, "missing keys"),
        (custom_config(dropout=0.5), "unknown keys"),
        (custom_config(activation="tanh"), "Unsupported activation"),
        (custom_config(aggr="min"), "Unsupported aggregation"),
        (custom_config(architecture="transformer"), "Unknown architecture"),
    ],
)
def test_invalid_custom_config_raises(config, message):
    with pytest.raises(ValueError, match=message):
        get_model_config("custom", config)


def test_config_with_release_is_ignored_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        config = get_model_config("icpr_2026", custom_config(embedding_size=16))

    assert config == get_model_config("icpr_2026")
    assert "custom configs are ignored" in caplog.text


def test_release_without_config_does_not_warn(caplog):
    with caplog.at_level(logging.WARNING):
        get_model_config("icpr_2026")

    assert caplog.text == ""


# ---------------------------------------------------------------- get_blocks and layer_sizes


def test_icpr_2026_blocks():
    blocks = get_blocks("icpr_2026")

    assert all(isinstance(block, Block) for block in blocks)
    assert [block.name for block in blocks] == list(ICPR_2026_SIZES)
    assert [block.kind for block in blocks] == [
        "edgeconv", "edgeconv", "mlp", "mlp", "edgeconv", "edgeconv"
    ]
    assert [block.prefix for block in blocks] == [
        "conv1.nn", "conv2.nn", "lin1", "lin2", "conv3.nn", "conv4.nn"
    ]
    assert all(block.batch_norm for block in blocks)


def test_mlp_blocks_always_have_batch_norm():
    blocks = get_blocks("custom", custom_config(batch_norm=False))

    assert {block.name: block.batch_norm for block in blocks} == {
        "conv1": False, "conv2": False, "lin1": True, "lin2": True, "conv3": False, "conv4": False
    }


def test_blocks_come_from_the_architecture_of_the_config():
    config = custom_config(embedding_size=16)
    assert get_blocks("custom", config) == _architectures["icpr_2026"](config)


@pytest.mark.parametrize("which", ["latest", "LATEST", "icpr_2026", "ICPR_2026"])
def test_layer_sizes_accepts_any_spelling(which):
    assert layer_sizes(which) == ICPR_2026_SIZES



def test_icpr_2026_sizes():
    assert layer_sizes("icpr_2026") == ICPR_2026_SIZES


def test_sizes_follow_the_config():
    sizes = layer_sizes("custom", custom_config(input_size=4, embedding_size=16))

    assert sizes["conv1"] == [8, 64, 64, 64]
    assert sizes["lin1"] == [192, 16]
    assert sizes["lin2"] == [16, 192]
    assert sizes["conv4"] == [128, 4]


def test_conv4_has_a_single_layer():
    # hidden_dims_ec[:-1:-1] is always empty: the released weights depend on it
    sizes = layer_sizes("custom", custom_config(hidden_dims_ec=[32, 48, 64]))

    assert sizes["conv1"] == [6, 32, 48, 64]
    assert sizes["conv4"] == [128, 3]


# ---------------------------------------------------------------- fold_mlp


def test_folding_matches_batch_norm(random_state_dict):
    sd = random_state_dict
    gamma, beta = sd["lin1.0.2.weight"], sd["lin1.0.2.bias"]
    mean, var = sd["lin1.0.2.running_mean"], sd["lin1.0.2.running_var"]
    y = np.random.default_rng(1).normal(size=(10, 32)).astype(np.float32)

    (layer,) = fold_mlp(dict(sd), "lin1", [192, 32])

    expected = gamma * (y - mean) / np.sqrt(var + BN_EPS) + beta
    np.testing.assert_allclose(y * layer.scale + layer.shift, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(layer.weight, sd["lin1.0.0.weight"])
    np.testing.assert_array_equal(layer.bias, sd["lin1.0.0.bias"])


def test_fold_mlp_removes_the_arrays_it_uses(random_state_dict):
    sd = dict(random_state_dict)
    layers = fold_mlp(sd, "conv1.nn", ICPR_2026_SIZES["conv1"])

    assert len(layers) == 3
    assert all(isinstance(layer, Dense) for layer in layers)
    assert not any(key.startswith("conv1.") for key in sd)
    assert any(key.startswith("conv2.") for key in sd)


def test_fold_mlp_returns_float32(random_state_dict):
    sd = {k: np.asarray(v, dtype=np.float64) for k, v in random_state_dict.items()}
    (layer,) = fold_mlp(sd, "lin1", [192, 32])

    assert all(array.dtype == np.float32 for array in layer)


def test_without_batch_norm(make_state_dict):
    sd = make_state_dict("custom", custom_config(batch_norm=False))
    layers = fold_mlp(sd, "conv1.nn", ICPR_2026_SIZES["conv1"], batch_norm=False)

    for layer in layers:
        np.testing.assert_array_equal(layer.scale, 1)
        np.testing.assert_array_equal(layer.shift, 0)


def test_without_activation_batch_norm_is_at_index_1(make_state_dict):
    sd = make_state_dict("custom", custom_config(activation=None))
    assert "lin1.0.1.running_mean" in sd

    (layer,) = fold_mlp(sd, "lin1", [192, 32], activation=None)

    assert layer.scale.shape == (32,)


def test_wrong_shape_raises(random_state_dict):
    with pytest.raises(ValueError, match="lin1.0.0.weight has shape"):
        fold_mlp(dict(random_state_dict), "lin1", [192, 16])


def test_missing_array_raises(random_state_dict):
    sd = dict(random_state_dict)
    del sd["lin1.0.2.running_var"]
    with pytest.raises(KeyError, match="lin1.0.2.running_var"):
        fold_mlp(sd, "lin1", [192, 32])


# ---------------------------------------------------------------- fold_weights


def test_fold_weights_shapes(random_state_dict):
    blocks = fold_weights(random_state_dict, "icpr_2026")

    assert list(blocks) == [block.name for block in get_blocks("icpr_2026")]
    for name, channels in ICPR_2026_SIZES.items():
        assert len(blocks[name]) == len(channels) - 1
        for layer, n_in, n_out in zip(blocks[name], channels, channels[1:]):
            assert layer.weight.shape == (n_out, n_in)
            assert layer.bias.shape == layer.scale.shape == layer.shift.shape == (n_out,)


def test_fold_weights_does_not_change_the_state_dict(random_state_dict):
    keys = set(random_state_dict)
    fold_weights(random_state_dict)
    assert set(random_state_dict) == keys


def test_fold_weights_custom_config(make_state_dict):
    config = custom_config(input_size=4, embedding_size=16, batch_norm=False)
    blocks = fold_weights(make_state_dict("custom", config), "custom", config)

    assert blocks["conv1"][0].weight.shape == (64, 8)
    assert blocks["lin1"][0].weight.shape == (16, 192)
    np.testing.assert_array_equal(blocks["conv1"][0].scale, 1)


def test_unexpected_array_raises(random_state_dict):
    sd = {**random_state_dict, "conv5.nn.0.0.weight": np.zeros((3, 3))}
    with pytest.raises(KeyError, match="Unexpected keys"):
        fold_weights(sd)


def test_weights_of_another_architecture_raise(make_state_dict):
    sd = make_state_dict("custom", custom_config(embedding_size=16))
    with pytest.raises(ValueError, match="has shape"):
        fold_weights(sd, "icpr_2026")


# ----------------------------------------------------------------------------- split_first


def random_dense(cout, cin, seed=0):
    rng = np.random.default_rng(seed)
    arrays = [rng.normal(size=shape).astype(np.float32) for shape in [(cout, cin), *[(cout,)] * 3]]
    return Dense(*arrays)


def test_split_first_matches_the_edge_input():
    layer = random_dense(5, 8)
    rng = np.random.default_rng(1)
    xi, xj = rng.normal(size=(2, 10, 4)).astype(np.float32)
    w_self, w_nbr = split_first(layer)
    expected = np.concatenate([xi, xj - xi], axis=1) @ layer.weight.T
    np.testing.assert_allclose(xi @ w_self.T + xj @ w_nbr.T, expected, rtol=1e-5, atol=1e-5)


def test_split_first_shapes_and_dtypes():
    w_self, w_nbr = split_first(random_dense(64, 6))
    for w in (w_self, w_nbr):
        assert w.shape == (64, 3)
        assert w.dtype == np.float32
        assert w.flags.c_contiguous


def test_split_first_does_not_change_the_layer():
    layer = random_dense(5, 8)
    before = layer.weight.copy()
    w_self, w_nbr = split_first(layer)
    w_self += 1
    w_nbr += 1
    np.testing.assert_array_equal(layer.weight, before)


def test_split_first_odd_input_raises():
    with pytest.raises(ValueError, match="even input size, got 7"):
        split_first(random_dense(5, 7))


# ----------------------------------------------------------------------------- _graph


def make_streamlines(lengths, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(n, 3)).astype(np.float32) for n in lengths]


def test_graph_offsets_and_flags():
    streamlines = make_streamlines([3, 1, 0, 2])
    points, flags, offsets = _graph(streamlines)

    np.testing.assert_array_equal(offsets, [0, 3, 4, 4, 6])
    # bit 0: has a previous point, bit 1: has a next point
    np.testing.assert_array_equal(flags, [2, 3, 1, 0, 2, 1])
    np.testing.assert_array_equal(points, np.concatenate(streamlines))


def test_graph_dtypes_and_layout():
    points, flags, offsets = _graph(make_streamlines([3, 1, 0, 2]))

    assert points.dtype == np.float32
    assert points.shape == (6, 3)
    assert points.flags["C_CONTIGUOUS"]
    assert flags.dtype == np.uint32
    assert offsets.dtype == np.int64


def test_graph_converts_float64_and_lists():
    lines = [np.arange(6, dtype=np.float64).reshape(2, 3), [[1, 2, 3]]]
    points, flags, offsets = _graph(lines)

    assert points.dtype == np.float32
    np.testing.assert_array_equal(points, [[0, 1, 2], [3, 4, 5], [1, 2, 3]])
    np.testing.assert_array_equal(flags, [2, 1, 0])
    np.testing.assert_array_equal(offsets, [0, 2, 3])


@pytest.mark.parametrize("streamlines", [[], [np.empty((0, 3))]], ids=["no lines", "empty line"])
def test_graph_without_points(streamlines):
    points, flags, offsets = _graph(streamlines)

    assert points.shape == (0, 3)
    assert points.dtype == np.float32
    assert flags.shape == (0,)
    np.testing.assert_array_equal(offsets, [0] * (len(streamlines) + 1))
    assert offsets.dtype == np.int64


def test_graph_accepts_dipy_streamlines():
    # No empty line here: dipy's Streamlines drops zero-length streamlines when built.
    lines = make_streamlines([3, 1, 2])
    expected = _graph(lines)
    result = _graph(Streamlines(lines))

    for a, b in zip(result, expected, strict=True):
        np.testing.assert_array_equal(a, b)


def array_sequence(lengths, seed=0, gap=0):
    """An ArraySequence built from its arrays, so it may hold empty streamlines.

    With ``gap``, ``gap`` unused points are left after each streamline, so that the points of
    consecutive streamlines are not stored one after the other.
    """
    rng = np.random.default_rng(seed)
    lengths = np.asarray(lengths, dtype=np.int64)
    seq = ArraySequence()
    seq._lengths = lengths
    seq._offsets = np.concatenate([[0], np.cumsum(lengths + gap)[:-1]]).astype(np.int64)
    seq._data = rng.normal(size=(int((lengths + gap).sum()), 3)).astype(np.float32)
    return seq


def assert_same_graph(result, expected):
    for a, b in zip(result, expected, strict=True):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


LENGTHS = [3, 1, 0, 5, 2, 0, 0, 4, 1]


@pytest.mark.parametrize("gap", [0, 2], ids=["contiguous", "with gaps"])
@pytest.mark.parametrize("start, end", [(0, None), (2, 7), (3, 4), (5, 7), (4, 4)])
def test_graph_of_an_array_sequence_matches_a_list(gap, start, end):
    seq = array_sequence(LENGTHS, gap=gap)
    lines = [np.array(line) for line in seq]
    stop = len(lines) if end is None else end
    expected = _graph(lines[start:stop])
    assert_same_graph(_graph(seq, start, end), expected)
    assert_same_graph(_graph(seq[start:stop]), expected)
    np.testing.assert_array_equal(_lengths(seq, start, end), [len(x) for x in lines[start:stop]])


def test_graph_of_a_float64_array_sequence():
    seq = array_sequence([2, 3])
    seq._data = seq._data.astype(np.float64)
    assert_same_graph(_graph(seq), _graph([np.array(line) for line in seq]))


@pytest.mark.parametrize("shape", [(4, 5, 3), (1, 1, 3), (3, 0, 3), (0, 7, 3)])
@pytest.mark.parametrize("start, end", [(0, None), (1, 3)])
def test_graph_of_a_3d_array_matches_a_list(shape, start, end):
    array = np.random.default_rng(0).normal(size=shape)
    lines = list(array)
    stop = len(lines) if end is None else end
    assert_same_graph(_graph(array, start, end), _graph(lines[start:stop]))
    np.testing.assert_array_equal(_lengths(array, start, end), [shape[1]] * len(lines[start:stop]))


@pytest.mark.parametrize("start, end", [(0, None), (1, 4), (2, 2)])
def test_graph_of_a_list_with_start_and_end(start, end):
    lines = make_streamlines([3, 1, 0, 2, 4])
    stop = len(lines) if end is None else end
    assert_same_graph(_graph(lines, start, end), _graph(lines[start:stop]))


def test_graph_flags_of_single_and_empty_streamlines():
    _, flags, _ = _graph(array_sequence([1, 0, 2, 0, 1, 3]))
    np.testing.assert_array_equal(flags, [0, 2, 1, 0, 2, 3, 1])
