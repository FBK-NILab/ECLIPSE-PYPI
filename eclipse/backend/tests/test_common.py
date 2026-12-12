import logging

import numpy as np
import pytest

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
    _released_configs,
    fold_mlp,
    fold_weights,
    get_blocks,
    get_model_config,
    layer_sizes,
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


def build_state_dict(which="latest", config=None, seed=0):
    """Random weights with the names and shapes of a PyTorch checkpoint of ECLIPSE."""
    config = get_model_config(which, config)
    bn_index = 2 if config["activation"] is not None else 1
    rng = np.random.default_rng(seed)
    state_dict = {}
    for block in get_blocks("custom", config):
        channels = block.channels
        for i in range(1, len(channels)):
            p = f"{block.prefix}.{i - 1}"
            n_in, n_out = channels[i - 1], channels[i]
            state_dict[f"{p}.0.weight"] = rng.normal(0, 0.2, (n_out, n_in)).astype(np.float32)
            state_dict[f"{p}.0.bias"] = rng.normal(0, 0.2, n_out).astype(np.float32)
            if block.batch_norm:
                q = f"{p}.{bn_index}"
                state_dict[f"{q}.weight"] = rng.normal(1, 0.2, n_out).astype(np.float32)
                state_dict[f"{q}.bias"] = rng.normal(0, 0.2, n_out).astype(np.float32)
                state_dict[f"{q}.running_mean"] = rng.normal(0, 0.5, n_out).astype(np.float32)
                state_dict[f"{q}.running_var"] = rng.uniform(0.5, 2, n_out).astype(np.float32)
                state_dict[f"{q}.num_batches_tracked"] = np.int64(100)
    return state_dict


@pytest.fixture
def make_state_dict():
    """Function building random weights for any architecture, see ``build_state_dict``."""
    return build_state_dict


@pytest.fixture
def random_state_dict():
    """Random weights for the latest released architecture."""
    return build_state_dict()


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
