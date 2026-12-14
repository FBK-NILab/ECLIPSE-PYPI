import math

import numpy as np
import pytest

from eclipse.backend._common import _ACTIVATIONS, LEAKY_SLOPE
from eclipse.backend.cpu import _activate_np, _erf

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
