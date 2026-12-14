import math

import numpy as np

from ._common import _ACTIVATIONS, LEAKY_SLOPE


def _erf(x):
    """Abramowitz and Stegun 7.1.26, max absolute error 1.5e-7 (same as the shaders)."""
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return np.sign(x) * (1.0 - p * np.exp(-a * a))


def _activate_np(x, activation):
    """Apply ``activation`` (case insensitive) to ``x``; ``None`` returns ``x`` unchanged."""
    if activation is None:
        return x
    name = activation.lower()
    if name == "relu":
        return np.maximum(x, 0)
    if name == "leakyrelu":
        return np.where(x >= 0, x, LEAKY_SLOPE * x)
    if name == "gelu":
        return (0.5 * x * (1.0 + _erf(x * np.float32(1 / math.sqrt(2))))).astype(np.float32)
    raise ValueError(
        f"The provided activation {activation!r} is not available. "
        f"Please choose among {_ACTIVATIONS}"
    )
