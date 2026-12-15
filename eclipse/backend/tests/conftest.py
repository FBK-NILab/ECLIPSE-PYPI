"""Fixtures shared by the tests of the backends.

pytest loads this file by itself: every test file in this folder can use these fixtures by
naming them as arguments, without importing them.
"""

import numpy as np
import pytest

from eclipse.backend._common import get_blocks, get_model_config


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


@pytest.fixture(scope="session")
def device():
    """A WebGPU device: the most powerful GPU, or a software adapter (llvmpipe) when there is none.

    Skips the test without ``wgpu`` or without any adapter.
    """
    pytest.importorskip("wgpu")
    from eclipse.backend.wgpu import webgpu_device

    try:
        return webgpu_device(allow_software=True)
    except RuntimeError as error:
        pytest.skip(str(error))
