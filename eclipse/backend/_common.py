"""Parts of ECLIPSE that do not depend on how the model is run.

This module computes no embedding. It prepares the numbers used by the backends that
implement the model by hand (NumPy and WebGPU):

- ``get_model_config``: the architecture of a released checkpoint, chosen by name with the
  same keys as ``eclipse.fetcher.get_checkpoint_path`` (``"latest"``, ``"icpr_2026"``,
  ``"custom"``).
- ``get_blocks``: the blocks of the model (name, type, layer sizes, ...), computed from that
  architecture. ``layer_sizes`` gives only their sizes.
- ``fold_mlp`` and ``fold_weights``: read the weights of the checkpoint, check them, and
  replace each BatchNorm with a multiplication and an addition (see ``fold_mlp``).
- ``split_first``: the first layer of an EdgeConv as two weights, one per point of the edge.

The PyTorch backend does not need ``fold_mlp`` or ``fold_weights``: PyTorch reads the
checkpoint and runs BatchNorm itself.

To add a release, add its configuration to ``_released_configs`` with the same key as in
``eclipse.fetcher._released_checkpoints``, and update ``LATEST`` in both modules. Its
``"architecture"`` names a function of ``_architectures``: reuse an existing one if only the
values change, or write a new one if the blocks change.

The blocks have the following structure:
    - name: e.g. "conv1"
    - kind: "edgeconv" (an MLP applied to [x_i, x_j - x_i], then aggregated) or "mlp"
        (layers of Linear -> activation -> BatchNorm applied to each row). "linear" is
        reserved for a plain Linear layer, without activation or BatchNorm.
    - prefix: its name in the state dict, e.g. "conv1.nn"
    - channels: input size followed by the output size of each of its layers
    - batch_norm: whether its layers have a BatchNorm


Note: For computational reasons, one layer of the MLP is computed as: activation(x @ weight.T + bias) * scale + shift
      through a Dense tuple

"""

import logging
from collections import namedtuple

import numpy as np

_released_configs = {
    "icpr_2026": {
        "input_size": 3,
        "hidden_dims_ec": [64, 64, 64],
        "hidden_dims_dec": [128],
        "embedding_size": 32,
        "aggr": "max",
        "batch_norm": True,
        "activation": "relu",
        "architecture": "icpr_2026"
    },
}
LATEST = "icpr_2026"

_available_config_keys = [*_released_configs, "latest", "custom"]
_CONFIG_FIELDS = set(_released_configs[LATEST])

BN_EPS = 1e-5
LEAKY_SLOPE = 0.2
WORKGROUP_SIZE = 64
BLOCK = 16

_ACTIVATIONS = ("relu", "leakyrelu", "gelu", None)
_AGGREGATIONS = ("max", "mean", "add", "sum")

Block = namedtuple("Block", ["name", "kind", "prefix", "channels", "batch_norm"])

Dense = namedtuple("Dense", ["weight", "bias", "scale", "shift"])


def get_model_config(which="latest", config=None):
    """Return the architecture of a checkpoint of ECLIPSE.

    Parameters
    ----------
    which : str, optional
        Checkpoint, case insensitive, with the same names as
        ``eclipse.fetcher.get_checkpoint_path``:

        - ``"latest"`` (default): the most recent release, currently ``"icpr_2026"``.
        - ``"icpr_2026"``: the checkpoint released for ICPR 2026.
        - ``"custom"``: the architecture given in ``config``, e.g. for custom weights.

    config : dict, optional
        Architecture of custom weights. Required with ``"custom"``, and used only with it.
        It needs the keys ``input_size``, ``hidden_dims_ec``, ``hidden_dims_dec``,
        ``embedding_size``, ``aggr``, ``batch_norm``, ``activation`` and ``architecture``
        (a key of ``_architectures``, e.g. ``"icpr_2026"``). ``activation`` is case
        insensitive and is returned in lowercase.

    Returns
    -------
    dict
        A copy of the architecture, which the caller can change freely.

    Raises
    ------
    ValueError
        If ``which`` is unknown, if ``config`` is missing with ``"custom"``, or if ``config``
        has missing, unknown or unsupported values.

    Notes
    -----
    With a released checkpoint, ``config`` is ignored and a warning is logged.
    """
    which = which.lower()
    logger = logging.getLogger("config")
    if which == "latest":
        which = LATEST

    if which in _released_configs:
        if config is not None:
            logger.warning("custom configs are ignored when using release weights. To use custom configs provide your own checkpoint")
        config = _released_configs[which]
    elif which == "custom":
        if config is None:
            raise ValueError("When 'which' is set to custom the 'config' parameter is required")
        config = dict(config)
        if isinstance(config.get("activation"), str):
            config["activation"] = config["activation"].lower()
        _check_config(config)
    else:
        raise ValueError(
            f"The only configurations available are {_available_config_keys}, you passed {which}"
        )

    return {k: list(v) if isinstance(v, list) else v for k, v in config.items()}


def _check_config(config):
    """Check the keys and the values of a custom ``config``, as described in ``get_model_config``.

    Raises
    ------
    ValueError
        If keys are missing or unknown, or if the activation, the aggregation or the architecture
        is not supported. The sizes are not checked.
    """
    missing = _CONFIG_FIELDS - set(config)
    unknown = set(config) - _CONFIG_FIELDS
    if missing or unknown:
        raise ValueError(
            f"Invalid config: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}"
        )
    if config["activation"] not in _ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation {config['activation']!r}, choose one among {_ACTIVATIONS}"
        )
    if config["aggr"] not in _AGGREGATIONS:
        raise ValueError(
            f"Unsupported aggregation {config['aggr']!r}, choose one among {_AGGREGATIONS}"
        )
    if config["architecture"] not in _architectures:
        raise ValueError(
            f"Unknown architecture {config['architecture']!r}, "
            f"choose one among {list(_architectures)}"
        )


def _icpr_2026_blocks(config):
    """
        Blocks of the architecture released for ICPR 2026, as in the original PyTorch model.

        Note:
            In this architecture, hidden_dims_ec[:-1:-1] is a typo for [-2::-1], but it is always empty, so conv4 has a
            single layer. The weights of ICPR 2026 were trained like this: do not change it here.

    """
    input_size = config["input_size"]
    hidden_dims_ec = config["hidden_dims_ec"]
    hidden_dims_dec = config["hidden_dims_dec"]
    embedding_size = config["embedding_size"]
    batch_norm = config["batch_norm"]

    enc_ec = [2 * input_size] + hidden_dims_ec
    enc_dec = [enc_ec[-1] * 2] + hidden_dims_dec
    latent = hidden_dims_ec[-1] + hidden_dims_dec[-1]
    dec_dec = [latent * 2] + hidden_dims_dec[::-1] + [enc_ec[-1]]
    dec_ec = [2 * dec_dec[-1]] + hidden_dims_ec[:-1:-1] + [input_size]

    return (
        Block("conv1", "edgeconv", "conv1.nn", enc_ec, batch_norm),
        Block("conv2", "edgeconv", "conv2.nn", enc_dec, batch_norm),
        Block("lin1", "mlp", "lin1", [latent, embedding_size], True),
        Block("lin2", "mlp", "lin2", [embedding_size, latent], True),
        Block("conv3", "edgeconv", "conv3.nn", dec_dec, batch_norm),
        Block("conv4", "edgeconv", "conv4.nn", dec_ec, batch_norm),
    )


_architectures = {
    "icpr_2026": _icpr_2026_blocks,
}


def get_blocks(which="latest", config=None):
    """Return the blocks of ECLIPSE, in the order they are applied.

    Parameters
    ----------
    which, config
        The architecture, as in ``get_model_config``. The blocks are built by the function of
        ``_architectures`` named in its ``"architecture"``.

    Returns
    -------
    tuple of Block
        For ``"icpr_2026"``, six blocks: the encoder ``conv1``, ``conv2`` and ``lin1`` (which
        gives the embedding), and the decoder ``lin2``, ``conv3`` and ``conv4``.

    Notes
    -----
    An EdgeConv gives its layers ``[x_i, x_j - x_i]``, so the input size of each EdgeConv is
    twice the size of the features of a point.
    """
    config = get_model_config(which, config)
    return _architectures[config["architecture"]](config)


def layer_sizes(which="latest", config=None):
    """Return the input and output sizes of the layers of each block of ECLIPSE.

    Parameters
    ----------
    which, config
        The architecture, as in ``get_model_config``.

    Returns
    -------
    dict of str to list of int
        For each block, the size of its input followed by the output size of each of its
        layers. For ``"icpr_2026"``::

            conv1: [6, 64, 64, 64]    conv2: [128, 128]    lin1: [192, 32]
            lin2:  [32, 192]          conv3: [384, 128, 64]  conv4: [128, 3]
    """
    return {block.name: block.channels for block in get_blocks(which, config)}


def fold_mlp(state_dict, prefix, channels, activation="relu", batch_norm=True):
    """Take the layers of one block out of a state dict, folding each BatchNorm.

    In the checkpoint, each layer is ``Linear -> activation -> BatchNorm``. Once training is
    over, BatchNorm uses fixed statistics, and computes for each channel::

        gamma * (y - running_mean) / sqrt(running_var + eps) + beta

    which is the same as ``y * scale + shift`` with::

        scale = gamma / sqrt(running_var + eps)
        shift = beta - running_mean * scale

    So the six arrays of a layer (weight, bias, gamma, beta, mean and variance) become four.

    Parameters
    ----------
    state_dict : dict of str to np.ndarray
        Weights of the PyTorch model. The arrays used are removed from it, so the caller can
        detect the ones that are left over.
    prefix : str
        Name of the block in the state dict, e.g. ``"conv1.nn"`` or ``"lin1"``.
    channels : list of int
        Input size followed by the output size of each layer, as in ``Block.channels``.
    activation : str or None, optional
        Activation of the model. It decides where BatchNorm is in each layer: at index 2 after
        an activation, at index 1 without one.
    batch_norm : bool, optional
        Whether the layers have a BatchNorm. Without it, scale is 1 and shift is 0.

    Returns
    -------
    list of Dense
        One per layer, as float32 arrays.

    Raises
    ------
    KeyError
        If an array of the block is missing from the state dict.
    ValueError
        If a weight does not have the shape given by ``channels``.
    """
    bn_index = 2 if activation is not None else 1
    layers = []
    for i in range(1, len(channels)):
        p = f"{prefix}.{i - 1}"
        weight = np.asarray(state_dict.pop(f"{p}.0.weight"), dtype=np.float32)
        bias = np.asarray(state_dict.pop(f"{p}.0.bias"), dtype=np.float32)
        expected = (channels[i], channels[i - 1])
        if weight.shape != expected:
            raise ValueError(f"{p}.0.weight has shape {weight.shape}, expected {expected}")
        if batch_norm:
            q = f"{p}.{bn_index}"
            gamma = np.asarray(state_dict.pop(f"{q}.weight"), dtype=np.float32)
            beta = np.asarray(state_dict.pop(f"{q}.bias"), dtype=np.float32)
            mean = np.asarray(state_dict.pop(f"{q}.running_mean"), dtype=np.float32)
            var = np.asarray(state_dict.pop(f"{q}.running_var"), dtype=np.float32)
            state_dict.pop(f"{q}.num_batches_tracked", None)
            scale = (gamma / np.sqrt(var + BN_EPS)).astype(np.float32)
            shift = (beta - mean * scale).astype(np.float32)
        else:
            scale = np.ones(channels[i], np.float32)
            shift = np.zeros(channels[i], np.float32)
        layers.append(Dense(weight, bias, scale, shift))
    return layers


def fold_weights(state_dict, which="latest", config=None):
    """Fold all the weights of ECLIPSE, block by block.

    Parameters
    ----------
    state_dict : dict of str to np.ndarray
        Weights of the PyTorch model, e.g. ``load_checkpoint(path)["model"]``. It is not changed.
    which, config
        The architecture the weights were trained with, as in ``get_model_config``. Use the
        same ``which`` as for ``eclipse.fetcher.get_checkpoint_path``.

    Returns
    -------
    dict of str to list of Dense
        The layers of each block of ``get_blocks``, in the same order.

    Raises
    ------
    KeyError
        If an array is missing, or if the state dict has arrays that the model does not use.
    ValueError
        If a weight does not have the expected shape, or for the reasons of ``get_model_config``.
    """
    config = get_model_config(which, config)
    remaining = dict(state_dict)
    blocks = {}
    for block in _architectures[config["architecture"]](config):
        blocks[block.name] = fold_mlp(
            remaining,
            block.prefix,
            block.channels,
            activation=config["activation"],
            batch_norm=block.batch_norm,
        )
    if remaining:
        raise KeyError(f"Unexpected keys in the state dict: {sorted(remaining)}")
    return blocks


def split_first(layer):
    """Split the first layer of an EdgeConv into the parts applied to x_i and to x_j.

    The first layer of an EdgeConv takes ``[x_i, x_j - x_i]``. Writing its weight as
    ``[wa | wb]``::

        [x_i, x_j - x_i] @ [wa | wb].T = x_i @ (wa - wb).T + x_j @ wb.T

    so each part can be computed once per point instead of once per edge.

    Parameters
    ----------
    layer : Dense
        The first layer of the block, of input size ``2 * in``.

    Returns
    -------
    w_self, w_nbr : np.ndarray of shape (out, in), float32
        ``wa - wb``, applied to the point itself, and ``wb``, applied to its neighbour.

    Raises
    ------
    ValueError
        If the input size of the layer is odd.
    """
    cin2 = layer.weight.shape[1]
    if cin2 % 2:
        raise ValueError(f"The first layer of an EdgeConv needs an even input size, got {cin2}")
    wa, wb = layer.weight[:, : cin2 // 2], layer.weight[:, cin2 // 2 :]
    return (wa - wb).astype(np.float32), np.ascontiguousarray(wb, dtype=np.float32)


def _is_array_sequence(streamlines):
    """Whether ``streamlines`` is a nibabel ``ArraySequence``, such as dipy ``Streamlines``.

    It is checked from its arrays, so that nibabel is not imported here.
    """
    return (
        isinstance(getattr(streamlines, "_data", None), np.ndarray)
        and isinstance(getattr(streamlines, "_offsets", None), np.ndarray)
        and isinstance(getattr(streamlines, "_lengths", None), np.ndarray)
    )


def _is_point_array(streamlines):
    """Whether ``streamlines`` is an array of shape (n_streamlines, n_points, 3)."""
    return (
        isinstance(streamlines, np.ndarray) and streamlines.ndim == 3 and streamlines.shape[2] == 3
    )


def _lengths(streamlines, start=0, end=None):
    """Number of points of ``streamlines[start:end]``, as an np.ndarray of int64.

    Read from the arrays of an ``ArraySequence`` or a 3D array, without a Python loop.
    """
    if end is None:
        end = len(streamlines)
    if _is_point_array(streamlines):
        n_lines, n_points = streamlines[start:end].shape[:2]
        return np.full(n_lines, n_points, dtype=np.int64)
    if _is_array_sequence(streamlines):
        return np.asarray(streamlines._lengths[start:end], dtype=np.int64)
    return np.array([len(line) for line in _subset(streamlines, start, end)], dtype=np.int64)


def _subset(streamlines, start, end):
    """``streamlines[start:end]``, without a copy when it is all of them."""
    return streamlines if start == 0 and end == len(streamlines) else streamlines[start:end]


def _contiguous_slice(streamlines, start, end, lengths, n_nodes):
    """The points of ``streamlines[start:end]``, an ``ArraySequence``, read from its data.

    Returns an np.ndarray of shape (n_nodes, 3), float32, which is a view of the data when it is
    already float32 and contiguous, or ``None`` when the points of these streamlines are not
    stored one after the other.
    """
    data = streamlines._data
    if data.ndim != 2 or data.shape[1] != 3:
        return None
    sub_offsets = streamlines._offsets[start:end]
    if len(sub_offsets) > 1 and not np.all(sub_offsets[1:] == sub_offsets[:-1] + lengths[:-1]):
        return None
    p0 = int(sub_offsets[0])
    p1 = int(sub_offsets[-1] + lengths[-1])
    if 0 <= p0 <= p1 <= len(data) and (p1 - p0) == n_nodes:
        return np.ascontiguousarray(data[p0:p1], dtype=np.float32)
    return None


def _graph(streamlines, start=0, end=None):
    """Concatenated points, neighbour flags and per-streamline node offsets.

    Parameters
    ----------
    streamlines : sequence of array_like of shape (n_points, 3)
        A list of arrays, a nibabel ``ArraySequence`` (dipy ``Streamlines``) or an array of shape
        (n_streamlines, n_points, 3). The last two are read without a Python loop.
    start, end : int, optional
        Use only ``streamlines[start:end]``, without slicing them first. By default all of them.

    Returns
    -------
    points : np.ndarray of shape (n_nodes, 3), float32, C-contiguous
        The points of the streamlines, concatenated in order. It may be a view of the data of
        an ``ArraySequence``: do not modify it.
    flags : np.ndarray of shape (n_nodes,), uint32
        Bit 1 if the point has a previous point on its streamline, bit 2 if it has a next one.
    offsets : np.ndarray of shape (n_streamlines + 1,), int64
        First point of each streamline, then the number of points.
    """
    if end is None:
        end = len(streamlines)
    lengths = _lengths(streamlines, start, end)

    offsets = np.empty(len(lengths) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    n_nodes = int(offsets[-1])

    if n_nodes == 0:
        points = np.empty((0, 3), dtype=np.float32)
    elif _is_point_array(streamlines):
        points = np.ascontiguousarray(streamlines[start:end], dtype=np.float32).reshape(-1, 3)
    else:
        points = None
        if _is_array_sequence(streamlines):
            points = _contiguous_slice(streamlines, start, end, lengths, n_nodes)
        if points is None:
            points = np.ascontiguousarray(np.concatenate([
                np.asarray(line, dtype=np.float32).reshape(-1, 3)
                for line in _subset(streamlines, start, end)
            ]))

    flags = np.full(n_nodes, 3, dtype=np.uint32)
    if n_nodes:
        nonempty = lengths > 0
        first, last = offsets[:-1], offsets[1:] - 1
        if not nonempty.all():
            first, last = first[nonempty], last[nonempty]
        flags[first] &= np.uint32(2)
        flags[last] &= np.uint32(1)
    return points, flags, offsets

