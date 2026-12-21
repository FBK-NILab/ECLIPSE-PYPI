"""ECLIPSE on the CPU, with NumPy only.

How each architecture connects its blocks is kept in two registries, ``_encoders`` and
``_decoders``, with the same keys as ``_architectures`` in ``_common.py``. An encoder or a
decoder is a function ``f(model, x, flags)``: it takes the model, its input (the points for an
encoder, the per-point embeddings for a decoder) and the flags of ``_graph``. Add a pair when a
release adds an architecture; a release that only changes the layer sizes reuses an existing one.
"""

import math

import numpy as np

from ._common import (
    _ACTIVATIONS,
    LEAKY_SLOPE,
    _graph,
    fold_weights,
    get_model_config,
    split_first,
)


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


class ECLIPSE:
    """ECLIPSE in evaluation mode, on the CPU with NumPy.

    The weights are folded once at construction (BatchNorm into scale and shift, see
    ``fold_weights``), so the model needs neither PyTorch nor a GPU.

    Parameters
    ----------
    state_dict : dict of str to np.ndarray
        Weights of the PyTorch model, e.g. ``load_checkpoint(path)["model"]``. It is not changed.
    which : str, optional
        The released checkpoint the weights come from, ``"latest"`` (default) or
        ``"custom"``, as in ``get_model_config``. Use the same ``which`` as for
        ``eclipse.fetcher.get_checkpoint_path``.
    config : dict, optional
        The architecture of custom weights, required with ``which="custom"``.

    Raises
    ------
    KeyError
        If the state dict misses arrays or has arrays that the model does not use.
    ValueError
        If a weight has the wrong shape, or for the reasons of ``get_model_config``.
    NotImplementedError
        If the architecture has no encoder or decoder in ``_encoders`` and ``_decoders``.
    """

    def __init__(self, state_dict, which="latest", config=None):

        self.config = get_model_config(which, config)
        self.layers = fold_weights(state_dict, which, config)

        self.activation = self.config["activation"]
        self.aggr = "add" if self.config["aggr"] == "sum" else self.config["aggr"]
        self.input_size = self.config["input_size"]
        self.embedding_size = self.config["embedding_size"]

        architecture = self.config["architecture"]
        if architecture not in _encoders or architecture not in _decoders:
            raise NotImplementedError(
                f"The architecture {architecture!r} has no encoder or decoder on the CPU"
            )
        self._encode = _encoders[architecture]
        self._decode = _decoders[architecture]


    @property
    def on_gpu(self):
        """Always ``False``: this model runs on the CPU."""
        return False


    def _dense(self, x, layer):
        """Apply one folded linear layer to ``x`` of shape (N, in): activation, then scale and shift.

        Returns an np.ndarray of shape (N, out).
        """
        return _activate_np(x @ layer.weight.T + layer.bias, self.activation) * layer.scale + layer.shift


    def _edgeconv(self, x, layers, flags):
        """Apply an EdgeConv block over the chain graph of the streamlines.

        Each point i receives the message ``MLP([x_i, x_j - x_i])`` from its previous and its next
        point j, and the messages are combined with ``self.aggr``. The first layer is split as
        ``x_i @ (Wa - Wb).T + x_j @ Wb.T``, so the MLP input is never built.

        Parameters
        ----------
        x : np.ndarray of shape (N, in)
            Features of all the points, the streamlines concatenated.
        layers : list of Dense
            The folded layers of the block's MLP, the first one of input size ``2 * in``.
        flags : np.ndarray of shape (N,)
            From ``_graph``: bit 1 if the point has a previous point, bit 2 if it has a next one.
            A point with neither gets zeros.

        Returns
        -------
        np.ndarray of shape (N, out), float32
        """
        first = layers[0]
        w_self, w_nbr = split_first(first)
        a = x @ w_self.T + first.bias
        b = x @ w_nbr.T
        index = np.arange(len(x))
        valid = [(flags & 1) != 0, (flags & 2) != 0]
        messages = []
        for j in (np.where(valid[0], index - 1, index), np.where(valid[1], index + 1, index)):
            h = _activate_np(a + b[j], self.activation) * first.scale + first.shift
            for layer in layers[1:]:
                h = self._dense(h, layer)
            messages.append(h)
        v0, v1 = valid[0][:, None], valid[1][:, None]
        y0, y1 = messages
        if self.aggr == "max":
            return np.where(v0, np.where(v1, np.maximum(y0, y1), y0), np.where(v1, y1, 0)).astype(np.float32)
        total = np.where(v0, y0, 0) + np.where(v1, y1, 0)
        if self.aggr == "mean":
            total = total / np.maximum(v0.astype(np.float32) + v1, 1)
        return total.astype(np.float32)


    def _embed(self, points, flags, offsets, per_point=False):
        """Embeddings of the streamlines: the mean of the embeddings of their points.

        Takes the output of ``_graph``. Returns an np.ndarray of shape
        (n_streamlines, embedding_size), float32, with a row of zeros for an empty streamline.
        With ``per_point``, returns the embeddings of the points instead of their means.
        """
        nodes = self._encode(self, points, flags)
        if per_point:
            return nodes.astype(np.float32, copy=False)
        lengths = np.diff(offsets)
        sums = np.add.reduceat(np.concatenate([nodes, np.zeros((1, nodes.shape[1]), np.float32)]),
                               np.minimum(offsets[:-1], len(nodes)), axis=0)
        sums[lengths == 0] = 0
        return (sums / np.maximum(lengths, 1)[:, None]).astype(np.float32)


    def embed(self, streamlines, per_point=False):
        """Embed each streamline.

        Parameters
        ----------
        streamlines : sequence of array_like of shape (n_points, 3)
            E.g. a list of arrays or dipy ``Streamlines``. A streamline may have one or no point.
        per_point : bool, optional
            Return the embedding of each point, without averaging them over the streamline.

        Returns
        -------
        np.ndarray of shape (n_streamlines, embedding_size), float32
            One row per streamline, in order; a row of zeros for a streamline with no point.
            With ``per_point``, of shape (total number of points, embedding_size): one row per
            point, the streamlines concatenated in order.
        """
        if len(streamlines) == 0:
            return np.empty((0, self.embedding_size), dtype=np.float32)
        return self._embed(*_graph(streamlines), per_point=per_point)


    def _forward(self, points, flags, offsets):
        """Reconstructed points, of shape (N, input_size), float32: encoder then decoder.

        Takes the output of ``_graph``.
        """
        return self._decode(self, self._encode(self, points, flags), flags)


    def forward(self, streamlines):
        """Reconstruct the points of the streamlines (encoder, then decoder).

        Parameters
        ----------
        streamlines : sequence of array_like of shape (n_points, 3)
            E.g. a list of arrays or dipy ``Streamlines``. A streamline may have one or no point.

        Returns
        -------
        np.ndarray of shape (total number of points, input_size), float32
            The points of all the streamlines, concatenated in order.
        """
        if len(streamlines) == 0:
            return np.empty((0, self.input_size), dtype=np.float32)
        return self._forward(*_graph(streamlines))


    __call__ = forward


def _encode_icpr_2026(model, points, flags):
    """Per-point embeddings of the ICPR 2026 architecture: lin1 takes conv1 and conv2 side by side."""
    x1 = model._edgeconv(points, model.layers["conv1"], flags)
    x2 = model._edgeconv(x1, model.layers["conv2"], flags)
    return model._dense(np.concatenate([x1, x2], axis=1), model.layers["lin1"][0])


def _decode_icpr_2026(model, nodes, flags):
    """Reconstructed points of the ICPR 2026 architecture, from the per-point embeddings."""
    x = model._dense(nodes, model.layers["lin2"][0])
    x = model._edgeconv(x, model.layers["conv3"], flags)
    return model._edgeconv(x, model.layers["conv4"], flags)


_encoders = {
    "icpr_2026": _encode_icpr_2026,
}
_decoders = {
    "icpr_2026": _decode_icpr_2026,
}

