"""ECLIPSE with PyTorch and PyTorch Geometric, on the CPU or on a CUDA GPU.

This is the original model (``src/models/ECLIPSE_torch.py``), with the interface of
``eclipse.backend.cpu.ECLIPSE``: ``embed`` and ``forward`` take a list of streamlines and return
NumPy arrays. It is imported only by ``load_model(backend="torch")``, so the other backends do
not need PyTorch.

Differences with the original:

- The network is built from ``eclipse.backend._common.get_blocks``, and its blocks are connected
  by the functions of ``_encoders`` and ``_decoders``, as in ``cpu.py``. The parameter names are
  those of the original, so its checkpoints load unchanged.
- The weights are read by ``eclipse.backend.checkpoint.load_checkpoint``, without ``torch.load``,
  and converted with ``torch.as_tensor``.
- The graph of all the streamlines is built at once from ``_graph``, instead of one
  ``torch_geometric.data.Data`` per streamline. A streamline without points gets a row of
  zeros, as with the NumPy backend; the original raised.
- An unknown activation raises ``ValueError`` instead of failing an ``assert``.

The absolute ``import torch`` below imports PyTorch, not this module: never run this file as a
script, which would put its folder on ``sys.path``.

Notes:
    How each architecture connects its blocks is in ``_encoders`` and
    ``_decoders``, with the same keys as ``_architectures`` in ``_common.py``.
    A function takes the network, its input and the edge index. Add a pair when a
    release adds an architecture; a release that only changes the layer sizes reuses an existing one.

"""

import numpy as np
import torch
from torch.nn import GELU, BatchNorm1d, LeakyReLU, Linear, ReLU, Sequential
from torch_geometric.nn import EdgeConv, global_mean_pool

from ._common import _ACTIVATIONS, LEAKY_SLOPE, _graph, get_blocks, get_model_config

_activation_modules = {
    "relu": ReLU,
    "leakyrelu": lambda: LeakyReLU(LEAKY_SLOPE),
    "gelu": GELU,
}


def torch_device(index=None):
    """Return the PyTorch device to run on.

    Parameters
    ----------
    index : int, optional
        Index of the CUDA GPU, as in ``torch.cuda``. ``None`` (default) is the CPU.

    Returns
    -------
    torch.device

    Raises
    ------
    RuntimeError
        If ``index`` is given and CUDA is not available.
    ValueError
        If ``index`` is not the index of a CUDA GPU.
    """
    if index is None:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available: install the CUDA build of PyTorch, or use gpu=None"
        )
    count = torch.cuda.device_count()
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < count:
        names = [torch.cuda.get_device_name(i) for i in range(count)]
        raise ValueError(f"GPU {index} not found. Available CUDA GPUs are {names}")
    return torch.device(f"cuda:{index}")


def _activation(name):
    """Return a new activation module, or ``None`` for no activation.

    Raises
    ------
    ValueError
        If the activation is not available.
    """
    if name is None:
        return None
    if name.lower() not in _activation_modules:
        raise ValueError(
            f"The provided activation {name!r} is not available. Please choose among {_ACTIVATIONS}"
        )
    return _activation_modules[name.lower()]()


def _mlp(channels, activation, batch_norm):
    """Layers of ``Linear -> activation -> BatchNorm``, named as in the original ``MLP``."""
    layers = []
    for i in range(1, len(channels)):
        layer = [Linear(channels[i - 1], channels[i])]
        if activation is not None:
            layer.append(_activation(activation))
        if batch_norm:
            layer.append(BatchNorm1d(channels[i]))
        layers.append(Sequential(*layer))
    return Sequential(*layers)


class _Network(torch.nn.Module):
    """The blocks of ``get_blocks`` as PyTorch modules, one attribute per block name.

    An ``"edgeconv"`` block is an ``EdgeConv`` around its MLP, an ``"mlp"`` block is the MLP.
    """

    def __init__(self, config):
        super().__init__()
        for block in get_blocks("custom", config):
            mlp = _mlp(block.channels, config["activation"], block.batch_norm)
            if block.kind == "edgeconv":
                setattr(self, block.name, EdgeConv(mlp, aggr=config["aggr"]))
            elif block.kind == "mlp":
                setattr(self, block.name, mlp)
            else:
                raise NotImplementedError(f"Block {block.name!r} has unknown kind {block.kind!r}")


def _edge_index(flags):
    """Edges of the chain graph of the streamlines, from the flags of ``_graph``.

    Each point is linked to its previous and its next point, in both directions, and never to
    a point of another streamline. Row 0 holds the sources and row 1 the targets, as in PyTorch
    Geometric.

    Returns
    -------
    np.ndarray of shape (2, n_edges), int64
    """
    first = np.flatnonzero(flags & 2)
    second = first + 1
    return np.stack([np.concatenate([first, second]), np.concatenate([second, first])])


class ECLIPSETorch:
    """ECLIPSE in evaluation mode, with PyTorch, on the CPU or on a CUDA GPU.

    Parameters
    ----------
    state_dict : dict of str to np.ndarray
        Weights of the PyTorch model, e.g. ``load_checkpoint(path)["model"]``. It is not changed.
    which : str, optional
        The released checkpoint the weights come from, ``"latest"`` (default) or
        ``"custom"``, as in ``get_model_config``.
    config : dict, optional
        The architecture of custom weights, required with ``which="custom"``.
    device : torch.device or str, optional
        Where to run, e.g. from ``torch_device``. ``None`` (default) is the CPU.

    Attributes
    ----------
    network : torch.nn.Module
        The PyTorch modules, in evaluation mode, with the parameter names of the checkpoint.

    Raises
    ------
    KeyError
        If the state dict misses arrays or has arrays that the model does not use.
    ValueError
        If a weight has the wrong shape, or for the reasons of ``get_model_config``.
    NotImplementedError
        If the architecture has no encoder or decoder in ``_encoders`` and ``_decoders``.
    """

    def __init__(self, state_dict, which="latest", config=None, *, device=None):
        self.config = get_model_config(which, config)
        self.input_size = self.config["input_size"]
        self.embedding_size = self.config["embedding_size"]

        architecture = self.config["architecture"]
        if architecture not in _encoders or architecture not in _decoders:
            raise NotImplementedError(
                f"The architecture {architecture!r} has no encoder or decoder with PyTorch"
            )
        self._encode = _encoders[architecture]
        self._decode = _decoders[architecture]

        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.network = _Network(self.config)
        self.network.load_state_dict(self._tensors(state_dict))
        self.network.to(self.device).eval()


    def _tensors(self, state_dict):
        """The arrays of ``state_dict`` as tensors, checked against the parameters of the network.

        Raises ``KeyError`` and ``ValueError`` as ``fold_weights`` does, instead of the
        ``RuntimeError`` of ``load_state_dict``.
        """
        expected = self.network.state_dict()
        missing = sorted(set(expected) - set(state_dict))
        if missing:
            raise KeyError(f"Missing keys in the state dict: {missing}")
        unexpected = sorted(set(state_dict) - set(expected))
        if unexpected:
            raise KeyError(f"Unexpected keys in the state dict: {unexpected}")
        tensors = {}
        for name, value in state_dict.items():
            tensor = torch.as_tensor(np.asarray(value))
            if tensor.shape != expected[name].shape:
                raise ValueError(
                    f"{name} has shape {tuple(tensor.shape)}, expected {tuple(expected[name].shape)}"
                )
            tensors[name] = tensor
        return tensors


    @property
    def on_gpu(self):
        """Whether the model runs on a GPU."""
        return self.device.type != "cpu"


    def _graph(self, streamlines):
        """Points, edge index and streamline of each point, as tensors on the device."""
        points, flags, offsets = _graph(streamlines)
        if not points.flags.writeable:
            points = points.copy()
        batch = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        return (
            torch.from_numpy(points).to(self.device),
            torch.from_numpy(_edge_index(flags)).to(self.device),
            torch.from_numpy(batch).to(self.device),
        )


    @torch.inference_mode()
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
        points, edge_index, batch = self._graph(streamlines)
        nodes = self._encode(self.network, points, edge_index)
        if per_point:
            return nodes.cpu().numpy()
        return global_mean_pool(nodes, batch, size=len(streamlines)).cpu().numpy()


    @torch.inference_mode()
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
        points, edge_index, _ = self._graph(streamlines)
        nodes = self._encode(self.network, points, edge_index)
        return self._decode(self.network, nodes, edge_index).cpu().numpy()


    __call__ = forward


def _encode_icpr_2026(network, points, edge_index):
    """Per-point embeddings of the ICPR 2026 architecture: lin1 takes conv1 and conv2 side by side."""
    x1 = network.conv1(points, edge_index)
    x2 = network.conv2(x1, edge_index)
    return network.lin1(torch.cat([x1, x2], dim=1))


def _decode_icpr_2026(network, nodes, edge_index):
    """Reconstructed points of the ICPR 2026 architecture, from the per-point embeddings."""
    x = network.lin2(nodes)
    x = network.conv3(x, edge_index)
    return network.conv4(x, edge_index)


_encoders = {
    "icpr_2026": _encode_icpr_2026,
}
_decoders = {
    "icpr_2026": _decode_icpr_2026,
}
