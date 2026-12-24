"""ECLIPSE on a WebGPU device.

- ``list_webgpu_adapters`` and ``webgpu_device``: choose the GPU.
- ``ECLIPSEWgpu``: the model. It folds the weights as the CPU backend does, uploads them once,
  and runs the shaders of ``eclipse.backend._wgsl``.

The model is a list of GPU passes (a *program*), built once at construction by the functions of
``_encoders`` and ``_decoders``, as in ``eclipse.backend.cpu``. The passes read and write named
buffers of float32 rows, one row per point; the buffers are allocated on the first call and
grow when a larger batch comes.

How each architecture connects its blocks on the GPU is kept in two registries, ``_encoders``
and ``_decoders``, with the same keys as ``_architectures`` in ``_common.py`` and as the
registries of ``cpu.py``. An encoder or a decoder is a function ``f(model, src)``: it takes the
model and the name of its input buffer, declares the buffers it writes (``model._buffer``), and
returns its passes and the name of its output buffer. The output has ``embedding_size`` floats
per point for an encoder and ``input_size`` for a decoder. The embedding of a streamline is the
mean of the encoder output over its points. Add a pair when a release adds an architecture; a
release that only changes the layer sizes reuses an existing one.

Notes:
    MAX_GROUPS: maximum number of workgroups along one dimension of a dispatch
    DEFAULT_MAX_NODES: points processed in one pass by default
    _U32_LIMIT: the shaders index the buffers with u32

"""

import struct

import numpy as np

from ._common import (
    BLOCK,
    WORKGROUP_SIZE,
    Dense,
    _graph,
    _lengths,
    fold_weights,
    get_model_config,
    split_first,
)
from ._wgsl import _linear_source, _pair_source, _pool_source, pack

MAX_GROUPS = 65535
DEFAULT_MAX_NODES = 1 << 17
_U32_LIMIT = 2**32 - 1


# ----------------------------------------------------------------------------- devices

_ADAPTER_ORDER = {'DiscreteGPU': 0, 'IntegratedGPU': 1}


def _import_wgpu():
    """Import ``wgpu``, raising a clear ``ImportError`` when it is not installed."""
    try:
        import wgpu
    except ImportError:
        raise ImportError("wgpu is required to run the model on the GPU with the WebGPU backend. "
                          "Install it with pip install eclipse-py[wgpu]") from None
    return wgpu


def _rank_adapters(adapters):
    """Keep the hardware adapters and sort them, discrete GPUs first.

    Parameters
    ----------
    adapters : iterable
        Adapters with an ``info`` mapping, as given by ``wgpu.gpu.enumerate_adapters_sync()``.

    Returns
    -------
    list
        The adapters, without CPU (software) ones, and without the OpenGL ones when another
        backend lists any GPU: the same GPU is often listed again through OpenGL. Discrete GPUs
        come first, then integrated ones, then the others; the sort keeps the original order
        among equals.
    """
    adapters = [a for a in adapters if a.info.get('adapter_type') != 'CPU']
    native = [a for a in adapters if a.info.get('backend_type') != 'OpenGL']
    if native:
        adapters = native
    return sorted(adapters, key=lambda a: _ADAPTER_ORDER.get(a.info.get('adapter_type'), 2))


def _select_adapter(adapters, index):
    """Return ``adapters[index]``, with a clear error listing the GPUs when it does not exist.

    Parameters
    ----------
    adapters : list
        Ranked adapters, as returned by ``_rank_adapters``.
    index : int
        Index of the GPU. Negative indices are not accepted.

    Returns
    -------
    object
        The selected adapter.

    Raises
    ------
    ValueError
        If ``index`` is out of range.
    """
    if not 0 <= index < len(adapters):
        names = ', '.join(f'{i}: {a.info["device"]}' for i, a in enumerate(adapters)) or 'none'
        raise ValueError(f'GPU {index} not found. Available GPUs are {names}')
    return adapters[index]


def list_webgpu_adapters():
    """Hardware WebGPU adapters, discrete GPUs first. The index of an adapter in this
    list is the GPU index accepted by ``webgpu_device``."""
    wgpu = _import_wgpu()
    return _rank_adapters(wgpu.gpu.enumerate_adapters_sync())


def webgpu_device(index=None, *, allow_software=False):
    """Request a WebGPU device.

    Parameters
    ----------
    index : int, optional
        Index of the GPU in ``list_webgpu_adapters()``. By default the most powerful GPU.
    allow_software : bool, optional
        Whether to accept a software implementation running on the CPU, such as
        llvmpipe, when no GPU is found. Only useful for testing.

    Returns
    -------
    wgpu.GPUDevice
    """
    wgpu = _import_wgpu()
    if index is None:
        adapter = wgpu.gpu.request_adapter_sync(power_preference='high-performance')
        if adapter is not None and adapter.info.get('adapter_type') == 'CPU' and not allow_software:
            adapter = None
    else:
        adapter = _select_adapter(list_webgpu_adapters(), index)
    if adapter is None:
        raise RuntimeError('No WebGPU compatible GPU was found')
    limits = {name: adapter.limits[name]
              for name in ('max-storage-buffer-binding-size', 'max-buffer-size')}
    return adapter.request_device_sync(required_limits=limits)


# ----------------------------------------------------------------------------- batches

def _workgroups(threads):
    """Return the grid of workgroups ``(x, y)`` that covers ``threads`` threads.

    The shaders compute their index as ``(y * nx + x) * WORKGROUP_SIZE + lid`` and skip the
    threads past the end, so the grid may cover a few more. There is at least one workgroup, and
    ``x`` is at most ``MAX_GROUPS``, the limit of a dimension of a dispatch.
    """
    groups = max(1, -(-threads // WORKGROUP_SIZE))
    x = min(groups, MAX_GROUPS)
    return x, -(-groups // x)


def _batches(lengths, limit):
    """Split consecutive streamlines in batches of at most ``limit`` points.

    Parameters
    ----------
    lengths : array_like of int
        Number of points of each streamline, e.g. from ``_lengths``.
    limit : int
        Maximum number of points of a batch. A streamline longer than this gets a batch of its
        own.

    Yields
    ------
    start, end : int
        The batch is ``streamlines[start:end]``. The batches cover every streamline, in order;
        with no streamline, a single empty batch ``(0, 0)``.
    """
    n_lines = len(lengths)
    if n_lines == 0:
        yield 0, 0
        return
    cum = np.cumsum(np.asarray(lengths, dtype=np.int64))
    start = 0
    while start < n_lines:
        base = int(cum[start - 1]) if start else 0
        end = max(int(np.searchsorted(cum, base + limit, side="right")), start + 1)
        yield start, end
        start = end


def _node_limits(max_nodes, buffer_limit, widest):
    """Return the number of points of a batch, and the most the device can take at once.

    Parameters
    ----------
    max_nodes : int
        The number of points of a batch asked for.
    buffer_limit : int
        Size of the largest buffer the device can bind, in bytes.
    widest : int
        Floats per point of the widest buffer.

    Returns
    -------
    node_limit : int
        ``max_nodes``, lowered so that the widest buffer fits the device.
    hard_limit : int
        The most points the device can take: the widest buffer fits, and its last float has a
        ``u32`` index. A batch of more points (a single streamline longer than this) cannot run.
    """
    widest = max(widest, 1)
    hard_limit = max(1, min(buffer_limit // (4 * widest), _U32_LIMIT // widest))
    return max(1, min(max_nodes, hard_limit)), hard_limit


# ----------------------------------------------------------------------------- model

class ECLIPSEWgpu:
    """ECLIPSE in evaluation mode, on a WebGPU device.

    The weights are folded as in ``eclipse.backend.cpu.ECLIPSE`` and uploaded to the GPU once.
    The streamlines are processed in batches of at most ``max_nodes`` points, split on whole
    streamlines, so the GPU memory used does not depend on how many streamlines are passed.

    Parameters
    ----------
    state_dict : dict of str to np.ndarray
        Weights of the PyTorch model, e.g. ``load_checkpoint(path)["model"]``. It is not changed.
    which : str, optional
        The released checkpoint the weights come from, ``"latest"`` (default) or ``"custom"``,
        as in ``get_model_config``.
    config : dict, optional
        The architecture of custom weights, required with ``which="custom"``.
    device : wgpu.GPUDevice, optional
        The device to run on, see ``webgpu_device``. By default the most powerful GPU.
    max_nodes : int, optional
        Maximum number of points processed in one pass. It is lowered if the buffers would not
        fit the device.

    Raises
    ------
    KeyError, ValueError
        As ``eclipse.backend.cpu.ECLIPSE``. ``ValueError`` also if ``max_nodes`` is below 1.
    NotImplementedError
        If the architecture has no encoder or decoder in ``_encoders`` and ``_decoders``.
    ImportError
        If ``wgpu`` is not installed.
    RuntimeError
        If no device is given and no GPU is found.
    """

    def __init__(self, state_dict, which="latest", config=None, *, device=None,
                 max_nodes=DEFAULT_MAX_NODES):

        self.config = get_model_config(which, config)
        self.layers = fold_weights(state_dict, which, config)

        self.activation = self.config["activation"]
        self.aggr = "add" if self.config["aggr"] == "sum" else self.config["aggr"]
        self.input_size = self.config["input_size"]
        self.embedding_size = self.config["embedding_size"]

        architecture = self.config["architecture"]
        if architecture not in _encoders or architecture not in _decoders:
            raise NotImplementedError(
                f"The architecture {architecture!r} has no encoder or decoder on WebGPU"
            )
        if max_nodes < 1:
            raise ValueError(f"max_nodes must be at least 1, got {max_nodes}")

        self._wgpu = _import_wgpu()
        self.device = device if device is not None else webgpu_device()
        self.max_nodes = max_nodes

        self._pipelines = {}
        self._constants = {}
        self._widths = {"points": self.input_size}
        self._build(architecture)

        limits = self.device.limits
        buffer_limit = min(limits["max-storage-buffer-binding-size"], limits["max-buffer-size"])
        self._node_limit, self._hard_limit = _node_limits(
            max_nodes, buffer_limit, max(self._widths.values())
        )
        self._capacity = (0, 0)
        self._buffers = {}
        self._groups = {}
        self._released = False


    @property
    def on_gpu(self):
        """Always ``True``: this model runs on the GPU."""
        return True


    # ------------------------------------------------------------------------- program

    def _build(self, architecture):
        """Build the passes of ``embed`` and ``forward`` with the functions of the architecture.

        ``embed`` runs the encoder and the mean over each streamline, or only the encoder with
        ``per_point``.
        """
        encoder, nodes = _encoders[architecture](self, "points")
        decoder, output = _decoders[architecture](self, nodes)
        if self._widths[nodes] != self.embedding_size or self._widths[output] != self.input_size:
            raise ValueError(
                f"The encoder of {architecture!r} must give {self.embedding_size} features per "
                f"point and its decoder {self.input_size}, got {self._widths[nodes]} and "
                f"{self._widths[output]}"
            )
        pool = self._op(_pool_source(self.embedding_size), {1: nodes, 3: "pooled", 6: "offsets"},
                        threads=("lines", self.embedding_size))
        self._embed_program = (*encoder, pool)
        self._per_point_program = tuple(encoder)
        self._forward_program = (*encoder, *decoder)
        self._nodes = nodes
        self._output = output


    def _buffer(self, name, width):
        """Declare the buffer ``name``, of ``width`` floats per point, and return its name.

        Declaring it again with the same width is allowed; with another width it is not, because
        the passes already built use its width as the length of a row.
        """
        if self._widths.setdefault(name, width) != width:
            raise ValueError(
                f"The buffer {name!r} has {self._widths[name]} floats per point, not {width}"
            )
        return name


    def _scratch(self, name, width):
        """Declare a buffer for intermediate results, which grows to the widest use.

        Its rows are packed with the width of each use, so different passes may use different
        widths. Used for ``"ab"``, ``"edges0"``, ``"edges1"``, ``"nodes0"`` and ``"nodes1"``.
        """
        self._widths[name] = max(self._widths.get(name, 0), width)
        return name


    def _constant(self, name, data):
        """Upload ``data`` as float32 once, as the constant buffer ``name``, and return its name."""
        if name not in self._constants:
            usage = self._wgpu.BufferUsage.STORAGE | self._wgpu.BufferUsage.COPY_DST
            self._constants[name] = self.device.create_buffer_with_data(
                data=np.ascontiguousarray(data, dtype=np.float32).tobytes(), usage=usage
            )
        return name


    def _op(self, source, bindings, threads=("nodes", 1), z=1):
        """Return one pass: the shader ``source``, compiled once, and the buffers it binds.

        Parameters
        ----------
        source : str
            WGSL source, see ``eclipse.backend._wgsl``.
        bindings : dict of int to str
            Name of the buffer of each binding, except 0 (``params``), which every pass binds.
        threads : (str, int), optional
            ``("nodes", k)`` or ``("lines", k)``: ``k`` threads per point or per streamline.
        z : int, optional
            Workgroups along z, the blocks of output channels of ``_linear_source``.
        """
        pipeline = self._pipelines.get(source)
        if pipeline is None:
            module = self.device.create_shader_module(code=source)
            pipeline = self.device.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": "main"}
            )
            self._pipelines[source] = pipeline
        return {"pipeline": pipeline, "bindings": bindings, "threads": threads, "z": z}


    def _linear_op(self, weights, cin, cout, src, dst, in_mode, out_mode, *, activation,
                   in_stride=None, in_offset=0, out_stride=None, out_offset=0, prev=None):
        """Return the pass of one layer, see ``_linear_source`` for the modes and the strides.

        ``weights`` names the constant buffer of the layer (from ``pack``), and ``prev`` the scale
        and shift of the split layer, for ``in_mode="pair"``.
        """
        source = _linear_source(
            cin, cout, activation=activation, in_mode=in_mode, out_mode=out_mode, aggr=self.aggr,
            in_stride=in_stride, in_offset=in_offset, out_stride=out_stride,
            out_offset=out_offset, pair_activation=self.activation,
        )
        bindings = {1: src, 2: weights, 3: dst}
        if in_mode == "pair" or out_mode == "aggr":
            bindings[4] = "nbr"
        if in_mode == "pair":
            bindings[5] = prev
        return self._op(source, bindings, z=-(-cout // BLOCK))


    def _mlp_ops(self, name, src, dst, *, in_offset=0, out_offset=0):
        """Return the passes of the MLP block ``name``, applied to each point.

        It reads the columns of ``src`` from ``in_offset`` and writes ``dst`` from
        ``out_offset``: both must be declared with ``_buffer``, and must be different buffers.
        """
        layers = self.layers[name]
        ops = []
        current, stride, offset = src, self._widths[src], in_offset
        for i, layer in enumerate(layers):
            cout, cin = layer.weight.shape
            last = i == len(layers) - 1
            out = dst if last else self._scratch(f"nodes{i % 2}", cout)
            ops.append(self._linear_op(
                self._constant(f"{name}.{i}", pack(layer)), cin, cout, current, out,
                "node", "node", activation=self.activation, in_stride=stride, in_offset=offset,
                out_stride=self._widths[dst] if last else cout,
                out_offset=out_offset if last else 0,
            ))
            current, stride, offset = out, cout, 0
        return ops


    def _edgeconv_ops(self, name, src, dst, *, in_offset=0, out_offset=0):
        """Return the passes of the EdgeConv block ``name``, see ``cpu.ECLIPSE._edgeconv``.

        The first layer is split (``split_first``) and computed once per point into ``"ab"``;
        the next pass adds the part of each neighbour. The other layers compute the two edges
        of each point, in ``"edges0"`` and ``"edges1"``, and the last one aggregates them.

        It reads the columns of ``src`` from ``in_offset`` and writes ``dst`` from
        ``out_offset``: both must be declared with ``_buffer``. They may be the same buffer, as
        long as the columns do not overlap: no pass reads ``src`` and writes ``dst``.
        """
        layers = self.layers[name]
        first = layers[0]
        cout, cin = first.weight.shape[0], first.weight.shape[1] // 2
        w_self, w_nbr = split_first(first)
        zeros = np.zeros(cout, np.float32)
        split = self._constant(f"{name}.split", pack(Dense(
            np.concatenate([w_self, w_nbr]), np.concatenate([first.bias, zeros]),
            np.ones(2 * cout, np.float32), np.zeros(2 * cout, np.float32),
        )))
        prev = self._constant(f"{name}.prev", np.concatenate([first.scale, first.shift]))
        ab = self._scratch("ab", 2 * cout)

        ops = [self._linear_op(split, cin, 2 * cout, src, ab, "node", "node", activation=None,
                               in_stride=self._widths[src], in_offset=in_offset,
                               out_stride=2 * cout)]
        if len(layers) == 1:
            source = _pair_source(cout, activation=self.activation, aggr=self.aggr,
                                  out_stride=self._widths[dst], out_offset=out_offset)
            ops.append(self._op(source, {1: ab, 3: dst, 4: "nbr", 5: prev}))
            return ops

        current = ab
        for i, layer in enumerate(layers[1:], start=1):
            layer_cout, layer_cin = layer.weight.shape
            last = i == len(layers) - 1
            out = dst if last else self._scratch(f"edges{i % 2}", 2 * layer_cout)
            ops.append(self._linear_op(
                self._constant(f"{name}.{i}", pack(layer)), layer_cin, layer_cout, current, out,
                "pair" if i == 1 else "edge", "aggr" if last else "edge",
                activation=self.activation,
                out_stride=self._widths[dst] if last else None,
                out_offset=out_offset if last else 0, prev=prev,
            ))
            current = out
        return ops


    # ------------------------------------------------------------------------- run

    def _ensure_capacity(self, n_nodes, n_lines):
        """Make the buffers hold ``n_nodes`` points and ``n_lines`` streamlines, growing them."""
        if n_nodes <= self._capacity[0] and n_lines <= self._capacity[1]:
            return
        for buffer in self._buffers.values():
            buffer.destroy()
        n_nodes = max(n_nodes, self._capacity[0])
        n_lines = max(n_lines, self._capacity[1])
        usage = self._wgpu.BufferUsage
        storage = usage.STORAGE | usage.COPY_DST | usage.COPY_SRC
        sizes = {name: 4 * width * n_nodes for name, width in self._widths.items()}
        sizes["nbr"] = 4 * n_nodes
        sizes["offsets"] = 4 * (n_lines + 1)
        sizes["pooled"] = 4 * self.embedding_size * n_lines
        self._buffers = {name: self.device.create_buffer(size=max(size, 16), usage=storage)
                         for name, size in sizes.items()}
        self._buffers["params"] = self.device.create_buffer(
            size=16, usage=usage.UNIFORM | usage.COPY_DST
        )
        self._groups = {}
        self._capacity = (n_nodes, n_lines)


    def _bind_group(self, op):
        """Return the bind group of a pass, created once for the current buffers."""
        key = id(op)
        if key not in self._groups:
            entries = [{"binding": 0, "resource": {"buffer": self._buffers["params"]}}]
            for binding, name in sorted(op["bindings"].items()):
                buffer = self._constants[name] if name in self._constants else self._buffers[name]
                entries.append({"binding": binding, "resource": {"buffer": buffer}})
            self._groups[key] = self.device.create_bind_group(
                layout=op["pipeline"].get_bind_group_layout(0), entries=entries
            )
        return self._groups[key]


    def _run(self, streamlines, program, output):
        """Run ``program`` on the streamlines, batch by batch, and read the buffer ``output``.

        Returns its rows, concatenated in order: one per streamline for ``"pooled"``, and one per
        point for the other buffers.
        """
        if self._released:
            raise RuntimeError("The GPU buffers of this model were freed by release(): "
                               "create a new model to run it again")
        per_line = output == "pooled"
        width = self.embedding_size if per_line else self._widths[output]
        lengths = _lengths(streamlines)
        results = []
        for start, end in _batches(lengths, self._node_limit):
            points, flags, offsets = _graph(streamlines, start, end)
            n_nodes, n_lines = len(points), end - start
            if n_nodes > self._hard_limit:
                raise ValueError(
                    f"Streamline {start} has {n_nodes} points, more than the {self._hard_limit} "
                    "the device can process at once"
                )
            if n_nodes == 0:
                results.append(np.zeros((n_lines if per_line else 0, width), np.float32))
                continue
            self._ensure_capacity(n_nodes, n_lines)
            queue = self.device.queue
            queue.write_buffer(self._buffers["params"], 0,
                               struct.pack("IIII", n_nodes, n_lines, 0, 0))
            queue.write_buffer(self._buffers["points"], 0, points)
            queue.write_buffer(self._buffers["nbr"], 0, flags)
            queue.write_buffer(self._buffers["offsets"], 0, offsets.astype(np.uint32))

            encoder = self.device.create_command_encoder()
            compute = encoder.begin_compute_pass()
            for op in program:
                unit, multiple = op["threads"]
                x, y = _workgroups((n_nodes if unit == "nodes" else n_lines) * multiple)
                compute.set_pipeline(op["pipeline"])
                compute.set_bind_group(0, self._bind_group(op))
                compute.dispatch_workgroups(x, y, op["z"])
            compute.end()
            queue.submit([encoder.finish()])

            rows = n_lines if per_line else n_nodes
            data = queue.read_buffer(self._buffers[output], 0, 4 * width * rows)
            results.append(np.frombuffer(data, np.float32).reshape(rows, width).copy())
        return np.concatenate(results, axis=0)


    def embed(self, streamlines, per_point=False):
        """Embed each streamline, as ``eclipse.backend.cpu.ECLIPSE.embed``.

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
        if per_point:
            return self._run(streamlines, self._per_point_program, self._nodes)
        return self._run(streamlines, self._embed_program, "pooled")


    def forward(self, streamlines):
        """Reconstruct the points of the streamlines, as ``eclipse.backend.cpu.ECLIPSE.forward``.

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
        return self._run(streamlines, self._forward_program, self._output)


    __call__ = forward


    def release(self):
        """Free the GPU buffers now, instead of when the model is garbage collected.

        The model cannot run afterwards: ``embed`` and ``forward`` raise ``RuntimeError``.
        """
        for buffer in [*self._buffers.values(), *self._constants.values()]:
            buffer.destroy()
        self._buffers, self._constants, self._groups = {}, {}, {}
        self._capacity = (0, 0)
        self._released = True


def _encode_icpr_2026(model, src):
    """Passes of the ICPR 2026 encoder: lin1 takes conv1 and conv2 side by side in "latent"."""
    x1 = model.layers["conv1"][-1].weight.shape[0]
    latent = model._buffer("latent", x1 + model.layers["conv2"][-1].weight.shape[0])
    emb = model._buffer("emb", model.embedding_size)
    ops = model._edgeconv_ops("conv1", src, latent)
    ops += model._edgeconv_ops("conv2", latent, latent, out_offset=x1)
    ops += model._mlp_ops("lin1", latent, emb)
    return ops, emb


def _decode_icpr_2026(model, src):
    """Passes of the ICPR 2026 decoder, from the per-point embeddings in ``src``."""
    rev = model._buffer("rev", model.layers["lin2"][-1].weight.shape[0])
    x3 = model._buffer("x3", model.layers["conv3"][-1].weight.shape[0])
    rec = model._buffer("rec", model.input_size)
    ops = model._mlp_ops("lin2", src, rev)
    ops += model._edgeconv_ops("conv3", rev, x3)
    ops += model._edgeconv_ops("conv4", x3, rec)
    return ops, rec


_encoders = {
    "icpr_2026": _encode_icpr_2026,
}
_decoders = {
    "icpr_2026": _decode_icpr_2026,
}
