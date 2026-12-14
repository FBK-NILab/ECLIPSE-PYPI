"""WGSL compute shaders of ECLIPSE, written as Python strings, for the WebGPU backend.

This module runs nothing on the GPU and does not import wgpu: it only writes the source of the
shaders and lays out their weights. ``eclipse.backend.wgpu`` compiles them and runs them.

- ``_linear_source``: a linear layer, its activation and its folded BatchNorm, read from and
  written to nodes or edges. Every layer of the encoder and of the decoder is one of these.
- ``_pair_source``: an EdgeConv whose MLP has a single layer, from its split layer.
- ``_pool_source``: the mean of the node features of each streamline.
- ``pack``: the weights of a folded layer, laid out as the shaders read them.

Every shader starts with ``_HEADER`` and has the entry point ``_ENTRY``: one thread per node
(or per streamline and channel), in workgroups of ``WORKGROUP_SIZE`` threads, laid out on a
2D grid of workgroups so that large tractograms fit within the limits of a dispatch. All
shaders use the same bindings, so that one bind group layout fits them all:

=======  ===========  ==============  ==========================================
binding  name         type            content
=======  ===========  ==============  ==========================================
0        ``params``   uniform         ``n_nodes``, ``n_lines`` and two pads (u32)
1        ``src``      ``f32``         input features
2        ``wts``      ``vec4<f32>``   weights of the layer, from ``pack``
3        ``dst``      ``f32``         output features
4        ``nbr``      ``u32``         neighbour flags of each node (see below)
5        ``prev``     ``f32``         scale and shift of the split layer
6        ``offsets``  ``u32``         first node of each streamline, then the total
=======  ===========  ==============  ==========================================

The neighbour flags are those of ``eclipse.backend._common._graph``: bit 1 when the node has a
previous point on its streamline, bit 2 when it has a next one. The neighbours of node ``i``
are therefore ``i - 1`` and ``i + 1``, and the shaders need no edge index.

The first layer of an EdgeConv is applied once per point and not once per edge (see
``eclipse.backend._common.split_first``): a node layer computes ``[(wa - wb) x_i + b, wb x_i]``
for each point, and the next shader (``in_mode="pair"`` or ``_pair_source``) adds the part of
each neighbour.

Activations and aggregations are chosen by name, among ``_ACTIVATIONS`` and ``_AGGREGATIONS``;
any other name raises ``ValueError``.
"""

import numpy as np

from ._common import _ACTIVATIONS, _AGGREGATIONS, BLOCK, LEAKY_SLOPE, WORKGROUP_SIZE


def _activation_wgsl(activation):
    """Return the WGSL of the activation, as the functions ``act`` and ``act4``.

    Parameters
    ----------
    activation : str or None
        One of ``_ACTIVATIONS``, case insensitive. ``None`` is the identity.

    Returns
    -------
    str
        The WGSL of ``act`` (on a f32) and of ``act4`` (on a vec4<f32>).

    Raises
    ------
    ValueError
        If the activation is not available.
    """
    if activation is None:
        return _activation_functions('return v;')
    activation = activation.lower()

    if activation == 'relu':
        body = 'return max(v, 0.0);'
    elif activation == 'leakyrelu':
        body = f'return select({LEAKY_SLOPE} * v, v, v >= 0.0);'
    elif activation == 'gelu':
        body = (
            'let x = v * 0.70710678;\n'
            '  let a = abs(x);\n'
            '  let t = 1.0 / (1.0 + 0.3275911 * a);\n'
            '  let p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));\n'
            '  let e = sign(x) * (1.0 - p * exp(-a * a));\n'
            '  return 0.5 * v * (1.0 + e);'
        )
    else:
        raise ValueError(
            f"The provided activation {activation!r} is not available. "
            f"Please choose among {_ACTIVATIONS}"
        )
    return _activation_functions(body)


def _activation_functions(body):
    """Return the WGSL of ``act``, with the given body, and of ``act4``, its version on vec4."""
    return (
        f'fn act(v : f32) -> f32 {{\n  {body}\n}}\n'
        'fn act4(v : vec4<f32>) -> vec4<f32> {\n'
        '  return vec4<f32>(act(v.x), act(v.y), act(v.z), act(v.w));\n'
        '}\n'
    )


# ----------------------------------------------------------------------------- shaders

# Uniform parameters and index of the thread, shared by every shader. The workgroups are laid out
# on a 2D grid (x, y), and z is the block of output channels of `_linear_source`.
_HEADER = f"""
struct Params {{ n_nodes : u32, n_lines : u32, pad0 : u32, pad1 : u32 }};
@group(0) @binding(0) var<uniform> params : Params;
fn thread_index(wid : vec3<u32>, nwg : vec3<u32>, lid : u32) -> u32 {{
  return (wid.y * nwg.x + wid.x) * {WORKGROUP_SIZE}u + lid;
}}
"""

# Entry point of every shader: `wid` is the workgroup, `nwg` the size of the grid and `lid` the
# thread within its workgroup.
_ENTRY = (
    f'@compute @workgroup_size({WORKGROUP_SIZE}, 1, 1)\n'
    'fn main(@builtin(workgroup_id) wid : vec3<u32>,\n'
    '        @builtin(num_workgroups) nwg : vec3<u32>,\n'
    '        @builtin(local_invocation_index) lid : u32) {\n'
)


def _neighbours():
    """Return the WGSL computing the two neighbours of node ``i`` and whether they exist.

    ``v0`` and ``v1`` tell whether node ``i`` has a previous and a next point. ``j0`` and ``j1``
    are their indices, or ``i`` itself when they do not exist, so that reading them is always
    in bounds.
    """
    return (
        '  let flags = nbr[i];\n'
        '  let v0 = (flags & 1u) != 0u;\n'
        '  let v1 = (flags & 2u) != 0u;\n'
        '  let j0 = select(i, i - 1u, v0);\n'
        '  let j1 = select(i, i + 1u, v1);\n'
    )


def _combine(aggr, y0, y1, zero):
    """Return the WGSL expression aggregating the messages of the two neighbours of a node.

    Only the messages of the neighbours that exist (``v0`` and ``v1``, see ``_neighbours``) are
    aggregated. A node without neighbours (a streamline of one point) gets zeros, as in PyG.

    Parameters
    ----------
    aggr : str
        One of ``_AGGREGATIONS``.
    y0, y1 : str
        WGSL expressions of the messages from ``i - 1`` and from ``i + 1``.
    zero : str
        WGSL zero of the same type as the messages (``"0.0"`` or ``"vec4<f32>(0.0)"``).

    Returns
    -------
    str

    Raises
    ------
    ValueError
        If the aggregation is not available.
    """
    if aggr == 'max':
        return f'select(select({zero}, {y1}, v1), select({y0}, max({y0}, {y1}), v1), v0)'
    total = f'(select({zero}, {y0}, v0) + select({zero}, {y1}, v1))'
    if aggr == 'mean':
        return f'{total} / max(f32(u32(v0) + u32(v1)), 1.0)'
    if aggr in ('add', 'sum'):
        return total
    raise ValueError(
        f"The provided aggregation {aggr!r} is not available. "
        f"Please choose among {_AGGREGATIONS}"
    )


def _linear_source(cin, cout, *, activation, in_mode, out_mode, aggr='max',
                   in_stride=None, in_offset=0, out_stride=None, out_offset=0, pair_activation=None):
    """Return the WGSL of a linear layer, followed by its activation and its folded BatchNorm.

    The shader computes ``act(x @ weight.T + bias) * scale + shift``, with the weights of
    ``pack(layer)`` in ``wts``. One thread computes one node and one block of ``BLOCK`` output
    channels, the block given by workgroup z: dispatch ``ceil(cout / BLOCK)`` workgroups in z.

    The edges of node ``i`` are rows ``2i`` (towards ``i - 1``) and ``2i + 1`` (towards
    ``i + 1``).

    Parameters
    ----------
    cin, cout : int
        Input and output sizes of the layer.
    activation : str or None
        Activation of the layer, one of ``_ACTIVATIONS``.
    in_mode : {"node", "edge", "pair"}
        What the layer reads from ``src``:

        - ``"node"``: the row of node ``i``, at columns ``[in_offset, in_offset + cin)``.
        - ``"edge"``: the two edge rows of node ``i``, of ``cin`` channels each.
        - ``"pair"``: the two edges of node ``i``, computed from the output of a split first
          layer (rows of ``2 * cin`` channels, ``[(wa - wb) x_i + b, wb x_i]``), followed by
          its activation and its BatchNorm (scale and shift in ``prev``).
    out_mode : {"node", "edge", "aggr"}
        What the layer writes to ``dst``:

        - ``"node"``: the row of node ``i``, at columns ``[out_offset, out_offset + cout)``.
        - ``"edge"``: the two edge rows of node ``i``, of ``cout`` channels each.
        - ``"aggr"``: the aggregation of the two edges, as the row of node ``i``.
    aggr : str, default "max"
        Aggregation of the edges, one of ``_AGGREGATIONS``. Used only when ``out_mode="aggr"``.
    in_stride : int, optional
        Length of a row of ``src``. Defaults to ``2 * cin`` for ``"pair"``, ``cin`` otherwise.
    in_offset : int, default 0
        First column read, for ``in_mode="node"``.
    out_stride : int, optional
        Length of a row of ``dst``. Defaults to ``cout``.
    out_offset : int, default 0
        First column written, so that a block can write into the concatenated features.
    pair_activation : str or None, optional
        Activation of the split layer, for ``in_mode="pair"``. Defaults to ``activation``.

    Returns
    -------
    str

    Raises
    ------
    ValueError
        If the activation or the aggregation is not available.
    """
    if pair_activation is None:
        pair_activation = activation

    rows = 1 if in_mode == 'node' else 2
    coutp = BLOCK * -(-cout // BLOCK)
    tail = cin * coutp // 4  # bias, scale and shift follow the weights
    in_stride = in_stride if in_stride is not None else (2 * cin if in_mode == 'pair' else cin)
    out_stride = out_stride if out_stride is not None else cout
    needs_nbr = in_mode == 'pair' or out_mode == 'aggr'

    lines = [_HEADER, _activation_wgsl(activation)]
    if in_mode == 'pair':
        lines.append(_activation_wgsl(pair_activation).replace('fn act', 'fn pact'))
    lines += [
        '@group(0) @binding(1) var<storage, read> src : array<f32>;',
        '@group(0) @binding(2) var<storage, read> wts : array<vec4<f32>>;',
        '@group(0) @binding(3) var<storage, read_write> dst : array<f32>;',
    ]
    if needs_nbr:
        lines.append('@group(0) @binding(4) var<storage, read> nbr : array<u32>;')
    if in_mode == 'pair':
        lines.append('@group(0) @binding(5) var<storage, read> prev : array<f32>;')
    lines += [
        _ENTRY,
        '  let i = thread_index(wid, nwg, lid);',
        '  if (i >= params.n_nodes) { return; }',
        '  let ob = wid.z;',
    ]
    if needs_nbr:
        lines.append(_neighbours())
    lines += [f'  var a{r}{n} = vec4<f32>(0.0);' for r in range(rows) for n in range(4)]
    lines.append(f'  for (var c : u32 = 0u; c < {cin}u; c++) {{')
    if in_mode == 'node':
        lines.append(f'    let x0 = src[i * {in_stride}u + {in_offset}u + c];')
    elif in_mode == 'edge':
        lines += [f'    let x{r} = src[(2u * i + {r}u) * {in_stride}u + c];' for r in range(rows)]
    else:
        lines.append(f'    let a = src[i * {in_stride}u + c];')
        lines += [
            f'    let x{r} = pact(a + src[j{r} * {in_stride}u + {cin}u + c]) * prev[c] + prev[{cin}u + c];'
            for r in range(rows)
        ]
    lines.append(f'    let wq = c * {coutp // 4}u + ob * 4u;')
    lines += [f'    let w{n} = wts[wq + {n}u];' for n in range(4)]
    lines += [f'    a{r}{n} = fma(w{n}, vec4<f32>(x{r}), a{r}{n});' for r in range(rows) for n in range(4)]
    lines.append('  }')
    for n in range(4):
        q = f'ob * 4u + {n}u'
        lines.append(f'  let b{n} = wts[{tail}u + {q}];')
        lines.append(f'  let s{n} = wts[{tail + coutp // 4}u + {q}];')
        lines.append(f'  let t{n} = wts[{tail + 2 * coutp // 4}u + {q}];')
        lines += [f'  let y{r}{n} = act4(a{r}{n} + b{n}) * s{n} + t{n};' for r in range(rows)]

    if out_mode == 'aggr':
        lines += [f'  let o0{n} = {_combine(aggr, f"y0{n}", f"y1{n}", "vec4<f32>(0.0)")};' for n in range(4)]
        stores = [('o0', f'i * {out_stride}u + {out_offset}u')]
    elif out_mode == 'edge':
        stores = [(f'y{r}', f'(2u * i + {r}u) * {out_stride}u + {out_offset}u') for r in range(rows)]
    else:
        stores = [('y0', f'i * {out_stride}u + {out_offset}u')]
    lines.append(f'  let cb = ob * {BLOCK}u;')
    for name, base in stores:
        for n in range(4):
            for k, comp in enumerate('xyzw'):
                store = f'dst[{base} + cb + {4 * n + k}u] = {name}{n}.{comp};'
                if cout % BLOCK:
                    store = f'if (cb + {4 * n + k}u < {cout}u) {{ {store} }}'
                lines.append('  ' + store)
    lines.append('}')
    return '\n'.join(lines)


def _pair_source(channels, *, activation, aggr, out_stride, out_offset):
    """Return the WGSL of an EdgeConv whose MLP has a single layer, from its split layer.

    ``src`` holds the output of the split layer, rows of ``2 * channels`` channels
    (``[(wa - wb) x_i + b, wb x_i]``). The shader adds the part of each neighbour, applies the
    activation and the BatchNorm (scale and shift in ``prev``), and aggregates the two edges.
    One thread computes all the channels of one node.

    Parameters
    ----------
    channels : int
        Output size of the EdgeConv.
    activation : str or None
        Activation of the layer, one of ``_ACTIVATIONS``.
    aggr : str
        Aggregation of the edges, one of ``_AGGREGATIONS``.
    out_stride, out_offset : int
        Length of a row of ``dst`` and first column written.

    Returns
    -------
    str

    Raises
    ------
    ValueError
        If the activation or the aggregation is not available.
    """
    stride = 2 * channels
    return '\n'.join([
        _HEADER,
        _activation_wgsl(activation),
        '@group(0) @binding(1) var<storage, read> src : array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> dst : array<f32>;',
        '@group(0) @binding(4) var<storage, read> nbr : array<u32>;',
        '@group(0) @binding(5) var<storage, read> prev : array<f32>;',
        _ENTRY,
        '  let i = thread_index(wid, nwg, lid);',
        '  if (i >= params.n_nodes) { return; }',
        _neighbours(),
        f'  for (var c : u32 = 0u; c < {channels}u; c++) {{',
        f'    let a = src[i * {stride}u + c];',
        f'    let y0 = act(a + src[j0 * {stride}u + {channels}u + c]) * prev[c] + prev[{channels}u + c];',
        f'    let y1 = act(a + src[j1 * {stride}u + {channels}u + c]) * prev[c] + prev[{channels}u + c];',
        f'    dst[i * {out_stride}u + {out_offset}u + c] = {_combine(aggr, "y0", "y1", "0.0")};',
        '  }',
        '}',
    ])


def _pool_source(channels):
    """Return the WGSL of the mean of the node features of each streamline.

    One thread computes one streamline and one channel: dispatch enough workgroups for
    ``n_lines * channels`` threads. The nodes of streamline ``s`` are rows
    ``offsets[s]`` to ``offsets[s + 1]`` of ``src``. A streamline without points gets zeros.

    Parameters
    ----------
    channels : int
        Number of features of each node.

    Returns
    -------
    str
    """
    return '\n'.join([
        _HEADER,
        '@group(0) @binding(1) var<storage, read> src : array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> dst : array<f32>;',
        '@group(0) @binding(6) var<storage, read> offsets : array<u32>;',
        _ENTRY,
        '  let t = thread_index(wid, nwg, lid);',
        f'  let s = t / {channels}u;',
        f'  let c = t % {channels}u;',
        '  if (s >= params.n_lines) { return; }',
        '  let start = offsets[s];',
        '  let end = offsets[s + 1u];',
        '  var total : f32 = 0.0;',
        f'  for (var n : u32 = start; n < end; n++) {{ total += src[n * {channels}u + c]; }}',
        f'  dst[s * {channels}u + c] = total / f32(max(end - start, 1u));',
        '}',
    ])


# ----------------------------------------------------------------------------- weights


def pack(layer):
    """Lay out a folded layer as the `wts` buffer read by `_linear_source`.

    The output channels are padded to ``coutp``, the next multiple of ``BLOCK``, because each
    thread computes 16 of them. The buffer holds, one after the other:

    - the weight transposed, of shape (cin, coutp), the padding columns at zero;
    - the bias, the scale and the shift, each of length coutp, padded with zeros (scale with
      ones).

    Parameters
    ----------
    layer : Dense
        Weight of shape (cout, cin), and bias, scale and shift of length cout.

    Returns
    -------
    np.ndarray of shape ((cin + 3) * coutp,), float32
    """
    cout, cin = layer.weight.shape
    coutp = BLOCK * -(-cout // BLOCK)
    wt = np.zeros((cin, coutp), np.float32)
    wt[:, :cout] = layer.weight.T
    tail = np.zeros((3, coutp), np.float32)
    tail[0, :cout] = layer.bias
    tail[1, :cout] = layer.scale
    tail[1, cout:] = 1
    tail[2, :cout] = layer.shift
    return np.concatenate([wt.ravel(), tail.ravel()])
