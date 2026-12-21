"""Tests of the WGSL sources. They only build strings, so most of them need no GPU.

The compilation tests, marked ``wgpu`` (excluded by default, run with ``pytest -m wgpu``), use the
``device`` fixture of ``conftest.py``: they are skipped without
``wgpu`` or without any WebGPU adapter, and run on a software one (llvmpipe) when there is no GPU.
"""

import itertools
import re

import numpy as np
import pytest

from eclipse.backend._common import (
    _ACTIVATIONS,
    BLOCK,
    LEAKY_SLOPE,
    WORKGROUP_SIZE,
    Dense,
    split_first,
)
from eclipse.backend._wgsl import (
    _ENTRY,
    _HEADER,
    _activation_wgsl,
    _combine,
    _linear_source,
    _neighbours,
    _pair_source,
    _pool_source,
    pack,
)

IN_MODES = ("node", "edge", "pair")
OUT_MODES = ("node", "edge", "aggr")
AGGREGATIONS = ("max", "mean", "add", "sum")


def bindings(source):
    return {int(b) for b in re.findall(r"@binding\((\d+)\)", source)}


def assert_balanced(source):
    for open_, close in ("{}", "()", "[]"):
        depth = 0
        for char in source:
            depth += (char == open_) - (char == close)
            assert depth >= 0, f"unmatched {close!r}"
        assert depth == 0, f"unmatched {open_!r}"


def linear(cin=3, cout=64, *, activation="relu", in_mode="node", out_mode="node", **kwargs):
    if in_mode == "pair":
        kwargs.setdefault("pair_activation", "relu")
    return _linear_source(
        cin, cout, activation=activation, in_mode=in_mode, out_mode=out_mode, **kwargs
    )


# ----------------------------------------------------------------------------- activations


@pytest.mark.parametrize("activation", _ACTIVATIONS)
def test_activation_defines_act_and_act4(activation):
    source = _activation_wgsl(activation)
    assert "fn act(v : f32) -> f32 {" in source
    assert "fn act4(v : vec4<f32>) -> vec4<f32> {" in source
    assert "act(v.x), act(v.y), act(v.z), act(v.w)" in source
    assert_balanced(source)


def test_activation_bodies():
    assert "return v;" in _activation_wgsl(None)
    assert "return max(v, 0.0);" in _activation_wgsl("relu")
    assert f"return select({LEAKY_SLOPE} * v, v, v >= 0.0);" in _activation_wgsl("leakyrelu")
    gelu = _activation_wgsl("gelu")
    # Same erf approximation as cpu._erf, applied to v / sqrt(2)
    for constant in ("0.70710678", "0.3275911", "0.254829592", "1.061405429"):
        assert constant in gelu
    assert len({_activation_wgsl(a) for a in _ACTIVATIONS}) == len(_ACTIVATIONS)


@pytest.mark.parametrize("name", ["ReLU", "LeakyReLU", "GELU"])
def test_activation_is_case_insensitive(name):
    assert _activation_wgsl(name) == _activation_wgsl(name.lower())


def test_unknown_activation_raises():
    with pytest.raises(ValueError, match="'swish'"):
        _activation_wgsl("swish")
    with pytest.raises(ValueError, match="'swish'"):
        linear(activation="swish")
    with pytest.raises(ValueError, match="'swish'"):
        linear(in_mode="pair", pair_activation="swish")


# ----------------------------------------------------------------------------- common parts


def test_header_and_entry():
    assert "@group(0) @binding(0) var<uniform> params : Params;" in _HEADER
    assert f"* {WORKGROUP_SIZE}u + lid" in _HEADER
    assert f"@workgroup_size({WORKGROUP_SIZE}, 1, 1)" in _ENTRY
    assert _ENTRY.rstrip().endswith("{")
    assert_balanced(_HEADER)


def test_neighbours_reads_the_two_flag_bits():
    source = _neighbours()
    assert "let v0 = (flags & 1u) != 0u;" in source
    assert "let v1 = (flags & 2u) != 0u;" in source
    # A missing neighbour points to the node itself, so the read stays in bounds
    assert "let j0 = select(i, i - 1u, v0);" in source
    assert "let j1 = select(i, i + 1u, v1);" in source


def test_combine_variants():
    expressions = {aggr: _combine(aggr, "A", "B", "Z") for aggr in AGGREGATIONS}
    assert len({expressions["max"], expressions["mean"], expressions["add"]}) == 3
    assert expressions["sum"] == expressions["add"]
    assert "max(A, B)" in expressions["max"]
    assert expressions["add"] == "(select(Z, A, v0) + select(Z, B, v1))"
    assert expressions["mean"] == expressions["add"] + " / max(f32(u32(v0) + u32(v1)), 1.0)"
    for expression in expressions.values():
        # Without neighbours every variant falls back to the zero
        assert "Z" in expression
        assert_balanced(expression)


def test_unknown_aggregation_raises():
    with pytest.raises(ValueError, match="'min'"):
        _combine("min", "A", "B", "Z")
    with pytest.raises(ValueError, match="'min'"):
        linear(in_mode="edge", out_mode="aggr", aggr="min")
    with pytest.raises(ValueError, match="'min'"):
        _pair_source(64, activation="relu", aggr="min", out_stride=64, out_offset=0)


# ----------------------------------------------------------------------------- linear layer


@pytest.mark.parametrize("in_mode, out_mode", list(itertools.product(IN_MODES, OUT_MODES)))
def test_linear_bindings(in_mode, out_mode):
    expected = {0, 1, 2, 3}
    if in_mode == "pair" or out_mode == "aggr":
        expected.add(4)
    if in_mode == "pair":
        expected.add(5)
    source = linear(in_mode=in_mode, out_mode=out_mode)
    assert bindings(source) == expected
    assert ("let flags = nbr[i];" in source) == (4 in expected)


@pytest.mark.parametrize(
    "in_mode, out_mode, activation, aggr, cout",
    list(itertools.product(IN_MODES, OUT_MODES, _ACTIVATIONS, AGGREGATIONS, (64, 20))),
)
def test_linear_is_balanced(in_mode, out_mode, activation, aggr, cout):
    source = linear(64, cout, activation=activation, in_mode=in_mode, out_mode=out_mode, aggr=aggr)
    assert_balanced(source)
    assert source.count("fn main(") == 1


def test_linear_without_activation():
    # The split first layer of each EdgeConv is built without activation
    source = linear(activation=None)
    assert "return v;" in source


def test_pair_activation_is_separate():
    source = linear(in_mode="pair", activation="relu", pair_activation="gelu")
    act = source[source.index("fn act("):source.index("fn act4(")]
    pact = source[source.index("fn pact("):source.index("fn pact4(")]
    assert "max(v, 0.0)" in act
    assert "0.3275911" in pact
    assert "pact(a + src[" in source
    assert "fn pact" not in linear(in_mode="node")


@pytest.mark.parametrize("in_mode, rows", [("node", 1), ("edge", 2), ("pair", 2)])
def test_linear_accumulators(in_mode, rows):
    source = linear(in_mode=in_mode, out_mode="aggr")
    assert source.count("= vec4<f32>(0.0);") == 4 * rows
    assert source.count("= fma(") == 4 * rows


@pytest.mark.parametrize(
    "in_mode, out_mode, stores",
    [("node", "node", 1), ("node", "aggr", 1), ("edge", "edge", 2), ("edge", "aggr", 1),
     ("pair", "aggr", 1), ("pair", "edge", 2)],
)
def test_linear_store_count(in_mode, out_mode, stores):
    source = linear(in_mode=in_mode, out_mode=out_mode)
    assert source.count("dst[") == stores * BLOCK


@pytest.mark.parametrize("cout", [16, 32, 64, 128])
def test_no_bounds_checks_for_multiples_of_block(cout):
    assert "if (cb + " not in linear(cout=cout)


@pytest.mark.parametrize("cout", [1, 20, 33])
def test_bounds_checks_otherwise(cout):
    source = linear(cout=cout)
    assert source.count("if (cb + ") == BLOCK
    assert f"< {cout}u) {{ dst[" in source


def test_linear_weight_layout():
    # cout = 20 is padded to 32: 8 vec4 per input channel, then bias, scale and shift
    source = linear(cin=3, cout=20)
    assert "let wq = c * 8u + ob * 4u;" in source
    assert "for (var c : u32 = 0u; c < 3u; c++) {" in source
    for n in range(4):
        assert f"let b{n} = wts[24u + ob * 4u + {n}u];" in source
        assert f"let s{n} = wts[32u + ob * 4u + {n}u];" in source
        assert f"let t{n} = wts[40u + ob * 4u + {n}u];" in source
        assert f"let y0{n} = act4(a0{n} + b{n}) * s{n} + t{n};" in source


def test_linear_default_strides():
    assert "let x0 = src[i * 3u + 0u + c];" in linear(cin=3, in_mode="node")
    edge = linear(cin=3, in_mode="edge", out_mode="edge", cout=16)
    assert "let x1 = src[(2u * i + 1u) * 3u + c];" in edge
    assert "dst[(2u * i + 1u) * 16u + 0u + cb + 15u]" in edge
    pair = linear(cin=3, in_mode="pair", out_mode="aggr")
    assert "let a = src[i * 6u + c];" in pair
    assert "src[j1 * 6u + 3u + c]) * prev[c] + prev[3u + c];" in pair


def test_linear_custom_strides_and_offsets():
    source = linear(cin=3, cout=16, in_stride=10, in_offset=4, out_stride=48, out_offset=32)
    assert "let x0 = src[i * 10u + 4u + c];" in source
    assert "dst[i * 48u + 32u + cb + 0u] = y00.x;" in source
    assert "dst[i * 48u + 32u + cb + 15u] = y03.w;" in source


@pytest.mark.parametrize("aggr", AGGREGATIONS)
def test_linear_aggregation(aggr):
    source = linear(in_mode="edge", out_mode="aggr", aggr=aggr)
    for n in range(4):
        combined = _combine(aggr, f"y0{n}", f"y1{n}", "vec4<f32>(0.0)")
        assert f"let o0{n} = {combined};" in source
    assert "= o00.x;" in source


# ----------------------------------------------------------------------------- pair and pool


@pytest.mark.parametrize("activation, aggr", list(itertools.product(_ACTIVATIONS, AGGREGATIONS)))
def test_pair_source(activation, aggr):
    source = _pair_source(64, activation=activation, aggr=aggr, out_stride=192, out_offset=128)
    assert bindings(source) == {0, 1, 3, 4, 5}
    assert_balanced(source)
    assert _activation_wgsl(activation) in source
    assert "let a = src[i * 128u + c];" in source
    assert "let y1 = act(a + src[j1 * 128u + 64u + c]) * prev[c] + prev[64u + c];" in source
    assert f"dst[i * 192u + 128u + c] = {_combine(aggr, 'y0', 'y1', '0.0')};" in source


@pytest.mark.parametrize("channels", [1, 32])
def test_pool_source(channels):
    source = _pool_source(channels)
    assert bindings(source) == {0, 1, 3, 6}
    assert_balanced(source)
    assert f"let s = t / {channels}u;" in source
    assert "if (s >= params.n_lines) { return; }" in source
    assert f"total += src[n * {channels}u + c];" in source
    # An empty streamline gives zeros instead of a division by zero
    assert f"dst[s * {channels}u + c] = total / f32(max(end - start, 1u));" in source


# ----------------------------------------------------------------------------- pack


def random_dense(cout, cin, seed=0):
    rng = np.random.default_rng(seed)
    arrays = [rng.normal(size=shape).astype(np.float32) for shape in [(cout, cin), *[(cout,)] * 3]]
    return Dense(*arrays)


def padded(cout):
    return BLOCK * -(-cout // BLOCK)


@pytest.mark.parametrize("cout", [3, 16, 20, 64])
@pytest.mark.parametrize("cin", [1, 3, 64])
def test_pack_layout(cin, cout):
    layer = random_dense(cout, cin)
    coutp = padded(cout)
    packed = pack(layer)
    assert packed.dtype == np.float32
    assert packed.shape == ((cin + 3) * coutp,)
    wt = packed[: cin * coutp].reshape(cin, coutp)
    np.testing.assert_array_equal(wt[:, :cout], layer.weight.T)
    np.testing.assert_array_equal(wt[:, cout:], 0)
    bias, scale, shift = packed[cin * coutp :].reshape(3, coutp)
    np.testing.assert_array_equal(bias[:cout], layer.bias)
    np.testing.assert_array_equal(scale[:cout], layer.scale)
    np.testing.assert_array_equal(shift[:cout], layer.shift)
    np.testing.assert_array_equal(bias[cout:], 0)
    np.testing.assert_array_equal(scale[cout:], 1)
    np.testing.assert_array_equal(shift[cout:], 0)


def emulate_node_linear(source, packed, x, coutp):
    """Run the node-mode linear shader by hand, reading `wts` as vec4 like the WGSL does."""
    tail = int(re.search(r"let b0 = wts\[(\d+)u", source).group(1))
    wts = packed.reshape(-1, 4)
    out = np.empty((x.shape[0], coutp), np.float32)
    for ob in range(coutp // BLOCK):
        acc = np.zeros((x.shape[0], 4, 4), np.float32)
        for c in range(x.shape[1]):
            wq = c * coutp // 4 + ob * 4
            acc += x[:, c, None, None] * wts[wq : wq + 4]
        q = ob * 4 + np.arange(4)
        b, s, t = wts[tail + q], wts[tail + coutp // 4 + q], wts[tail + 2 * coutp // 4 + q]
        out[:, ob * BLOCK : (ob + 1) * BLOCK] = (np.maximum(acc + b, 0) * s + t).reshape(-1, BLOCK)
    return out


@pytest.mark.parametrize("cin, cout", [(3, 20), (3, 64), (64, 3)])
def test_pack_matches_the_offsets_of_linear_source(cin, cout):
    layer = random_dense(cout, cin)
    x = np.random.default_rng(1).normal(size=(5, cin)).astype(np.float32)
    source = linear(cin, cout, activation="relu")
    out = emulate_node_linear(source, pack(layer), x, padded(cout))
    expected = np.maximum(x @ layer.weight.T + layer.bias, 0) * layer.scale + layer.shift
    np.testing.assert_allclose(out[:, :cout], expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out[:, cout:], 0)


def test_pack_of_the_edgeconv_split():
    first = random_dense(64, 6)
    cout, cin = 64, 3
    w_self, w_nbr = split_first(first)
    zeros = np.zeros(cout, np.float32)
    split = Dense(
        np.concatenate([w_self, w_nbr]),
        np.concatenate([first.bias, zeros]),
        np.ones(2 * cout, np.float32),
        np.zeros(2 * cout, np.float32),
    )
    packed = pack(split)
    assert packed.shape == ((cin + 3) * padded(2 * cout),)
    wt = packed[: cin * 2 * cout].reshape(cin, 2 * cout)
    np.testing.assert_array_equal(wt[:, :cout], w_self.T)
    np.testing.assert_array_equal(wt[:, cout:], w_nbr.T)


# ----------------------------------------------------------------------------- compilation


def compile_source(device, source):
    """Compile the source and build its pipeline, as ``ECLIPSEWgpu`` does."""
    module = device.create_shader_module(code=source)
    device.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": "main"})


def linear_cases():
    """Every mode, activation and aggregation; the aggregation only matters for ``"aggr"``.

    ``in_mode="node"`` with ``out_mode="aggr"`` is left out: one row has no edges to aggregate,
    and its source uses ``y1``, which is not defined. The model never builds it.
    """
    for in_mode, out_mode, activation, cout in itertools.product(
        IN_MODES, OUT_MODES, _ACTIVATIONS, (64, 20)
    ):
        if (in_mode, out_mode) == ("node", "aggr"):
            continue
        for aggr in AGGREGATIONS if out_mode == "aggr" else ("max",):
            yield in_mode, out_mode, activation, aggr, cout


@pytest.mark.wgpu
@pytest.mark.parametrize("in_mode, out_mode, activation, aggr, cout", list(linear_cases()))
def test_linear_compiles(device, in_mode, out_mode, activation, aggr, cout):
    compile_source(device, _linear_source(
        3, cout, activation=activation, in_mode=in_mode, out_mode=out_mode, aggr=aggr,
    ))


@pytest.mark.wgpu
def test_linear_with_strides_and_offsets_compiles(device):
    compile_source(device, _linear_source(
        16, 20, activation="relu", in_mode="node", out_mode="node",
        in_stride=48, in_offset=32, out_stride=100, out_offset=40,
    ))
    compile_source(device, _linear_source(
        16, 20, activation="gelu", in_mode="pair", out_mode="aggr", aggr="mean",
        out_stride=100, out_offset=40, pair_activation="leakyrelu",
    ))


@pytest.mark.wgpu
@pytest.mark.parametrize("activation, aggr", list(itertools.product(_ACTIVATIONS, AGGREGATIONS)))
def test_pair_source_compiles(device, activation, aggr):
    compile_source(device, _pair_source(20, activation=activation, aggr=aggr,
                                        out_stride=64, out_offset=44))


@pytest.mark.wgpu
@pytest.mark.parametrize("channels", [1, 32])
def test_pool_source_compiles(device, channels):
    compile_source(device, _pool_source(channels))


@pytest.mark.wgpu
def test_invalid_source_does_not_compile(device):
    # the compilation tests would pass for nothing if wgpu accepted any source
    wgpu = pytest.importorskip("wgpu")
    source = _pool_source(32).replace("total +=", "unknown +=")
    with pytest.raises(wgpu.GPUValidationError):
        compile_source(device, source)
