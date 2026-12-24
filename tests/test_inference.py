import collections
import importlib.util
import logging
import pickle
import threading
import zipfile
from typing import ClassVar

import numpy as np
import pytest

from eclipse import fetcher
from eclipse.backend import _common
from eclipse.backend.cpu import ECLIPSE
from eclipse.backend.tests.conftest import build_state_dict
from eclipse.inference import (
    check_embedding_params,
    check_streamlines,
    embed,
    embed_streamlines,
    load_model,
    split_points,
)

HAVE_WGPU = importlib.util.find_spec("wgpu") is not None
HAVE_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "torch_geometric"))

# ---------------------------------------------------------------- helpers


class FakeModel:
    """Embeds streamline i as (x of its first point, number of points), and records the calls."""

    embedding_size = 2

    def __init__(self, on_gpu=False):
        self.on_gpu = on_gpu
        self.chunk_sizes = []
        self.threads = set()

    def embed(self, streamlines):
        self.chunk_sizes.append(len(streamlines))
        self.threads.add(threading.get_ident())
        return np.array([[line[0][0], len(line)] for line in streamlines], dtype=np.float32)


class FakePointModel(FakeModel):
    """With ``per_point``, embeds each point as (its x, number of points of its streamline)."""

    def embed(self, streamlines, per_point=False):
        embeddings = super().embed(streamlines)
        if not per_point:
            return embeddings
        return np.array([[p[0], len(line)] for line in streamlines for p in line], dtype=np.float32)


def make_streamlines(n, seed=0):
    """n streamlines of 2 to 9 points; the first point of streamline i has x = i."""
    rng = np.random.default_rng(seed)
    streamlines = []
    for i in range(n):
        line = rng.normal(size=(int(rng.integers(2, 10)), 3)).astype(np.float32)
        line[0, 0] = i
        streamlines.append(line)
    return streamlines


def expected_fake_embeddings(streamlines):
    return np.array([[i, len(line)] for i, line in enumerate(streamlines)], dtype=np.float32)


class _Global:
    """A global of the pickle (module.name) written without importing it."""

    def __init__(self, module, name):
        self.module = module
        self.name = name

    def __call__(self, *args):  # pickle requires the function of a reduce to be callable
        raise TypeError("only used to write a pickle")


class _Storage:
    def __init__(self, key, array):
        self.key = key
        self.array = array


_STORAGE_NAMES = {np.dtype(np.float32): "FloatStorage", np.dtype(np.int64): "LongStorage"}


class _TorchFormatPickler(pickle._Pickler):
    """Pickles NumPy arrays as torch.save pickles tensors, so torch is not needed."""

    dispatch: ClassVar[dict] = dict(pickle._Pickler.dispatch)

    def __init__(self, file):
        super().__init__(file, protocol=2)
        self.storages = {}

    def _save_global(self, obj):
        self.write(pickle.GLOBAL + f"{obj.module}\n{obj.name}\n".encode())

    dispatch[_Global] = _save_global

    def persistent_id(self, obj):
        if isinstance(obj, _Storage):
            storage_type = _Global("torch", _STORAGE_NAMES[obj.array.dtype])
            return ("storage", storage_type, obj.key, "cpu", obj.array.size)
        return None

    def reducer_override(self, obj):
        if isinstance(obj, (np.ndarray, np.generic)):
            array = np.array(obj, order="C")
            key = str(len(self.storages))
            self.storages[key] = array
            stride = tuple(s // array.itemsize for s in array.strides)
            rebuild = _Global("torch._utils", "_rebuild_tensor_v2")
            args = (_Storage(key, array), 0, array.shape, stride, False, collections.OrderedDict())
            return rebuild, args
        return NotImplemented


def write_checkpoint(path, obj):
    """Write obj, which may contain NumPy arrays, in the zip format of torch.save."""
    with zipfile.ZipFile(path, "w") as archive:
        with archive.open("archive/data.pkl", "w") as file:
            pickler = _TorchFormatPickler(file)
            pickler.dump(obj)
        archive.writestr("archive/byteorder", "little")
        for key, array in pickler.storages.items():
            little = array.astype(array.dtype.newbyteorder("<"))
            archive.writestr(f"archive/data/{key}", little.tobytes())


@pytest.fixture
def checkpoint(tmp_path):
    """Path of a checkpoint with random weights for the latest architecture, and the weights."""
    state_dict = build_state_dict()
    path = tmp_path / "model.pth.tar"
    write_checkpoint(path, {"epoch": 1, "model": state_dict})
    return path, state_dict


# ---------------------------------------------------------------- checks


@pytest.mark.parametrize("chunk_dim", [0, -1, 2.0, "10", None, True])
def test_invalid_chunk_dim(chunk_dim):
    with pytest.raises(ValueError, match="chunk_dim"):
        check_embedding_params(chunk_dim, None)


@pytest.mark.parametrize("workers", [0, -2, 1.5, "4", True])
def test_invalid_workers(workers):
    with pytest.raises(ValueError, match="workers"):
        check_embedding_params(10, workers)


@pytest.mark.parametrize("workers", [None, 1, 8])
def test_valid_params(workers):
    check_embedding_params(1, workers)


@pytest.mark.parametrize("bad", [np.zeros((4, 2)), np.zeros(3), np.zeros((2, 3, 3))])
def test_invalid_streamline_shape(bad):
    streamlines = [np.zeros((5, 3)), bad]
    with pytest.raises(ValueError, match="streamline 1"):
        check_streamlines(streamlines)


def test_valid_streamlines_as_arrays():
    from dipy.tracking.streamline import Streamlines

    check_streamlines(Streamlines(make_streamlines(5)))
    check_streamlines(np.zeros((4, 6, 3)))
    check_streamlines(np.zeros((0, 6, 3)))


@pytest.mark.parametrize("bad", [np.zeros((4, 6, 2)), np.zeros((4, 3))])
def test_invalid_streamline_arrays(bad):
    with pytest.raises(ValueError, match="streamline 0"):
        check_streamlines(bad)


def test_invalid_array_sequence():
    from nibabel.streamlines import ArraySequence

    with pytest.raises(ValueError, match="streamline 0"):
        check_streamlines(ArraySequence([np.zeros((5, 2)), np.zeros((3, 2))]))


@pytest.mark.parametrize("as_array", [False, True])
def test_embed_streamlines_and_arrays_agree(checkpoint, as_array):
    from dipy.tracking.streamline import Streamlines

    lines = [np.random.default_rng(i).normal(size=(6, 3)).astype(np.float32) for i in range(9)]
    data = np.stack(lines) if as_array else Streamlines(lines)
    model = load_model(checkpoint[0], backend="cpu")
    for per_point in (False, True):
        np.testing.assert_array_equal(
            embed_streamlines(model, data, chunk_dim=4, per_point=per_point),
            embed_streamlines(model, lines, chunk_dim=4, per_point=per_point),
        )


def test_valid_streamlines():
    check_streamlines(make_streamlines(5) + [[[0, 0, 0], [1, 1, 1]]])


def test_embed_streamlines_checks_params():
    with pytest.raises(ValueError, match="chunk_dim"):
        embed_streamlines(FakeModel(), make_streamlines(3), chunk_dim=0)


def test_embed_checks_before_loading(tmp_path):
    # the checkpoint does not exist: the arguments must be rejected before it is read
    missing = tmp_path / "missing.pth.tar"
    with pytest.raises(ValueError, match="workers"):
        embed(make_streamlines(2), checkpoint_path=missing, workers=0)
    with pytest.raises(ValueError, match="streamline 0"):
        embed([np.zeros((3, 2))], checkpoint_path=missing)
    with pytest.raises(ValueError, match="backend"):
        embed(make_streamlines(2), checkpoint_path=missing, backend="onnx")


# ---------------------------------------------------------------- embed_streamlines


@pytest.mark.parametrize("chunk_dim", [1, 2, 7, 100])
@pytest.mark.parametrize("workers", [None, 1, 4])
def test_result_independent_of_chunks_and_workers(chunk_dim, workers):
    streamlines = make_streamlines(13)
    model = FakeModel()
    result = embed_streamlines(model, streamlines, chunk_dim=chunk_dim, workers=workers)

    np.testing.assert_array_equal(result, expected_fake_embeddings(streamlines))
    assert sorted(model.chunk_sizes) == sorted(
        [chunk_dim] * (13 // chunk_dim) + ([13 % chunk_dim] if 13 % chunk_dim else [])
    )


def test_threads_used_on_cpu_with_workers():
    model = FakeModel(on_gpu=False)
    embed_streamlines(model, make_streamlines(20), chunk_dim=2, workers=4)
    assert threading.get_ident() not in model.threads


@pytest.mark.parametrize("workers", [None, 1, 4])
def test_no_threads_on_gpu(workers):
    model = FakeModel(on_gpu=True)
    streamlines = make_streamlines(20)
    result = embed_streamlines(model, streamlines, chunk_dim=2, workers=workers)
    assert model.threads == {threading.get_ident()}
    np.testing.assert_array_equal(result, expected_fake_embeddings(streamlines))


@pytest.mark.parametrize("workers", [None, 3])
def test_verbose_progress_bar(workers, capsys):
    streamlines = make_streamlines(6)
    result = embed_streamlines(FakeModel(), streamlines, chunk_dim=2, verbose=True, workers=workers)
    np.testing.assert_array_equal(result, expected_fake_embeddings(streamlines))
    assert "Embedding data chunks" in capsys.readouterr().err


def test_empty_input():
    model = FakeModel()
    result = embed_streamlines(model, [], workers=4)
    assert result.shape == (0, FakeModel.embedding_size)
    assert result.dtype == np.float32
    assert model.chunk_sizes == []


@pytest.mark.parametrize("chunk_dim", [1, 4, 100])
@pytest.mark.parametrize("workers", [None, 4])
@pytest.mark.parametrize("on_gpu", [False, True])
def test_per_point_independent_of_chunks_and_workers(chunk_dim, workers, on_gpu):
    streamlines = make_streamlines(13)
    result = embed_streamlines(FakePointModel(on_gpu), streamlines, chunk_dim=chunk_dim,
                               workers=workers, per_point=True)
    expected = np.array([[p[0], len(line)] for line in streamlines for p in line], np.float32)
    np.testing.assert_array_equal(result, expected)


def test_per_point_is_off_by_default():
    streamlines = make_streamlines(5)
    result = embed_streamlines(FakePointModel(), streamlines)
    np.testing.assert_array_equal(result, expected_fake_embeddings(streamlines))


def test_per_point_empty_input():
    assert embed_streamlines(FakePointModel(), [], per_point=True).shape == (0, 2)


@pytest.mark.parametrize("lengths", [[], [3], [2, 0, 4, 1], [0, 0]])
def test_split_points(lengths):
    values = np.arange(2 * sum(lengths)).reshape(-1, 2)
    parts = split_points(values, [np.zeros((n, 3)) for n in lengths])
    assert [len(part) for part in parts] == lengths
    np.testing.assert_array_equal(np.concatenate([values[:0], *parts]), values)


# ---------------------------------------------------------------- load_model


def test_latest_is_the_same_in_fetcher_and_common():
    assert fetcher.LATEST == _common.LATEST
    assert set(fetcher._released_checkpoints) == set(_common._released_configs)


def test_load_model_unknown_backend(checkpoint):
    with pytest.raises(ValueError, match="Unknown backend"):
        load_model(checkpoint[0], backend="onnx")


@pytest.mark.parametrize("which", ["custom", "CUSTOM"])
def test_load_model_custom_needs_a_path(which):
    with pytest.raises(ValueError, match="fetch_custom_weights"):
        load_model(which=which)


def test_load_model_unknown_which_without_path():
    with pytest.raises(ValueError, match="checkpoints available"):
        load_model(which="unknown")


def test_load_model_not_a_checkpoint(tmp_path):
    path = tmp_path / "model.pth.tar"
    path.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="not a zip checkpoint"):
        load_model(path)


@pytest.mark.skipif(HAVE_TORCH, reason="torch and torch_geometric are installed")
def test_load_model_torch_without_torch_raises(checkpoint):
    with pytest.raises(ImportError, match=r"eclipsepy\[torch\]"):
        load_model(checkpoint[0], backend="torch")


@pytest.mark.torch
@pytest.mark.parametrize("gpu", [None, 0])
def test_load_model_torch(checkpoint, gpu):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from eclipse.backend.torch import ECLIPSETorch

    if gpu is not None and not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    path, state_dict = checkpoint
    model = load_model(path, backend="torch", gpu=gpu)
    assert isinstance(model, ECLIPSETorch)
    assert model.on_gpu == (gpu is not None)
    streamlines = [np.random.default_rng(0).normal(size=(n, 3)).astype(np.float32) for n in (5, 0, 40)]
    np.testing.assert_allclose(model.embed(streamlines), ECLIPSE(state_dict).embed(streamlines),
                               atol=1e-4)


@pytest.mark.skipif(HAVE_WGPU, reason="wgpu is installed")
def test_load_model_gpu_without_wgpu_raises(checkpoint):
    with pytest.raises(ImportError, match=r"eclipsepy\[wgpu\]"):
        load_model(checkpoint[0], gpu=0, backend="webgpu")


@pytest.mark.wgpu
def test_load_model_on_the_gpu(checkpoint):
    pytest.importorskip("wgpu")
    from eclipse.backend.wgpu import ECLIPSEWgpu, list_webgpu_adapters

    if not list_webgpu_adapters():
        pytest.skip("no WebGPU compatible GPU")
    path, state_dict = checkpoint
    model = load_model(path, gpu=0, backend="webgpu")
    assert isinstance(model, ECLIPSEWgpu) and model.on_gpu
    streamlines = [np.random.default_rng(0).normal(size=(n, 3)).astype(np.float32) for n in (5, 0, 40)]
    np.testing.assert_allclose(model.embed(streamlines), ECLIPSE(state_dict).embed(streamlines),
                               atol=1e-4)


def test_load_model_cpu_backend_with_gpu_raises(checkpoint):
    with pytest.raises(ValueError, match="'cpu' backend"):
        load_model(checkpoint[0], backend="cpu", gpu=0)


def test_load_model_wrong_architecture(tmp_path):
    path = tmp_path / "model.pth.tar"
    write_checkpoint(path, {"model": {"unrelated.weight": np.zeros((2, 2), np.float32)}})
    with pytest.raises(KeyError):
        load_model(path)


def test_load_model_matches_the_cpu_model(checkpoint):
    path, state_dict = checkpoint
    model = load_model(path)
    assert isinstance(model, ECLIPSE)
    assert not model.on_gpu

    streamlines = make_streamlines(5)
    np.testing.assert_array_equal(
        model.embed(streamlines), ECLIPSE(state_dict).embed(streamlines)
    )


def test_load_model_cpu_backend_matches_webgpu_on_cpu(checkpoint):
    path = checkpoint[0]
    model = load_model(path, backend="cpu")
    assert isinstance(model, ECLIPSE)
    assert not model.on_gpu

    streamlines = make_streamlines(5)
    np.testing.assert_array_equal(
        model.embed(streamlines), load_model(path, backend="webgpu").embed(streamlines)
    )


def test_unknown_backend_message_lists_cpu(checkpoint):
    with pytest.raises(ValueError, match="'cpu'"):
        load_model(checkpoint[0], backend="onnx")


def test_embed_cpu_backend(checkpoint):
    path, state_dict = checkpoint
    streamlines = make_streamlines(7)
    np.testing.assert_allclose(
        embed(streamlines, checkpoint_path=path, backend="cpu", chunk_dim=3, workers=2),
        ECLIPSE(state_dict).embed(streamlines),
        atol=1e-5,
    )


def test_load_model_custom_config(checkpoint):
    config = _common.get_model_config("latest")
    model = load_model(checkpoint[0], which="Custom", config=config)
    assert model.embedding_size == config["embedding_size"]


def test_load_model_verbose_logs(checkpoint, caplog):
    with caplog.at_level(logging.INFO, logger="eclipse"):
        load_model(checkpoint[0], verbose=True)
        load_model(checkpoint[0], verbose=False)
    assert caplog.messages == [
        f"Model state dict loaded from {checkpoint[0]}",
        "Running on the CPU",
    ]


# ---------------------------------------------------------------- embed


@pytest.mark.parametrize("chunk_dim, workers", [(10000, None), (2, None), (2, 3), (1, 4)])
def test_embed_end_to_end(checkpoint, chunk_dim, workers):
    path, state_dict = checkpoint
    streamlines = make_streamlines(7)
    expected = ECLIPSE(state_dict).embed(streamlines)

    result = embed(streamlines, checkpoint_path=path, chunk_dim=chunk_dim, workers=workers)

    assert result.shape == (7, expected.shape[1])
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("chunk_dim, workers", [(10000, None), (2, 3)])
def test_embed_per_point(checkpoint, chunk_dim, workers):
    path, state_dict = checkpoint
    streamlines = make_streamlines(7)
    result = embed(streamlines, checkpoint_path=path, backend="cpu", chunk_dim=chunk_dim,
                   workers=workers, per_point=True)
    assert result.shape[0] == sum(len(line) for line in streamlines)
    expected = ECLIPSE(state_dict).embed(streamlines, per_point=True)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)


def test_embed_empty(checkpoint):
    result = embed([], checkpoint_path=checkpoint[0])
    assert result.shape == (0, _common.get_model_config()["embedding_size"])


@pytest.mark.network
def test_embed_with_released_checkpoint():
    streamlines = make_streamlines(4)
    result = embed(streamlines)
    assert result.shape == (4, _common.get_model_config()["embedding_size"])
    assert np.isfinite(result).all()


def test_embedding_icpr_2026(sample_tracts_icpr_2026, sample_tracts_expected_icpr_2026):

    result = embed(sample_tracts_icpr_2026.streamlines, checkpoint_path='tests/data/ECLIPSE_ICPR_2026.pth.tar', chunk_dim=1000, backend="cpu", workers=2)
    assert np.allclose(result, sample_tracts_expected_icpr_2026, atol=1e-5)


@pytest.mark.skipif(not HAVE_WGPU, reason="Skipping test as wgpu is not available")
@pytest.mark.wgpu
def test_embedding_icpr_2026_wgpu(sample_tracts_icpr_2026, sample_tracts_expected_icpr_2026):

    pytest.importorskip("wgpu")
    from eclipse.backend.checkpoint import load_checkpoint
    from eclipse.backend.wgpu import ECLIPSEWgpu, webgpu_device

    try:
        device = webgpu_device(allow_software=True)
    except RuntimeError as error:
        pytest.skip(str(error))

    state_dict = load_checkpoint("tests/data/ECLIPSE_ICPR_2026.pth.tar")["model"]
    model = ECLIPSEWgpu(state_dict, device=device)
    result = embed_streamlines(model, sample_tracts_icpr_2026.streamlines, chunk_dim=1000)
    np.testing.assert_allclose(result, sample_tracts_expected_icpr_2026, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not HAVE_TORCH, reason="Skipping test as torch is not available")
@pytest.mark.torch
def test_embedding_icpr_2026_torch(sample_tracts_icpr_2026, sample_tracts_expected_icpr_2026):

    result = embed(sample_tracts_icpr_2026.streamlines, checkpoint_path='tests/data/ECLIPSE_ICPR_2026.pth.tar', chunk_dim=1000, backend="torch")
    assert np.allclose(result, sample_tracts_expected_icpr_2026, atol=1e-5)
