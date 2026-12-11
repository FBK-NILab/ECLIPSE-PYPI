import io
import os
import pickle
import zipfile

import numpy as np
import pytest

from eclipse.backend.checkpoint import (
    _Placeholder,
    _rebuild_tensor,
    _StorageType,
    _Unpickler,
    load_checkpoint,
)


def write_checkpoint(path, obj):
    """Write obj with the layout of torch.save (without tensors)."""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps(obj))


def make_unpickler(archive=None, byteorder="little"):
    return _Unpickler(io.BytesIO(), archive, "archive", byteorder)


class RunsCommand:
    """Its pickle runs a shell command when loaded with the standard unpickler."""

    def __init__(self, command):
        self.command = command

    def __reduce__(self):
        return os.system, (self.command,)


# ---------------------------------------------------------------- load_checkpoint


def test_load_checkpoint_without_tensors(tmp_path):
    path = tmp_path / "model.pth.tar"
    write_checkpoint(path, {"epoch": 3, "name": "ECLIPSE"})
    assert load_checkpoint(path) == {"epoch": 3, "name": "ECLIPSE"}


def test_not_a_zip(tmp_path):
    path = tmp_path / "model.pth.tar"
    path.write_bytes(b"this is not a zip file")
    with pytest.raises(ValueError, match="is not a zip checkpoint"):
        load_checkpoint(path)


def test_zip_without_pickle(tmp_path):
    path = tmp_path / "model.pth.tar"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/other.txt", "hello")
    with pytest.raises(ValueError, match="is not a valid PyTorch checkpoint"):
        load_checkpoint(path)


def test_loading_does_not_run_code(tmp_path):
    path = tmp_path / "model.pth.tar"
    created = tmp_path / "created"
    write_checkpoint(path, {"bad": RunsCommand(f'echo hello > "{created}"')})

    checkpoint = load_checkpoint(path)

    assert isinstance(checkpoint["bad"], _Placeholder)
    assert not created.exists()


# ---------------------------------------------------------------- _rebuild_tensor


def test_rebuild_tensor_with_offset():
    storage = np.arange(12, dtype=np.float32)
    tensor = _rebuild_tensor(storage, 2, (2, 3), (3, 1))
    np.testing.assert_array_equal(tensor, [[2, 3, 4], [5, 6, 7]])
    assert tensor.dtype == np.float32


def test_rebuild_transposed_tensor():
    storage = np.arange(6, dtype=np.float32)
    tensor = _rebuild_tensor(storage, 0, (3, 2), (1, 3))
    np.testing.assert_array_equal(tensor, [[0, 3], [1, 4], [2, 5]])


def test_rebuild_scalar_tensor():
    storage = np.arange(6, dtype=np.int64)
    tensor = _rebuild_tensor(storage, 4, (), ())
    assert np.shape(tensor) == ()
    assert tensor == 4


def test_rebuilt_tensor_is_a_copy():
    storage = np.zeros(4, dtype=np.float32)
    tensor = _rebuild_tensor(storage, 0, (2, 2), (2, 1))
    tensor[:] = 1
    assert not storage.any()


# ---------------------------------------------------------------- _Unpickler


@pytest.mark.parametrize(
    "module, name",
    [("os", "system"), ("builtins", "eval"), ("torch", "load"), ("torch.optim.adam", "Adam")],
)
def test_find_class_returns_placeholder(module, name):
    assert make_unpickler().find_class(module, name) is _Placeholder


def test_persistent_load_rejects_unknown_id():
    with pytest.raises(pickle.UnpicklingError, match="Unsupported persistent id"):
        make_unpickler().persistent_load(("module", None, "0", "cpu", 1))


def test_persistent_load_rejects_unknown_storage_type():
    with pytest.raises(pickle.UnpicklingError, match="Unsupported storage type"):
        make_unpickler().persistent_load(("storage", _Placeholder, "0", "cpu", 1))


@pytest.mark.parametrize("byteorder, dtype", [("little", "<f4"), ("big", ">f4")])
def test_persistent_load_byteorder(tmp_path, byteorder, dtype):
    values = [1.0, -2.5, 3.0]
    path = tmp_path / "storage.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data/0", np.array(values, dtype=dtype).tobytes())

    with zipfile.ZipFile(path) as archive:
        unpickler = make_unpickler(archive, byteorder)
        storage = unpickler.persistent_load(("storage", _StorageType(np.float32), "0", "cpu", 3))

    np.testing.assert_array_equal(storage, values)
    assert storage.dtype == np.float32


# ---------------------------------------------------------------- files written by PyTorch


def test_matches_torch_save(tmp_path):
    torch = pytest.importorskip("torch")
    matrix = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    tensors = {
        "float32": matrix,
        "int64": torch.tensor([1, -2, 3]),
        "scalar": torch.tensor(7),
        "transposed": matrix.t(),
        "slice": matrix[:, 1:],
        "parameter": torch.nn.Parameter(torch.ones(2, 2)),
    }
    path = tmp_path / "model.pth.tar"
    torch.save({"model": tensors}, path)

    loaded = load_checkpoint(path)["model"]

    assert list(loaded) == list(tensors)
    for name, tensor in tensors.items():
        expected = tensor.detach().numpy()
        np.testing.assert_array_equal(loaded[name], expected, err_msg=name)
        assert loaded[name].dtype == expected.dtype, name


def test_matches_torch_training_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))
    optimizer = torch.optim.Adam(model.parameters())
    model(torch.rand(5, 3)).sum().backward()
    optimizer.step()
    path = tmp_path / "model.pth.tar"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)

    loaded = load_checkpoint(path)["model"]

    expected = model.state_dict()
    assert list(loaded) == list(expected)
    for name, tensor in expected.items():
        np.testing.assert_array_equal(loaded[name], tensor.numpy(), err_msg=name)
