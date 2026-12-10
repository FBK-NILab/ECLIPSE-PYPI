"""Read PyTorch checkpoints into NumPy arrays without importing PyTorch.

A checkpoint written by ``torch.save`` (PyTorch >= 1.6) is a zip archive with a
pickled object in ``<root>/data.pkl`` and the raw bytes of each tensor storage
in ``<root>/data/<key>``. The unpickler below rebuilds every tensor as a NumPy
array. Only the few callables used by ``torch.save`` to rebuild tensors are
resolved: any other global referenced by the pickle (e.g. in the optimizer or
scheduler state) is replaced by an inert placeholder and never imported, so
loading a checkpoint cannot run arbitrary code.
"""

import collections
import pickle
import sys
import zipfile

import numpy as np

_STORAGE_DTYPES = {
    'DoubleStorage': np.float64,
    'FloatStorage': np.float32,
    'HalfStorage': np.float16,
    'LongStorage': np.int64,
    'IntStorage': np.int32,
    'ShortStorage': np.int16,
    'CharStorage': np.int8,
    'ByteStorage': np.uint8,
    'BoolStorage': np.bool_,
}


class _StorageType:
    def __init__(self, dtype):
        self.dtype = np.dtype(dtype)


class _Placeholder:
    """Stands in for any global of the pickle that is not needed to rebuild tensors."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


def _rebuild_tensor(storage, storage_offset, size, stride, *args, **kwargs):
    itemsize = storage.itemsize
    if len(size) == 0:
        return storage[storage_offset].copy()
    return np.lib.stride_tricks.as_strided(
        storage[storage_offset:],
        shape=tuple(size),
        strides=tuple(s * itemsize for s in stride),
    ).copy()


def _rebuild_parameter(data, *args, **kwargs):
    return data


class _Unpickler(pickle.Unpickler):

    def __init__(self, file, archive, root, byteorder):
        super().__init__(file)
        self._archive = archive
        self._root = root
        self._byteorder = byteorder
        self._storages = {}

    def find_class(self, module, name):
        if module == 'collections' and name == 'OrderedDict':
            return collections.OrderedDict
        if module == 'torch._utils' and name == '_rebuild_tensor_v2':
            return _rebuild_tensor
        if module == 'torch._utils' and name == '_rebuild_parameter':
            return _rebuild_parameter
        if module == 'torch' and name in _STORAGE_DTYPES:
            return _StorageType(_STORAGE_DTYPES[name])
        return _Placeholder

    def persistent_load(self, pid):
        # ('storage', storage_type, key, location, numel)
        if pid[0] != 'storage':
            raise pickle.UnpicklingError(f'Unsupported persistent id {pid[0]!r}')
        storage_type, key = pid[1], pid[2]
        if not isinstance(storage_type, _StorageType):
            raise pickle.UnpicklingError(f'Unsupported storage type {storage_type!r}')
        if key not in self._storages:
            data = self._archive.read(f'{self._root}/data/{key}')
            dtype = storage_type.dtype.newbyteorder('<' if self._byteorder == 'little' else '>')
            self._storages[key] = np.frombuffer(data, dtype=dtype).astype(storage_type.dtype.newbyteorder('='))
        return self._storages[key]


def load_checkpoint(path):
    """Load a checkpoint written by ``torch.save``, with tensors as NumPy arrays."""
    if not zipfile.is_zipfile(path):
        raise ValueError(f'{path} is not a zip checkpoint: re-save it with torch.save from PyTorch >= 1.6')
    with zipfile.ZipFile(path) as archive:
        pickles = [name for name in archive.namelist() if name.endswith('/data.pkl')]
        if len(pickles) != 1:
            raise ValueError(f'{path} is not a valid PyTorch checkpoint')
        root = pickles[0][:-len('/data.pkl')]
        byteorder = sys.byteorder
        if f'{root}/byteorder' in archive.namelist():
            byteorder = archive.read(f'{root}/byteorder').decode().strip()
        with archive.open(pickles[0]) as file:
            return _Unpickler(file, archive, root, byteorder).load()
