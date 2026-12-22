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
    """Stands in for a storage class of PyTorch, e.g. ``torch.FloatStorage``: only its dtype."""

    def __init__(self, dtype):
        """Keep ``dtype`` as a ``np.dtype``."""
        self.dtype = np.dtype(dtype)


class _Placeholder:
    """Stands in for any global of the pickle that is not needed to rebuild tensors."""

    def __init__(self, *args, **kwargs):
        """Accept any arguments and ignore them."""

    def __setstate__(self, state):
        """Ignore the state saved in the pickle."""


def _rebuild_tensor(storage, storage_offset, size, stride, *args, **kwargs):
    """Replace ``torch._utils._rebuild_tensor_v2``: one tensor as a NumPy array.

    Parameters
    ----------
    storage : np.ndarray
        The whole storage, one-dimensional; several tensors can share it.
    storage_offset : int
        Index of the first element of the tensor in the storage.
    size : sequence of int
        Shape of the tensor; empty for a scalar.
    stride : sequence of int
        Step along each dimension, in elements as in PyTorch (NumPy counts bytes).
    *args, **kwargs
        The other arguments saved by PyTorch (gradient, hooks), ignored.

    Returns
    -------
    np.ndarray or NumPy scalar
        A copy, so that it does not share memory with the storage.
    """
    itemsize = storage.itemsize
    if len(size) == 0:
        return storage[storage_offset].copy()
    return np.lib.stride_tricks.as_strided(
        storage[storage_offset:],
        shape=tuple(size),
        strides=tuple(s * itemsize for s in stride),
    ).copy()


def _rebuild_parameter(data, *args, **kwargs):
    """Replace ``torch._utils._rebuild_parameter``: a parameter is just its array."""
    return data


class _Unpickler(pickle.Unpickler):
    """Unpickler of ``data.pkl`` that never imports what the pickle names.

    Parameters
    ----------
    file : file-like
        The open ``<root>/data.pkl``.
    archive : zipfile.ZipFile
        The checkpoint, from which the storages are read.
    root : str
        Name of the top folder of the archive.
    byteorder : str
        Byte order of the storages, ``"little"`` or ``"big"``.
    """

    def __init__(self, file, archive, root, byteorder):
        super().__init__(file)
        self._archive = archive
        self._root = root
        self._byteorder = byteorder
        self._storages = {}

    def find_class(self, module, name):
        """Resolve a global of the pickle, without importing it.

        Only ``OrderedDict``, the two functions that rebuild tensors and parameters, and the
        storage types have a replacement; anything else becomes ``_Placeholder``. This is what
        keeps a checkpoint from running arbitrary code.
        """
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
        """Read the storage of a tensor from the archive, once for each key.

        Parameters
        ----------
        pid : tuple
            ``("storage", storage_type, key, location, numel)``, as written by ``torch.save``.

        Returns
        -------
        np.ndarray
            The storage, one-dimensional, in the byte order of this machine.

        Raises
        ------
        pickle.UnpicklingError
            If ``pid`` is not a storage, or its type is not in ``_STORAGE_DTYPES``.
        """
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
    """Load a checkpoint written by ``torch.save``, with tensors as NumPy arrays.

    Parameters
    ----------
    path : str or path-like
        The checkpoint, saved with PyTorch 1.6 or later.

    Returns
    -------
    object
        What was saved, usually a dict; the weights of ECLIPSE are in its ``"model"`` key.
        Objects other than tensors and basic Python types are replaced by placeholders.

    Raises
    ------
    ValueError
        If the file does not exist, is not a zip archive or is not a PyTorch checkpoint.
    pickle.UnpicklingError
        If the checkpoint has a storage of an unsupported type.
    """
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
