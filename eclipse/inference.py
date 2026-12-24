"""Embed streamlines with ECLIPSE.

``embed`` loads the model and embeds the streamlines in one call. To embed several sets of
streamlines with the same weights, load the model once with ``load_model`` and pass it to
``embed_streamlines``.

Examples
--------
>>> from eclipse.inference import embed, embed_streamlines, load_model
>>> embeddings = embed(streamlines)  # downloads the latest released checkpoint if needed
>>> model = load_model()
>>> first = embed_streamlines(model, streamlines_1)
>>> second = embed_streamlines(model, streamlines_2, workers=4)

Each backend has a loader in ``_loaders``: a function ``loader(state_dict, which, config, gpu)``
that returns the model. Add one there to add a backend to ``load_model``.
"""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
from dipy.io.stateful_tractogram import StatefulTractogram
from dipy.io.streamline import load_tractogram, save_tractogram
from dipy.utils.logging import get_logger
from tqdm import tqdm

from .backend._common import _is_array_sequence, _is_point_array, _lengths
from .backend.checkpoint import load_checkpoint
from .fetcher import get_checkpoint_path

logger = get_logger("eclipse")

BACKENDS = ("webgpu", "torch", "cpu")


def check_embedding_params(chunk_dim, workers):
    """Check the parameters of ``embed_streamlines``.

    Raises
    ------
    ValueError
        If ``chunk_dim`` is not a positive integer, or ``workers`` is neither ``None`` nor a
        positive integer.
    """
    if isinstance(chunk_dim, bool) or not isinstance(chunk_dim, int) or chunk_dim < 1:
        raise ValueError(f"chunk_dim must be a positive integer, got {chunk_dim!r}")
    if workers is not None and (
        isinstance(workers, bool) or not isinstance(workers, int) or workers < 1
    ):
        raise ValueError(f"workers must be None or a positive integer, got {workers!r}")


def check_streamlines(streamlines):
    """Check that every streamline has shape (n_points, 3).

    Raises
    ------
    ValueError
        If a streamline does not have shape (n_points, 3); the message gives its index.

    Notes
    -----
    An ``ArraySequence`` (dipy ``Streamlines``) or an array of shape (n_streamlines, n_points, 3)
    is checked at once from the shape of its data, without a loop over the streamlines.
    """
    if len(streamlines) == 0 or _is_point_array(streamlines):
        return
    if _is_array_sequence(streamlines) and streamlines._data.ndim == 2 \
            and streamlines._data.shape[1] == 3:
        return
    for i, line in enumerate(streamlines):
        shape = np.shape(line)
        if len(shape) != 2 or shape[1] != 3:
            raise ValueError(
                f"Each streamline must have shape (n_points, 3), streamline {i} has shape {shape}"
            )


def _load_numpy(state_dict, which, config, gpu):
    """Loader of the ``"cpu"`` and ``"webgpu"`` backends: the NumPy model, ``cpu.ECLIPSE``."""
    if gpu is not None:
        from .backend.wgpu import ECLIPSEWgpu, webgpu_device
        return ECLIPSEWgpu(state_dict, which=which, config=config, device=webgpu_device(gpu))

    from .backend.cpu import ECLIPSE

    return ECLIPSE(state_dict, which=which, config=config)


def _load_torch(state_dict, which, config, gpu):
    """Loader of the ``"torch"`` backend: the PyTorch model, ``torch.ECLIPSETorch``."""
    try:  # imported here, so that PyTorch stays optional
        from .backend.torch import ECLIPSETorch, torch_device
    except ImportError as error:
        raise ImportError(
            "The torch backend needs torch and torch_geometric: "
            "pip install eclipse-py[torch]"
        ) from error

    return ECLIPSETorch(state_dict, which=which, config=config, device=torch_device(gpu))


_loaders = { "cpu": _load_numpy, "webgpu": _load_numpy, "torch": _load_torch}


def load_model(
    checkpoint_path=None, which="latest", config=None, backend="webgpu", gpu=None, verbose=False
):
    """Load ECLIPSE with the chosen backend.

    Parameters
    ----------
    checkpoint_path : str or path-like, optional
        The checkpoint to load, as written by ``torch.save``. ``None`` (default) downloads the
        released checkpoint named by ``which``, if it is not already on disk
        (see ``eclipse.fetcher.get_checkpoint_path``).
    which : str, optional
        The release the weights come from: ``"latest"`` (default), a released name such as
        ``"icpr_2026"``, or ``"custom"``. It chooses both the checkpoint and the architecture, so
        the two always match. Case insensitive.
    config : dict, optional
        The architecture of custom weights, required with ``which="custom"``
        (see ``eclipse.backend._common.get_model_config``).
    backend : str, optional
        ``"webgpu"`` (default): NumPy on the CPU, WebGPU on the GPU; no PyTorch needed.
        ``"cpu"``: NumPy only, so ``gpu`` must be ``None``.
        ``"torch"``: the original PyTorch model, on the CPU or on a CUDA GPU.
    gpu : int, optional
        Index of the GPU to use. With ``"webgpu"``, in
        ``eclipse.backend.wgpu.list_webgpu_adapters()``: 0 is the most powerful GPU. With
        ``"torch"``, the CUDA index, as in ``torch.cuda``. ``None`` (default) runs on the CPU.
    verbose : bool, optional
        Log where the weights come from and what the model runs on.

    Returns
    -------
    The model, with ``embed``, ``forward``, ``embedding_size`` and ``on_gpu``:
    ``eclipse.backend.cpu.ECLIPSE`` without ``gpu``, ``eclipse.backend.wgpu.ECLIPSEWgpu``
    with it, and ``eclipse.backend.torch.ECLIPSETorch`` with ``backend="torch"``.

    Raises
    ------
    ValueError
        If ``backend`` is unknown, if ``backend="cpu"`` is given with ``gpu``, if
        ``which="custom"`` is given without ``checkpoint_path``, if ``gpu`` is not the index of
        a GPU, if a weight has the wrong shape, or for the reasons of ``get_model_config``.
    ImportError
        If ``gpu`` is given with ``"webgpu"`` and the ``wgpu`` package is not installed, or with
        ``"torch"`` if ``torch`` or ``torch_geometric`` is not installed.
    RuntimeError
        If ``gpu`` is given and no WebGPU compatible GPU is found (``"webgpu"``), or CUDA is not
        available (``"torch"``).
    NotImplementedError
        If the backend has no implementation of the architecture.
    KeyError
        If the checkpoint does not match the architecture.
    """
    if backend not in _loaders:
        raise ValueError(f"Unknown backend {backend!r}, choose one among {BACKENDS}")

    if backend == "cpu" and gpu is not None:
        raise ValueError("When using the 'cpu' backend, the gpu parameter must be None")

    if checkpoint_path is None:
        if which.lower() == "custom":
            raise ValueError(
                "Custom weights need a checkpoint_path: download them with "
                "eclipse.fetcher.fetch_custom_weights"
            )
        checkpoint_path = get_checkpoint_path(which)

    state_dict = load_checkpoint(checkpoint_path)["model"]
    model = _loaders[backend](state_dict, which, config, gpu)

    if verbose:
        logger.info(f"Model state dict loaded from {checkpoint_path}")
        logger.info("Running on the GPU" if model.on_gpu else "Running on the CPU")
    return model


def embed_streamlines(
    model, streamlines, chunk_dim=10000, verbose=False, workers=None, per_point=False
):
    """Embed streamlines with a model returned by ``load_model``.

    Parameters
    ----------
    model
        Any object with an ``embed`` method, ``embedding_size`` and ``on_gpu``. With
        ``per_point``, its ``embed`` must accept ``per_point=True``.
    streamlines : sequence of array_like of shape (n_points, 3)
        A list or a dipy ``ArraySequence``.
    chunk_dim : int, optional
        Number of streamlines embedded at once; lower it if you run out of memory.
    verbose : bool, optional
        Show a progress bar over the chunks.
    workers : int, optional
        Number of threads that embed the chunks in parallel. Used only when greater than 1 and
        the model runs on the CPU. The embeddings keep the order of the chunks whatever order
        the threads finish in.
    per_point : bool, optional
        Return the embedding of each point. By default the embeddings of the points are averaged
        over each streamline. The result has as many rows as there are points, so it needs much
        more memory.

    Returns
    -------
    np.ndarray of shape (len(streamlines), embedding_size)
        The embeddings, in the order of the input. With ``per_point``, of shape
        (total number of points, embedding_size): the points of the first streamline, then those
        of the second, and so on.
    """
    check_embedding_params(chunk_dim, workers)
    n_streamlines = len(streamlines)
    if n_streamlines == 0:
        return np.empty((0, model.embedding_size), dtype=np.float32)

    n_chunks = math.ceil(n_streamlines / chunk_dim)
    chunks = [streamlines[i * chunk_dim:(i + 1) * chunk_dim] for i in range(n_chunks)]
    desc = f"Embedding data chunks (each chunk is {chunk_dim} streamlines)"

    embed_chunk = partial(model.embed, per_point=True) if per_point else model.embed

    if workers is None or workers == 1 or model.on_gpu:
        iterator = tqdm(chunks, desc=desc, dynamic_ncols=True) if verbose else chunks
        embeddings = [embed_chunk(chunk) for chunk in iterator]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = executor.map(embed_chunk, chunks)
            if verbose:
                results = tqdm(results, total=n_chunks, desc=desc, dynamic_ncols=True)
            embeddings = list(results)

    return np.concatenate(embeddings, axis=0)


def embed(
    streamlines,
    checkpoint_path=None,
    which="latest",
    config=None,
    backend="webgpu",
    gpu=None,
    verbose=False,
    chunk_dim=5000,
    workers=None,
    per_point=False,
):
    """Load ECLIPSE and embed streamlines.

    The arguments are checked before the model is loaded, so mistakes fail fast. See
    ``load_model`` for ``checkpoint_path``, ``which``, ``config``, ``backend``, ``gpu`` and
    ``verbose``, and ``embed_streamlines`` for ``chunk_dim``, ``workers`` and ``per_point``.

    Returns
    -------
    np.ndarray of shape (len(streamlines), embedding_size)
        The embeddings, in the order of the input. With ``per_point``, of shape
        (total number of points, embedding_size), the streamlines concatenated in order.
    """
    check_embedding_params(chunk_dim, workers)
    check_streamlines(streamlines)
    if backend not in _loaders:
        raise ValueError(f"Unknown backend {backend!r}, choose one among {BACKENDS}")

    model = load_model(checkpoint_path, which, config, backend, gpu, verbose)
    return embed_streamlines(model, streamlines, chunk_dim, verbose, workers, per_point)


_REFERENCE_NOT_NEEDED = ("trk", "trx")


def check_reference(tractogram_path, reference):
    """Check that a reference image is given when the tractogram format needs one.

    Raises
    ------
    ValueError
        If ``reference`` is ``"same"`` and the tractogram is not a ``.trk`` or ``.trx`` file,
        whose header holds the space of the streamlines.
    """
    extension = os.path.basename(tractogram_path).split(".")[-1]
    if extension not in _REFERENCE_NOT_NEEDED and reference == "same":
        raise ValueError(
            f"Reference can be set to 'same' only when using tractograms files with "
            f"{list(_REFERENCE_NOT_NEEDED)} extensions. Other tractogram formats require the path "
            "of the corresponding T1 image as a reference to load."
        )


def get_output_path(tractogram_path, out_path):
    """Path of the file that ``embed_tractogram`` writes.

    It is ``<out_path>/<stem>_with_embeddings.trx``, for a tractogram named ``<stem>.<ext>``.
    """
    stem = os.path.splitext(os.path.basename(tractogram_path))[0]
    return os.path.join(out_path, stem + "_with_embeddings.trx")


def split_points(values, streamlines):
    """Split an array with one row per point into one array per streamline.

    Parameters
    ----------
    values : np.ndarray of shape (total number of points, n)
        E.g. the output of ``embed`` with ``per_point=True``.
    streamlines : sequence of array_like of shape (n_points, 3)
        The streamlines the points belong to, in the same order.

    Returns
    -------
    list of np.ndarray of shape (n_points, n)
        One view of ``values`` for each streamline, in order.
    """
    lengths = _lengths(streamlines)
    ends = np.cumsum(lengths)
    return [values[end - n:end] for n, end in zip(lengths, ends, strict=True)]


def embed_tractogram(
    tractogram_path,
    reference="same",
    out_path="results",
    checkpoint_path=None,
    which="latest",
    config=None,
    backend="webgpu",
    gpu=None,
    verbose=False,
    chunk_dim=5000,
    workers=None,
    per_point=False,
):
    """Embed the streamlines of a tractogram file and save them with their embeddings.

    The output is ``<out_path>/<name>_with_embeddings.trx``, where ``<name>`` is the name of the
    input without its extension. It is always a ``.trx`` file, since a ``.tck`` file cannot store
    the embeddings. An existing output is overwritten. The input file is not changed.

    The arguments are checked before the file is read, and the output folder is created only once
    the embeddings are ready, so an error does not leave an empty folder behind.

    Parameters
    ----------
    tractogram_path : str or path-like
        The tractogram, in a format read by dipy, e.g. ``.trk``, ``.trx`` or ``.tck``.
    reference : str or path-like, optional
        Image that gives the space of the streamlines, e.g. the T1. ``"same"`` (default) takes it
        from the header of the tractogram, which only ``.trk`` and ``.trx`` files have.
    out_path : str or path-like, optional
        Folder of the output, ``"results"`` in the working directory by default. Created if needed.
    checkpoint_path, which, config, backend, gpu
        The model and where it runs, see ``load_model``.
    verbose : bool, optional
        Log where the weights come from and what the model runs on, and show a progress bar.
    chunk_dim, workers
        How the streamlines are split and embedded, see ``embed_streamlines``.
    per_point : bool, optional
        Save the embedding of each point, in ``data_per_point``, instead of their average over
        each streamline. The output file is much larger.

    Returns
    -------
    dipy.io.stateful_tractogram.StatefulTractogram
        The saved tractogram: the streamlines of the input with their ``data_per_point`` and
        ``data_per_streamline``, plus the embeddings in ``data_per_streamline["embeddings"]``, of
        shape (n_streamlines, embedding_size). With ``per_point`` they are in
        ``data_per_point["embeddings"]`` instead, an array of shape (n_points, embedding_size)
        for each streamline. Existing ``"embeddings"`` in the same place are replaced; those in
        the other place are kept, as the rest of the data.

    Raises
    ------
    ValueError
        If ``reference`` is ``"same"`` with a format that needs an image, if the format is not
        supported, if the header of a ``.trk`` file does not match ``reference``, if
        ``chunk_dim``, ``workers`` or ``backend`` is invalid, if a streamline lies outside the
        volume of the reference, if the checkpoint does not exist, or for the reasons of
        ``load_model``.
    FileNotFoundError
        If the tractogram or the reference does not exist.
    ImportError, RuntimeError, NotImplementedError, KeyError
        For the reasons of ``load_model``.
    """
    check_embedding_params(chunk_dim, workers)
    if backend not in _loaders:
        raise ValueError(f"Unknown backend {backend!r}, choose one among {BACKENDS}")
    check_reference(tractogram_path, reference)

    full_out_path = get_output_path(tractogram_path, out_path)

    sft = load_tractogram(tractogram_path, reference)
    if sft is False:  # dipy logs these errors instead of raising them
        raise ValueError(
            f"Cannot load {tractogram_path} with reference {reference}: the format is not "
            f"supported, or the header of the .trk file does not match the reference"
        )
    check_streamlines(sft.streamlines)

    data_per_point = sft.data_per_point
    data_per_streamline = sft.data_per_streamline

    embeddings = embed(
        sft.streamlines,
        checkpoint_path,
        which,
        config,
        backend,
        gpu,
        verbose,
        chunk_dim,
        workers,
        per_point,
    )
    if per_point:
        data_per_point["embeddings"] = split_points(embeddings, sft.streamlines)
    else:
        data_per_streamline["embeddings"] = embeddings

    new_sft = StatefulTractogram.from_sft(
        sft.streamlines,
        sft,
        data_per_point=data_per_point,
        data_per_streamline=data_per_streamline
    )

    if not os.path.exists(out_path):
        os.makedirs(out_path)

    save_tractogram(new_sft, full_out_path)
    return new_sft
