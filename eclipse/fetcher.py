"""Download the weights of ECLIPSE.

The released checkpoints are downloaded once, checked against their MD5 checksum and then
reused. Weights can also be downloaded from any URL with ``fetch_custom_weights``.

Files are stored in the folder given by the ``ECLIPSE_HOME`` environment variable, or in
``~/.eclipse`` when it is not set. The variable is read when this module is imported.

Examples
--------
>>> from eclipse.fetcher import get_checkpoint_path
>>> path = get_checkpoint_path()  # the most recent released checkpoint
>>> path = get_checkpoint_path("icpr_2026")  # always the checkpoint released for ICPR 2026
>>> path = get_checkpoint_path("custom", url="https://example.org/weights/", name="model.pth.tar")
"""

import os

from dipy.data import fetcher
from dipy.utils.logging import get_logger

fetcher.logger = get_logger("eclipse")


if "ECLIPSE_HOME" in os.environ:
    eclipse_home = os.environ["ECLIPSE_HOME"]
else:
    eclipse_home = os.path.join(os.path.expanduser("~"), ".eclipse")


def get_checkpoint_path_icpr_2026():
    """Return the path of the checkpoint of ECLIPSE released for ICPR 2026.

    The checkpoint is downloaded from Zenodo (https://doi.org/10.5281/zenodo.17981408) into
    ``<ECLIPSE_HOME>/icpr_2026`` the first time, and reused afterwards. It is downloaded again if
    the local file does not match the expected MD5 checksum.

    Returns
    -------
    str
        Path of the checkpoint file, ``ECLIPSE_ICPR_2026.pth.tar``.

    Raises
    ------
    dipy.data.fetcher.FetcherError
        If the download fails or the downloaded file does not match the checksum.
    """

    checkpoint_fetcher = fetcher._make_fetcher(
        "fetch_eclipse_checkpoint_icpr_2026",
        os.path.join(eclipse_home, 'icpr_2026'),
        "https://zenodo.org/records/17981408/files/",
        remote_fnames=['ECLIPSE_model.pth.tar'],
        local_fnames=['ECLIPSE_ICPR_2026.pth.tar'],
        md5_list=['55eb820c89d8ef93a6ee005c9f7d223f'],
        doc="Download the checkpoint of ECLIPSE released for ICPR 2026",
        msg="Downloading the checkpoint of ECLIPSE",
        unzip=False
    )

    files, folder = checkpoint_fetcher()
    return os.path.join(folder, next(iter(files)))


def fetch_custom_weights(url, name, folder_name=''):
    """Download weights of ECLIPSE from any URL and return their path.

    The file is downloaded from ``url + name`` on every call, even if a file with the same name
    already exists: its content may have changed. An existing file with the same name in the
    same folder is overwritten. No checksum is verified.

    Parameters
    ----------
    url : str
        URL of the folder that contains the file, e.g. ``"https://example.org/weights/"``.
        A final ``/`` is added if it is missing.
    name : str
        Name of the file, used both to download it and to save it locally.
    folder_name : str, optional
        Subfolder of ``ECLIPSE_HOME`` where the file is saved. Empty (the default) means
        ``"custom"``. Use a different folder for each model whose files share the same name.

    Returns
    -------
    str
        Path of the downloaded file, ``<ECLIPSE_HOME>/<folder_name>/<name>``.

    Raises
    ------
    dipy.data.fetcher.FetcherError
        If the download fails.
    """

    if not folder_name or folder_name == '':
        folder_name = 'custom'

    # dipy downloads from url + name, so the URL must end with a slash
    if not url.endswith('/'):
        url += '/'

    custom_fetcher = fetcher._make_fetcher(
        "fetch_custom_weights_for_eclipse",
        os.path.join(eclipse_home, folder_name),
        url,
        remote_fnames=[name],
        local_fnames=[name],
        doc=f'Download the custom {name} checkpoint of ECLIPSE',
        msg=f'Download the custom {name} checkpoint of ECLIPSE',
        unzip=False
    )

    files, folder = custom_fetcher()
    return os.path.join(folder, next(iter(files)))


# Released checkpoints: add new releases here, and update LATEST when needed
_released_checkpoints = {
    "icpr_2026": get_checkpoint_path_icpr_2026,
}
LATEST = "icpr_2026"

_available_checkpoint_keys = [*_released_checkpoints, "latest", "custom"]


def get_checkpoint_path(which='latest', url=None, name=None, folder_name=''):
    """Return the path of a checkpoint of ECLIPSE, downloading it if needed.

    Parameters
    ----------
    which : str, optional
        Checkpoint to use, case insensitive:

        - ``"latest"`` (default): the most recent released checkpoint, currently
          ``"icpr_2026"``. It changes when a new checkpoint is released: pass a specific name
          to keep the same weights across versions of this package.
        - ``"icpr_2026"``: the checkpoint released for ICPR 2026.
        - ``"custom"``: weights downloaded from ``url``, see ``fetch_custom_weights``.

    url : str, optional
        URL of the folder that contains the custom weights. Required with ``"custom"``.
    name : str, optional
        File name of the custom weights. Required with ``"custom"``.
    folder_name : str, optional
        Subfolder of ``ECLIPSE_HOME`` for the custom weights, ``"custom"`` by default.

    ``url``, ``name`` and ``folder_name`` are used only with ``"custom"``.

    Returns
    -------
    str
        Path of the checkpoint file.

    Raises
    ------
    ValueError
        If ``which`` is unknown, or if ``"custom"`` is used without ``url`` or ``name``.
    dipy.data.fetcher.FetcherError
        If the download fails.
    """

    which = which.lower()

    if which == "latest":
        which = LATEST

    if which in _released_checkpoints:
        return _released_checkpoints[which]()
    elif which == "custom":
        if url is None:
            raise ValueError("When 'which' is set to custom the 'url' parameter is required")
        if name is None:
            raise ValueError("When 'which' is set to custom the 'name' parameter is required")

        return fetch_custom_weights(url=url, name=name, folder_name=folder_name)
    else:
        raise ValueError(f"The only checkpoints available for now are {_available_checkpoint_keys}, you passed {which}")
