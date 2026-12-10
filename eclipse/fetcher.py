import os

from dipy.data import fetcher
from dipy.utils.logging import get_logger

fetcher.logger = get_logger("eclipse")


if "ECLIPSE_HOME" in os.environ:
    eclipse_home = os.environ["ECLIPSE_HOME"]
else:
    eclipse_home = os.path.join(os.path.expanduser("~"), ".eclipse")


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


def get_checkpoint_path():
    """Return the path of the ECLIPSE checkpoint, downloading it if needed."""
    files, folder = checkpoint_fetcher()
    return os.path.join(folder, next(iter(files)))

