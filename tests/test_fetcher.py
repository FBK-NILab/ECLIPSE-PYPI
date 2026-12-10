import os

import pytest

from eclipse.fetcher import eclipse_home, get_checkpoint_path


@pytest.mark.network
def test_get_checkpoint_path():
    path = get_checkpoint_path()

    assert path == os.path.join(eclipse_home, "icpr_2026", "ECLIPSE_ICPR_2026.pth.tar")
    assert os.path.isfile(path)
