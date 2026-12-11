import os

import pytest

from eclipse.fetcher import eclipse_home, fetch_custom_weights, get_checkpoint_path


@pytest.mark.network
def test_get_checkpoint_path():
    path = get_checkpoint_path()

    assert path == os.path.join(eclipse_home, "icpr_2026", "ECLIPSE_ICPR_2026.pth.tar")
    assert os.path.isfile(path)

@pytest.mark.network
def test_get_custom_checkpoint_with_name():
    url = "https://zenodo.org/records/17981408/files/"
    name = "ECLIPSE_model.pth.tar"
    folder_name = 'test'

    path = fetch_custom_weights(url, name, folder_name)

    assert path == os.path.join(eclipse_home, 'test', name)
    assert os.path.isfile(path)


@pytest.mark.network
def test_get_custom_checkpoint():
    url = "https://zenodo.org/records/17981408/files/"
    name = "ECLIPSE_model.pth.tar"

    path = fetch_custom_weights(url, name)

    assert path == os.path.join(eclipse_home, 'custom', name)
    assert os.path.isfile(path)


@pytest.mark.network
def test_get_custom_checkpoint_without_slash():
    url = "https://zenodo.org/records/17981408/files"
    name = "ECLIPSE_model.pth.tar"
    folder_name = 'no_slash_test'

    path = fetch_custom_weights(url, name, folder_name=folder_name)

    assert path == os.path.join(eclipse_home, folder_name, name)
    assert os.path.isfile(path)
