import os

import pytest

from eclipse.fetcher import (
    LATEST,
    _available_checkpoint_keys,
    _released_checkpoints,
    eclipse_home,
    fetch_custom_weights,
    get_checkpoint_path,
)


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


# ---------------------------------------------------------------- get_checkpoint_path


def test_latest_is_a_released_checkpoint():
    assert LATEST in _released_checkpoints


def test_available_keys_list_every_option():
    assert set(_available_checkpoint_keys) == {*_released_checkpoints, "latest", "custom"}


def test_unknown_checkpoint_raises():
    with pytest.raises(ValueError, match="The only checkpoints available"):
        get_checkpoint_path("not_a_checkpoint")


def test_custom_without_url_raises():
    with pytest.raises(ValueError, match="'url' parameter is required"):
        get_checkpoint_path("custom", name="ECLIPSE_model.pth.tar")


def test_custom_without_name_raises():
    with pytest.raises(ValueError, match="'name' parameter is required"):
        get_checkpoint_path("custom", url="https://zenodo.org/records/17981408/files/")


@pytest.mark.network
def test_latest_checkpoint():
    assert get_checkpoint_path("latest") == get_checkpoint_path(LATEST)


@pytest.mark.network
def test_icpr_2026_checkpoint():
    path = get_checkpoint_path("icpr_2026")

    assert path == os.path.join(eclipse_home, "icpr_2026", "ECLIPSE_ICPR_2026.pth.tar")
    assert os.path.isfile(path)


@pytest.mark.network
def test_custom_checkpoint_through_get_checkpoint_path():
    url = "https://zenodo.org/records/17981408/files/"
    name = "ECLIPSE_model.pth.tar"
    folder_name = "custom_test"

    path = get_checkpoint_path("custom", url=url, name=name, folder_name=folder_name)

    assert path == os.path.join(eclipse_home, folder_name, name)
    assert os.path.isfile(path)
