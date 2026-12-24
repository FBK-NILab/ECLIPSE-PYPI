import pytest
from dipy.io.streamline import load_tractogram


@pytest.fixture
def sample_tracts_icpr_2026():
    original_path = "tests/data/test_tractogram_icpr_2026.trk"
    return load_tractogram(original_path, 'same')


@pytest.fixture
def sample_tracts_expected_icpr_2026():
    embedded_path = "tests/data/test_tractogram_icpr_2026_with_embeddings.trx"
    return load_tractogram(embedded_path, 'same').data_per_streamline['embeddings']