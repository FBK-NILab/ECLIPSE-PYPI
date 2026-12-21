import nibabel as nib
import numpy as np
import pytest
from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.io.streamline import load_tractogram, save_tractogram

from eclipse.backend import _common
from eclipse.backend.cpu import ECLIPSE
from eclipse.backend.tests.conftest import build_state_dict
from eclipse.inference import embed_tractogram
from tests.test_inference import write_checkpoint

EMBEDDING_SIZE = _common.get_model_config("latest")["embedding_size"]
N_STREAMLINES = 6

# ---------------------------------------------------------------- helpers


@pytest.fixture
def checkpoint(tmp_path):
    """Path of a checkpoint with random weights for the latest architecture, and the weights."""
    state_dict = build_state_dict()
    path = tmp_path / "model.pth.tar"
    write_checkpoint(path, {"epoch": 1, "model": state_dict})
    return path, state_dict


@pytest.fixture
def reference(tmp_path):
    """A small NIfTI image, with voxels of 2 mm, to use as reference."""
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-10, -12, -8]
    path = tmp_path / "t1.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((12, 14, 10), dtype=np.float32), affine), path)
    return path


def make_sft(reference, n=N_STREAMLINES, metadata=False, seed=0):
    """n streamlines of 2 to 9 points inside the reference, in RASMM."""
    rng = np.random.default_rng(seed)
    streamlines = [
        rng.uniform(-6, 6, size=(int(rng.integers(2, 10)), 3)).astype(np.float32)
        for _ in range(n)
    ]
    data_per_point, data_per_streamline = {}, {}
    if metadata:
        data_per_point = {"fa": [rng.uniform(size=(len(s), 1)).astype(np.float32)
                                 for s in streamlines]}
        data_per_streamline = {"cluster": np.arange(n, dtype=np.float32)[:, None]}
    return StatefulTractogram(
        streamlines,
        str(reference),
        Space.RASMM,
        data_per_point=data_per_point,
        data_per_streamline=data_per_streamline,
    )


def write_tractogram(tmp_path, reference, ext, name="bundle", **kwargs):
    path = tmp_path / f"{name}.{ext}"
    save_tractogram(make_sft(reference, **kwargs), str(path))
    return path


def reference_for(ext, reference):
    return str(reference) if ext == "tck" else "same"


def load_output(path):
    return load_tractogram(str(path), "same")


# ---------------------------------------------------------------- output


@pytest.mark.parametrize("ext", ["trk", "trx", "tck"])
def test_embeddings_added(tmp_path, reference, checkpoint, ext):
    path, state_dict = checkpoint
    tractogram = write_tractogram(tmp_path, reference, ext)
    out = tmp_path / "out"

    embed_tractogram(
        tractogram, reference_for(ext, reference), out, checkpoint_path=path, backend="cpu"
    )

    sft_in = load_tractogram(str(tractogram), reference_for(ext, reference))
    sft_out = load_output(out / "bundle_with_embeddings.trx")
    embeddings = np.asarray(sft_out.data_per_streamline["embeddings"])

    assert embeddings.shape == (N_STREAMLINES, EMBEDDING_SIZE)
    expected = ECLIPSE(state_dict).embed(sft_in.streamlines)
    np.testing.assert_allclose(embeddings, expected, rtol=1e-5, atol=1e-5)

    # the streamlines and the space are those of the input
    assert len(sft_out.streamlines) == N_STREAMLINES
    for a, b in zip(sft_out.streamlines, sft_in.streamlines, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-4)
    np.testing.assert_allclose(sft_out.affine, sft_in.affine)
    np.testing.assert_array_equal(sft_out.dimensions, sft_in.dimensions)
    assert sft_out.space == sft_in.space
    assert sft_out.origin == sft_in.origin


@pytest.mark.parametrize("ext", ["trk", "trx", "tck"])
def test_per_point_embeddings(tmp_path, reference, checkpoint, ext):
    path, state_dict = checkpoint
    metadata = ext != "tck"  # a .tck file cannot store it
    tractogram = write_tractogram(tmp_path, reference, ext, metadata=metadata)
    out = tmp_path / "out"

    returned = embed_tractogram(tractogram, reference_for(ext, reference), out,
                                checkpoint_path=path, backend="cpu", chunk_dim=4, per_point=True)

    sft_in = load_tractogram(str(tractogram), reference_for(ext, reference))
    sft_out = load_output(out / "bundle_with_embeddings.trx")
    model = ECLIPSE(state_dict)
    for sft in (returned, sft_out):
        assert set(sft.data_per_point) == ({"fa", "embeddings"} if metadata else {"embeddings"})
        assert set(sft.data_per_streamline) == ({"cluster"} if metadata else set())
        embeddings = sft.data_per_point["embeddings"]
        assert embeddings.get_data().shape == (len(sft_in.streamlines.get_data()), EMBEDDING_SIZE)
        for values, line in zip(embeddings, sft_in.streamlines, strict=True):
            np.testing.assert_allclose(values, model.embed([line], per_point=True),
                                       rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("per_point", [False, True])
def test_embeddings_of_the_other_kind_kept(tmp_path, reference, checkpoint, per_point):
    path = checkpoint[0]
    first, second = tmp_path / "first", tmp_path / "second"
    embed_tractogram(write_tractogram(tmp_path, reference, "trk"), out_path=first,
                     checkpoint_path=path, backend="cpu", per_point=per_point)
    embed_tractogram(first / "bundle_with_embeddings.trx", out_path=second,
                     checkpoint_path=path, backend="cpu", per_point=not per_point)

    sft = load_output(second / "bundle_with_embeddings_with_embeddings.trx")
    means = [values.mean(axis=0) for values in sft.data_per_point["embeddings"]]
    np.testing.assert_allclose(means, sft.data_per_streamline["embeddings"], rtol=1e-4, atol=1e-4)


def test_input_file_unchanged(tmp_path, reference, checkpoint):
    tractogram = write_tractogram(tmp_path, reference, "trk")
    before = tractogram.read_bytes()
    embed_tractogram(tractogram, out_path=tmp_path / "out", checkpoint_path=checkpoint[0],
                     backend="cpu")
    assert tractogram.read_bytes() == before


@pytest.mark.parametrize("ext", ["trk", "trx"])
def test_existing_metadata_kept(tmp_path, reference, checkpoint, ext):
    tractogram = write_tractogram(tmp_path, reference, ext, metadata=True)
    out = tmp_path / "out"

    embed_tractogram(tractogram, out_path=out, checkpoint_path=checkpoint[0], backend="cpu")

    sft_in = load_tractogram(str(tractogram), "same")
    sft_out = load_output(out / "bundle_with_embeddings.trx")
    assert set(sft_out.data_per_streamline) == {"cluster", "embeddings"}
    assert set(sft_out.data_per_point) == {"fa"}
    np.testing.assert_allclose(
        sft_out.data_per_streamline["cluster"], sft_in.data_per_streamline["cluster"]
    )
    for a, b in zip(sft_out.data_per_point["fa"], sft_in.data_per_point["fa"], strict=True):
        np.testing.assert_allclose(a, b)


def test_existing_embeddings_replaced(tmp_path, reference, checkpoint):
    path = checkpoint[0]
    first = tmp_path / "first"
    embed_tractogram(write_tractogram(tmp_path, reference, "trk"), out_path=first,
                     checkpoint_path=path, backend="cpu")

    # embed the output again: its embeddings are replaced, not duplicated
    second = tmp_path / "second"
    embed_tractogram(first / "bundle_with_embeddings.trx", out_path=second,
                     checkpoint_path=path, backend="cpu")

    sft_out = load_output(second / "bundle_with_embeddings_with_embeddings.trx")
    assert set(sft_out.data_per_streamline) == {"embeddings"}
    assert np.asarray(sft_out.data_per_streamline["embeddings"]).shape == (
        N_STREAMLINES, EMBEDDING_SIZE)


def test_existing_output_overwritten(tmp_path, reference, checkpoint):
    out = tmp_path / "out"
    tractogram = write_tractogram(tmp_path, reference, "trk", n=3)
    embed_tractogram(tractogram, out_path=out, checkpoint_path=checkpoint[0], backend="cpu")

    tractogram = write_tractogram(tmp_path, reference, "trk", n=5, seed=1)
    embed_tractogram(tractogram, out_path=out, checkpoint_path=checkpoint[0], backend="cpu")

    sft_out = load_output(out / "bundle_with_embeddings.trx")
    assert len(sft_out.streamlines) == 5


# ---------------------------------------------------------------- output path


@pytest.mark.parametrize(
    "name, ext, expected",
    [
        ("bundle", "trk", "bundle_with_embeddings.trx"),
        ("bundle", "trx", "bundle_with_embeddings.trx"),
        ("bundle", "tck", "bundle_with_embeddings.trx"),
        ("sub-01_af.left", "trk", "sub-01_af.left_with_embeddings.trx"),
    ],
)
def test_output_name(tmp_path, reference, checkpoint, name, ext, expected):
    tractogram = write_tractogram(tmp_path, reference, ext, name=name)
    out = tmp_path / "out"
    embed_tractogram(tractogram, reference_for(ext, reference), out,
                     checkpoint_path=checkpoint[0], backend="cpu")
    assert sorted(p.name for p in out.iterdir()) == [expected]


@pytest.mark.parametrize("exists", [False, True])
def test_output_folder(tmp_path, reference, checkpoint, exists):
    out = tmp_path / "a" / "b"
    if exists:
        out.mkdir(parents=True)
    tractogram = write_tractogram(tmp_path, reference, "trk")
    embed_tractogram(tractogram, out_path=out, checkpoint_path=checkpoint[0], backend="cpu")
    assert (out / "bundle_with_embeddings.trx").is_file()


def test_str_paths(tmp_path, reference, checkpoint):
    tractogram = write_tractogram(tmp_path, reference, "trk")
    out = tmp_path / "out"
    embed_tractogram(str(tractogram), out_path=str(out), checkpoint_path=str(checkpoint[0]),
                     backend="cpu")
    assert (out / "bundle_with_embeddings.trx").is_file()


# ---------------------------------------------------------------- errors


def test_tck_without_reference_raises(tmp_path):
    # checked before the file is read and before the output folder is created
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="reference"):
        embed_tractogram(tmp_path / "missing.tck", out_path=out)
    assert not out.exists()


def test_missing_input_raises(tmp_path, checkpoint):
    with pytest.raises(FileNotFoundError):
        embed_tractogram(tmp_path / "missing.trk", out_path=tmp_path / "out",
                         checkpoint_path=checkpoint[0], backend="cpu")


def test_trk_header_mismatch_raises(tmp_path, reference, checkpoint):
    tractogram = write_tractogram(tmp_path, reference, "trk")
    other = tmp_path / "other.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((12, 14, 10), dtype=np.float32), np.eye(4)), other)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="does not match the reference"):
        embed_tractogram(tractogram, str(other), out, checkpoint_path=checkpoint[0],
                         backend="cpu")
    assert not out.exists()


def test_unsupported_format_raises(tmp_path, reference, checkpoint):
    path = tmp_path / "bundle.txt"
    path.write_text("not a tractogram")
    with pytest.raises(ValueError, match="not supported"):
        embed_tractogram(path, str(reference), tmp_path / "out", checkpoint_path=checkpoint[0],
                         backend="cpu")


@pytest.mark.parametrize(
    "kwargs, match",
    [({"chunk_dim": 0}, "chunk_dim"), ({"workers": 0}, "workers"), ({"backend": "onnx"}, "backend")],
)
def test_invalid_arguments_raise(tmp_path, reference, checkpoint, kwargs, match):
    tractogram = write_tractogram(tmp_path, reference, "trk")
    with pytest.raises(ValueError, match=match):
        embed_tractogram(tractogram, out_path=tmp_path / "out", checkpoint_path=checkpoint[0],
                         **kwargs)


@pytest.mark.network
def test_embed_tractogram_with_released_checkpoint(tmp_path, reference):
    out = tmp_path / "out"
    embed_tractogram(write_tractogram(tmp_path, reference, "trk"), out_path=out, backend="cpu")
    embeddings = load_output(out / "bundle_with_embeddings.trx").data_per_streamline["embeddings"]
    assert np.asarray(embeddings).shape == (N_STREAMLINES, EMBEDDING_SIZE)
    assert np.isfinite(embeddings).all()
