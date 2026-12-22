import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from dipy.io.streamline import load_tractogram

from eclipse.backend import _common
from eclipse.backend.cpu import ECLIPSE
from eclipse.backend.tests.conftest import build_state_dict
from eclipse.cli import build_parser, main
from eclipse.fetcher import _released_checkpoints
from eclipse.inference import BACKENDS
from tests.test_inference import write_checkpoint
from tests.test_tractogram import write_tractogram

ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_SIZE = _common.get_model_config("latest")["embedding_size"]
OUTPUT = "bundle_with_embeddings.trx"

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


def run_cli(*args, answer=None):
    """Run ``python -m eclipse.cli`` in a subprocess, writing ``answer`` to its stdin."""
    return subprocess.run(
        [sys.executable, "-m", "eclipse.cli", *map(str, args)],
        input=answer,
        check=False,
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=120,
    )


def assert_usage_error(capsys, argv, match):
    """main(argv) exits with code 2 and prints ``match`` in the usage error."""
    with pytest.raises(SystemExit) as info:
        main([str(arg) for arg in argv])
    assert info.value.code == 2
    err = capsys.readouterr().err
    assert "eclipse-embed: error:" in err
    assert match in err


# ---------------------------------------------------------------- parser


def test_defaults():
    args = build_parser().parse_args(["bundle.trk", "out"])
    assert vars(args) == {
        "data_path": "bundle.trk",
        "out_path": "out",
        "which": "latest",
        "checkpoint_path": None,
        "reference": "same",
        "gpu": None,
        "backend": "webgpu",
        "chunk_dim": 5000,
        "workers": None,
        "per_point": False,
        "auto_yes": False,
        "verbose": False,
    }


def test_all_options():
    args = build_parser().parse_args([
        "bundle.tck", "out", "--which", "icpr_2026", "--checkpoint-path", "model.pth.tar",
        "--reference", "t1.nii.gz", "--gpu", "1", "--backend", "torch", "--chunk-dim", "50",
        "--workers", "4", "--per-point", "-y", "-v",
    ])
    assert vars(args) == {
        "data_path": "bundle.tck",
        "out_path": "out",
        "which": "icpr_2026",
        "checkpoint_path": "model.pth.tar",
        "reference": "t1.nii.gz",
        "gpu": 1,
        "backend": "torch",
        "chunk_dim": 50,
        "workers": 4,
        "per_point": True,
        "auto_yes": True,
        "verbose": True,
    }


def test_cuda_is_an_alias_of_gpu():
    assert build_parser().parse_args(["bundle.trk", "out", "--cuda", "2"]).gpu == 2


def test_long_forms_of_the_flags():
    args = build_parser().parse_args(["bundle.trk", "out", "--yes", "--verbose"])
    assert args.auto_yes and args.verbose


@pytest.mark.parametrize("which", ["latest", "LATEST", *_released_checkpoints, "ICPR_2026"])
def test_which_is_case_insensitive(which):
    assert build_parser().parse_args(["bundle.trk", "out", "--which", which]).which == which.lower()


@pytest.mark.parametrize("backend", BACKENDS)
def test_every_backend_is_accepted(backend):
    assert build_parser().parse_args(["bundle.trk", "out", "--backend", backend]).backend == backend


@pytest.mark.parametrize(
    "argv, match",
    [
        ([], "the following arguments are required: data_path, out_path"),
        (["bundle.trk"], "the following arguments are required: out_path"),
        (["bundle.trk", "out", "--backend", "onnx"], "invalid choice: 'onnx'"),
        (["bundle.trk", "out", "--which", "unknown"], "invalid choice: 'unknown'"),
        # custom weights need a config, which the command line cannot give
        (["bundle.trk", "out", "--which", "custom"], "invalid choice: 'custom'"),
        (["bundle.trk", "out", "--gpu", "first"], "invalid int value: 'first'"),
        (["bundle.trk", "out", "--chunk-dim", "1.5"], "invalid int value: '1.5'"),
        (["bundle.trk", "out", "--workers", "many"], "invalid int value: 'many'"),
    ],
)
def test_parser_errors(capsys, argv, match):
    assert_usage_error(capsys, argv, match)


def test_help(capsys):
    with pytest.raises(SystemExit) as info:
        main(["--help"])
    assert info.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith("usage: eclipse-embed")
    for option in ("--which", "--checkpoint-path", "--reference", "--gpu", "--cuda",
                   "--backend", "--chunk-dim", "--workers", "-y", "--yes", "-v", "--verbose"):
        assert option in out


# ---------------------------------------------------------------- checks before loading
# The checkpoint does not exist: each error must come before the one about it, and before the
# output folder is created.


@pytest.fixture
def missing_checkpoint(tmp_path):
    return tmp_path / "missing.pth.tar"


def test_missing_data_path(tmp_path, capsys, missing_checkpoint):
    out = tmp_path / "out"
    assert_usage_error(
        capsys,
        [tmp_path / "missing.trk", out, "--checkpoint-path", missing_checkpoint],
        "does not exist",
    )
    assert not out.exists()


def test_data_path_is_a_folder(tmp_path, capsys, missing_checkpoint):
    out = tmp_path / "out"
    assert_usage_error(capsys, [tmp_path, out, "--checkpoint-path", missing_checkpoint],
                       "is a folder")
    assert not out.exists()


@pytest.mark.parametrize(
    "option, match",
    [(["--chunk-dim", "0"], "chunk_dim"), (["--chunk-dim", "-3"], "chunk_dim"),
     (["--workers", "0"], "workers")],
)
def test_invalid_embedding_params(tmp_path, reference, capsys, missing_checkpoint, option, match):
    tractogram = write_tractogram(tmp_path, reference, "trk")
    out = tmp_path / "out"
    assert_usage_error(capsys, [tractogram, out, "--checkpoint-path", missing_checkpoint, *option],
                       match)
    assert not out.exists()


def test_cpu_backend_with_gpu(tmp_path, reference, capsys, missing_checkpoint):
    tractogram = write_tractogram(tmp_path, reference, "trk")
    out = tmp_path / "out"
    assert_usage_error(capsys, [tractogram, out, "--checkpoint-path", missing_checkpoint,
                                "--backend", "cpu", "--gpu", "0"], "--gpu cannot be used")
    assert not out.exists()


def test_tck_without_reference(tmp_path, reference, capsys, missing_checkpoint):
    tractogram = write_tractogram(tmp_path, reference, "tck")
    out = tmp_path / "out"
    assert_usage_error(capsys, [tractogram, out, "--checkpoint-path", missing_checkpoint],
                       "Reference")
    assert not out.exists()


@pytest.mark.parametrize("option", ["--checkpoint-path", "--reference"])
@pytest.mark.parametrize("folder", [False, True])
def test_option_is_not_a_file(tmp_path, reference, checkpoint, capsys, option, folder):
    tractogram = write_tractogram(tmp_path, reference, "trk")
    path = tmp_path / "wrong"
    if folder:
        path.mkdir()
    out = tmp_path / "out"
    # argparse keeps the last value of a repeated option
    assert_usage_error(capsys, [tractogram, out, "--checkpoint-path", checkpoint[0], option, path],
                       f"{path} does not exist or is not a file")
    assert not out.exists()


@pytest.mark.parametrize("option", ["--checkpoint-path", "--reference"])
def test_missing_file_reported_before_the_prompt(tmp_path, reference, capsys, option):
    # pytest's stdin raises if read: the prompt must not be reached
    tractogram = write_tractogram(tmp_path, reference, "trk")
    out = tmp_path / "out"
    out.mkdir()
    (out / OUTPUT).write_text("existing")
    assert_usage_error(capsys, [tractogram, out, option, tmp_path / "missing"], "does not exist")
    assert (out / OUTPUT).read_text() == "existing"


# ---------------------------------------------------------------- errors while embedding


def assert_run_error(capsys, argv, match):
    """main(argv) exits with code 1 and prints ``match`` in one line; returns all of stderr."""
    with pytest.raises(SystemExit) as info:
        main([str(arg) for arg in argv])
    assert info.value.code == 1
    err = capsys.readouterr().err
    last = err.strip().splitlines()[-1]
    assert last.startswith("eclipse-embed: error: ")
    assert match in last
    return err


def header_mismatch(tmp_path, reference, checkpoint):
    """Arguments with a reference whose header is not the one of the .trk file."""
    other = tmp_path / "other.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((12, 14, 10), dtype=np.float32), np.eye(4)), other)
    return [write_tractogram(tmp_path, reference, "trk"), tmp_path / "out",
            "--checkpoint-path", checkpoint[0], "--reference", other]


def test_header_mismatch(tmp_path, reference, checkpoint, capsys):
    argv = header_mismatch(tmp_path, reference, checkpoint)
    err = assert_run_error(capsys, argv, "does not match the reference")
    assert "Traceback" not in err
    assert not (tmp_path / "out").exists()


def test_verbose_shows_the_traceback(tmp_path, reference, checkpoint, capsys):
    argv = header_mismatch(tmp_path, reference, checkpoint)
    err = assert_run_error(capsys, [*argv, "-v"], "does not match the reference")
    assert "Traceback (most recent call last)" in err


def test_invalid_reference(tmp_path, reference, checkpoint, capsys):
    invalid = tmp_path / "invalid.nii.gz"
    invalid.write_text("not an image")
    tractogram = write_tractogram(tmp_path, reference, "tck")
    err = assert_run_error(capsys, [tractogram, tmp_path / "out", "--checkpoint-path",
                                    checkpoint[0], "--reference", invalid], "Error")
    assert "Traceback" not in err


def test_invalid_checkpoint(tmp_path, reference, capsys):
    invalid = tmp_path / "invalid.pth.tar"
    invalid.write_text("not a checkpoint")
    tractogram = write_tractogram(tmp_path, reference, "trk")
    err = assert_run_error(capsys, [tractogram, tmp_path / "out", "--checkpoint-path", invalid],
                           "is not a zip checkpoint")
    assert "Traceback" not in err
    assert not (tmp_path / "out").exists()


def test_checkpoint_of_another_model(tmp_path, reference, capsys):
    path = tmp_path / "other.pth.tar"
    write_checkpoint(path, {"model": {"weight": np.zeros(3, dtype=np.float32)}})
    tractogram = write_tractogram(tmp_path, reference, "trk")
    err = assert_run_error(capsys, [tractogram, tmp_path / "out", "--checkpoint-path", path],
                           "KeyError")
    assert "Traceback" not in err


# ---------------------------------------------------------------- runs


@pytest.mark.parametrize("ext", ["trk", "trx", "tck"])
def test_end_to_end(tmp_path, reference, checkpoint, ext):
    path, state_dict = checkpoint
    tractogram = write_tractogram(tmp_path, reference, ext)
    ref = str(reference) if ext == "tck" else "same"
    out = tmp_path / "out" / "nested"
    argv = [tractogram, out, "--checkpoint-path", path, "--chunk-dim", "2"]
    if ext == "tck":
        argv += ["--reference", reference]

    assert main([str(arg) for arg in argv]) is None

    assert sorted(p.name for p in out.iterdir()) == [OUTPUT]
    sft_out = load_tractogram(str(out / OUTPUT), "same")
    expected = ECLIPSE(state_dict).embed(load_tractogram(str(tractogram), ref).streamlines)
    np.testing.assert_allclose(sft_out.data_per_streamline["embeddings"], expected,
                               rtol=1e-5, atol=1e-5)


def test_per_point(tmp_path, reference, checkpoint):
    path, state_dict = checkpoint
    tractogram = write_tractogram(tmp_path, reference, "trk")
    out = tmp_path / "out"
    main([str(tractogram), str(out), "--checkpoint-path", str(path), "--per-point"])

    sft_out = load_tractogram(str(out / OUTPUT), "same")
    streamlines = load_tractogram(str(tractogram), "same").streamlines
    expected = ECLIPSE(state_dict).embed(streamlines, per_point=True)
    assert "embeddings" not in sft_out.data_per_streamline
    np.testing.assert_allclose(sft_out.data_per_point["embeddings"].get_data(), expected,
                               rtol=1e-5, atol=1e-5)


def test_workers_and_verbose(tmp_path, reference, checkpoint, capsys):
    tractogram = write_tractogram(tmp_path, reference, "trk")
    out = tmp_path / "out"
    main([str(tractogram), str(out), "--checkpoint-path", str(checkpoint[0]),
          "--chunk-dim", "2", "--workers", "3", "-v"])
    assert (out / OUTPUT).is_file()
    assert "Embedding data chunks" in capsys.readouterr().err  # the progress bar


def test_yes_overwrites_without_asking(tmp_path, reference, checkpoint):
    # pytest's stdin raises if read: -y must not ask
    out = tmp_path / "out"
    argv = ["--checkpoint-path", str(checkpoint[0]), "-y"]
    main([str(write_tractogram(tmp_path, reference, "trk", n=3)), str(out), *argv])
    main([str(write_tractogram(tmp_path, reference, "trk", n=5, seed=1)), str(out), *argv])
    assert len(load_tractogram(str(out / OUTPUT), "same").streamlines) == 5


# ---------------------------------------------------------------- existing output (subprocess)


@pytest.fixture
def existing_output(tmp_path, reference, checkpoint):
    """A first run with 3 streamlines, then a tractogram of 5 with the same name."""
    out = tmp_path / "out"
    main([str(write_tractogram(tmp_path, reference, "trk", n=3)), str(out),
          "--checkpoint-path", str(checkpoint[0])])
    tractogram = write_tractogram(tmp_path, reference, "trk", n=5, seed=1)
    return tractogram, out, checkpoint[0]


@pytest.mark.parametrize("answer", ["n\n", "no\n", "\n", "yep\n", ""])
def test_existing_output_kept(existing_output, answer):
    tractogram, out, path = existing_output
    before = (out / OUTPUT).read_bytes()

    result = run_cli(tractogram, out, "--checkpoint-path", path, answer=answer)

    assert result.returncode == 1, result.stderr
    assert "already exists" in result.stdout
    assert "was not overwritten" in result.stderr
    assert (out / OUTPUT).read_bytes() == before


@pytest.mark.parametrize("answer", ["y\n", "Y\n", "yes\n", "YES\n", " y \n"])
def test_existing_output_overwritten(existing_output, answer):
    tractogram, out, path = existing_output

    result = run_cli(tractogram, out, "--checkpoint-path", path, answer=answer)

    assert result.returncode == 0, result.stderr
    assert "already exists" in result.stdout
    assert len(load_tractogram(str(out / OUTPUT), "same").streamlines) == 5


def test_module_runs_as_a_script(tmp_path):
    result = run_cli(tmp_path / "missing.trk", tmp_path / "out")
    assert result.returncode == 2
    assert "does not exist" in result.stderr


@pytest.mark.network
def test_end_to_end_with_released_checkpoint(tmp_path, reference):
    out = tmp_path / "out"
    main([str(write_tractogram(tmp_path, reference, "trk")), str(out)])
    embeddings = load_tractogram(str(out / OUTPUT), "same").data_per_streamline["embeddings"]
    assert np.asarray(embeddings).shape[1] == EMBEDDING_SIZE
    assert np.isfinite(embeddings).all()
