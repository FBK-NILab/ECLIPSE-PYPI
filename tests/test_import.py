import subprocess
import sys

import eclipse
from eclipse import inference


def test_version_is_set():
    assert eclipse.__version__


def test_public_api():
    assert set(eclipse.__all__) == {"embed", "embed_streamlines", "embed_tractogram", "load_model"}
    for name in eclipse.__all__:
        assert getattr(eclipse, name) is getattr(inference, name)


def test_import_does_not_load_the_optional_dependencies():
    # in a new process: the other tests may have imported them already
    code = ("import sys, eclipse; "
            "print([m for m in ('torch', 'torch_geometric', 'wgpu') if m in sys.modules])")
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True,
                            text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
