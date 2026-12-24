# ECLIPSE

**Edge-Convolution Latent Inference for Brain Tractography Embedding**

ECLIPSE embeds each streamline of a tractogram into a 32-dimensional vector, using a pretrained
model. This package, `eclipse-py`, contains the inference code only: it runs on the CPU or on the
GPU, does not need PyTorch, and downloads the model weights by itself.

## Installation

Python 3.12 or later is required.

```bash
pip install eclipse-py
```

This is enough to run on the CPU. The other options need an extra:

| Command | What it adds |
|---|---|
| `pip install "eclipse-py[wgpu]"` | GPU support through WebGPU, without PyTorch |
| `pip install "eclipse-py[torch]"` | The original PyTorch model, on the CPU or with CUDA |
| `pip install "eclipse-py[all]"` | Both of the above |

For a PyTorch build that matches your CUDA version, install PyTorch first, following the
[official instructions](https://pytorch.org/get-started/locally/).

To install the development version:

```bash
pip install "eclipse-py @ git+https://github.com/FBK-NILab/ECLIPSE-PYPI"
```

## Command line

```bash
eclipse-embed sub01.trk results
```

This writes `results/sub01_with_embeddings.trx`: the streamlines of the input, with their existing
data, plus the embeddings. The weights are downloaded the first time.

A `.tck` file does not store the space of its streamlines, so it needs a reference image, such as
the T1:

```bash
eclipse-embed sub01.tck results --reference sub01_T1.nii.gz
```

To run on the GPU:

```bash
eclipse-embed sub01.trk results --gpu 0
```

| Option | Default | Description |
|---|---|---|
| `--which` | `latest` | Released model to use: `latest` or `icpr_2026` |
| `--checkpoint-path` | | Checkpoint file to use instead of downloading the released one. It must have the architecture of `--which`; for other architectures, use the [Python functions](#weights) with a `config` |
| `--reference` | `same` | Reference image, required for `.tck` files |
| `--backend` | `webgpu` | `webgpu`, `cpu` or `torch`, see [Backends](#backends) |
| `--gpu`, `--cuda` | CPU | Index of the GPU to use |
| `--chunk-dim` | `5000` | Number of streamlines embedded at once |
| `--workers` | | Number of threads, used only on the CPU |
| `--per-point` | | Save one embedding per point instead of one per streamline, see [Embeddings of the points](#embeddings-of-the-points) |
| `-y`, `--yes` | | Overwrite an existing output without asking |
| `-v`, `--verbose` | | Show the progress, and the full traceback of an error |

## Python

### From a tractogram file

```python
import eclipse

sft = eclipse.embed_tractogram("sub01.trk", out_path="results")
embeddings = sft.data_per_streamline["embeddings"]  # shape (n_streamlines, 32)
```

This saves the same file as the command line, and returns it as a dipy `StatefulTractogram`.
Unlike the command line, it overwrites an existing output without asking.

### From streamlines in memory

```python
import eclipse
from dipy.io.streamline import load_tractogram

streamlines = load_tractogram("sub01.trk", "same").streamlines
embeddings = eclipse.embed(streamlines)  # NumPy array, shape (n_streamlines, 32)
```

`streamlines` can also be a list of arrays of shape `(n_points, 3)`, or one array of shape
`(n_streamlines, n_points, 3)` when they all have the same number of points. The coordinates must be in
RASMM (world coordinates, in millimeters), which is what `load_tractogram` gives by default. The
embeddings are in the order of the streamlines.

### Many tractograms

Load the model once, and use it for each tractogram:

```python
from pathlib import Path

import eclipse
import numpy as np
from dipy.io.streamline import load_tractogram

model = eclipse.load_model()  # load_model(gpu=0) for the GPU
for path in sorted(Path("dataset").glob("*/tractogram.trk")):
    streamlines = load_tractogram(str(path), "same").streamlines
    embeddings = eclipse.embed_streamlines(model, streamlines)
    np.save(path.with_name("embeddings.npy"), embeddings)
```

### Embeddings of the points

The embedding of a streamline is the average of the embeddings of its points. To get the embeddings
of the points themselves, pass `per_point=True` to `embed`, `embed_streamlines` or
`embed_tractogram`, or `--per-point` on the command line:

```python
embeddings = eclipse.embed(streamlines, per_point=True)  # shape (total number of points, 32)
```

The rows are the points of the first streamline, then those of the second, and so on. In a
tractogram, they are stored with the points instead of the streamlines:

```python
sft = eclipse.embed_tractogram("sub01.trk", out_path="results", per_point=True)
sft.data_per_point["embeddings"][0]          # first streamline, shape (n_points, 32)
sft.data_per_point["embeddings"].get_data()  # all of them, shape (total number of points, 32)
```

Each point takes 128 bytes, about ten times its coordinates, so the output can be very large. The
file has the same name as without the option: use another output folder to keep both.

## Backends

All the backends use the same weights and give the same embeddings, up to rounding.

| Backend | CPU | GPU | Extra |
|---|---|---|---|
| `webgpu` (default) | NumPy | [WebGPU](https://github.com/pygfx/wgpu-py): Vulkan, Metal or Direct3D 12 | `wgpu`, for the GPU only |
| `cpu` | NumPy | | none |
| `torch` | PyTorch | CUDA | `torch` |

Every backend runs on the CPU unless you choose a GPU, with `--gpu 0` or `gpu=0`. The index depends
on the backend: with `webgpu`, 0 is usually the most powerful GPU
(`eclipse.backend.wgpu.list_webgpu_adapters()` lists them); with `torch`, it is the CUDA index.

**NOTE**: by installing torch as a dependency with pip install eclipse[torch], the solver will not install CUDA
support. If you want to use torch with CUDA, follow [official instructions](https://pytorch.org/get-started/locally/). 
Be sure to choose a version of torch >= 2.8.0 and <2.16.0.

## Weights

The [released weights](https://doi.org/10.5281/zenodo.17981408) are downloaded from Zenodo the
first time they are needed, and kept in `~/.eclipse`. To use another folder, set the `ECLIPSE_HOME`
environment variable before importing the package.

`latest` will change when a new model is released. To always get the same embeddings, name the
model: `--which icpr_2026`, or `which="icpr_2026"` in Python.

To use your own weights, pass `which="custom"` with a `checkpoint_path` and a `config` that
describes the architecture. This is available from Python only; see
`help(eclipse.backend._common.get_model_config)` for the keys of `config`.

## Performance

- **Memory:** if you run out of memory, lower `--chunk-dim`. This does not change the embeddings.
  With `webgpu` on the GPU, the memory of the GPU does not depend on it, because each chunk is
  split further.
- **CPU:** `--workers N` embeds `N` chunks at the same time. Whether it is faster depends on your
  machine and data, so try it on one tractogram first.

## Citation

If you use ECLIPSE, please cite the [paper](https://doi.org/10.1007/978-3-032-39379-1_24):

```
Kostadinov, S., Ardino, P., Coletta, L., Zigiotto, L., Sarubbo, S., Petit, L., & Avesani, P. (2026, August). Edge-Convolution Latent Inference for Brain Tractography Embedding. In International Conference on Pattern Recognition (pp. 335-349). Cham: Springer Nature Switzerland.
```

```bibtex
@inproceedings{Kostadinov_2026,
  title     = {Edge-Convolution Latent Inference for Brain Tractography Embedding},
  author    = {Kostadinov, Samuel and Ardino, Pierfrancesco and Coletta, Ludovico and
               Zigiotto, Luca and Sarubbo, Silvio and Petit, Laurent and Avesani, Paolo},
  booktitle = {Pattern Recognition. ICPR 2026 International Workshops},
  publisher = {Springer Nature Switzerland},
  year      = {2026},
  pages     = {335--349},
  doi       = {10.1007/978-3-032-39379-1_24}
}
```

## Links

- [Changelog](https://github.com/FBK-NILab/ECLIPSE-PYPI/blob/main/CHANGELOG.md)
- [Issues](https://github.com/FBK-NILab/ECLIPSE-PYPI/issues)
- [Original ECLIPSE repository](https://github.com/FBK-NILab/ECLIPSE/tree/inference_only)

The code is released under the
[BSD 2-Clause license](https://github.com/FBK-NILab/ECLIPSE-PYPI/blob/main/LICENSE).
