# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

First release of `eclipse-py`, the installable version of the inference code of
[ECLIPSE](https://github.com/FBK-NILab/ECLIPSE/tree/inference_only). It embeds each streamline of a tractogram into a
32-dimensional vector.

### Added

- Python functions `embed`, `embed_streamlines`, `embed_tractogram` and `load_model`, importable
  from `eclipse`.
- Command `eclipse-embed`, which embeds a `.trk`, `.trx` or `.tck` tractogram and saves a `.trx`
  file with the embeddings.
- Option to get one embedding per point instead of one per streamline: `per_point=True` in Python,
  `--per-point` on the command line.
- Three backends that give the same embeddings, up to rounding:
  - `webgpu` (default): NumPy on the CPU, WebGPU on the GPU. The GPU needs `eclipse-py[wgpu]`.
  - `cpu`: NumPy only.
  - `torch`: the original PyTorch model, on the CPU or with CUDA. Needs `eclipse-py[torch]`.
  - `eclipse-py[all]` installs the dependencies of every backend.
  - The code has been tested against the reference implementation in all versions (CPU-numpy, WebGPU, torch-CPU and torch-CUDA). All tests yielded a max difference lower than 1e-5, compatible with rounding errors of different matrix multiplication implementations. 
- Automatic download of the checkpoint released for ICPR 2026, from
  [Zenodo](https://doi.org/10.5281/zenodo.17981408). It is checked against its MD5 checksum and
  kept in `~/.eclipse`, or in the folder given by the `ECLIPSE_HOME` environment variable.
- Custom weights: `eclipse.fetcher.fetch_custom_weights` downloads them, and `which="custom"` with
  a `config` describes their architecture (from Python only).

[0.1.0]: https://github.com/FBK-NILab/ECLIPSE-PYPI/releases/tag/v0.1.0
