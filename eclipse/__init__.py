"""Edge-Convolution Latent Inference for Brain Tractography Embedding.

Examples
--------
>>> import eclipse
>>> embeddings = eclipse.embed(streamlines)
>>> eclipse.embed_tractogram("bundle.trk", out_path="results")

PyTorch and wgpu are imported only when a model that needs them is loaded.
"""

from .inference import embed, embed_streamlines, embed_tractogram, load_model

__version__ = "0.1.0"

__all__ = ["embed", "embed_streamlines", "embed_tractogram", "load_model"]
