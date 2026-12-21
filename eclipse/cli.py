"""Command line interface: ``eclipse-embed``.

All the arguments are checked before the checkpoint is downloaded or the tractogram is read.
Argument errors exit with code 2. Refusing to overwrite an existing output and errors while
embedding exit with code 1; the traceback of these errors is printed only with ``--verbose``.
"""

import argparse
import os
import sys
import traceback

from .fetcher import _released_checkpoints
from .inference import (
    BACKENDS,
    check_embedding_params,
    check_reference,
    embed_tractogram,
    get_output_path,
)


def build_parser():
    """The argument parser of ``eclipse-embed``."""
    parser = argparse.ArgumentParser(
        prog="eclipse-embed",
        description="Embed the streamlines of a tractogram with ECLIPSE and save them, with the "
                    "streamlines, in <out_path>/<name>_with_embeddings.trx.",
    )

    parser.add_argument("data_path",
                        help="Path of the tractogram to embed (.trk, .trx or .tck)")

    parser.add_argument("out_path",
                        help="Folder where the output is saved; created if needed")

    parser.add_argument("--which",
                        help="Release that gives the checkpoint and the architecture, "
                             "case insensitive (default: latest)",
                        type=str.lower, choices=["latest", *_released_checkpoints],
                        default="latest", dest="which")

    parser.add_argument("--checkpoint-path",
                        help="Path of a checkpoint to use instead of downloading the released one. "
                             "It must have the architecture of --which; for other architectures, "
                             "use the Python functions with a config",
                        default=None, dest="checkpoint_path")

    parser.add_argument("--reference",
                        help="Reference T1 used to load the tractograms. "
                             "Required for tck format, optional with trk or trx.",
                        dest="reference", default="same")

    parser.add_argument("--gpu", "--cuda",
                        help="Index of the GPU to use for embedding. "
                             "With the webgpu backend 0 is the most powerful one, "
                             "with the torch backend it is the CUDA device index. "
                             "If not given, the CPU is used",
                        type=int, default=None, dest="gpu")

    parser.add_argument("--backend",
                        help="Implementation of the model: webgpu (default; no PyTorch needed), "
                             "torch (the original PyTorch model, "
                             "runs with CUDA on the GPU; needs torch and torch_geometric) "
                             "or cpu (NumPy only, cannot be used with --gpu)",
                        choices=BACKENDS, default="webgpu", dest="backend")

    parser.add_argument("--chunk-dim",
                        help="Number of streamlines embedded at once "
                             "(lower it if you run out of memory)",
                        type=int, default=5000, dest="chunk_dim")

    parser.add_argument("--workers",
                        help="Number of workers used to embed the streamlines",
                        type=int, default=None, dest="workers")

    parser.add_argument("--per-point",
                        help="Save the embedding of each point instead of their average over each "
                             "streamline (the output is much larger)",
                        action="store_true", dest="per_point")

    parser.add_argument("-y", "--yes",
                        help="Overwrite the output file if it already exists, without asking",
                        action="store_true", dest="auto_yes")

    parser.add_argument("-v", "--verbose",
                        help="Show the progress and what the model runs on, "
                             "and the full traceback of an error",
                        action="store_true", dest="verbose")

    return parser


def _confirm_overwrite(path):
    """Ask whether to overwrite ``path``: only ``y`` and ``yes`` accept, no input refuses."""
    try:
        answer = input(f"{path} already exists. Do you want to overwrite it? (y/n) ")
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def main(argv=None):
    """Run ``eclipse-embed`` with ``argv`` (default: the command line arguments)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not os.path.exists(args.data_path):
        parser.error(f"The data path {args.data_path} does not exist. "
                     "Please check for any typos in the provided path")
    if os.path.isdir(args.data_path):
        parser.error(f"The provided path {args.data_path} is a folder. "
                     "Please provide the path of a specific tractogram")

    if args.backend == "cpu" and args.gpu is not None:
        parser.error("--gpu cannot be used with --backend cpu")

    try:
        check_embedding_params(args.chunk_dim, args.workers)
        check_reference(args.data_path, args.reference)
    except ValueError as error:
        parser.error(str(error))

    if args.checkpoint_path is not None and not os.path.isfile(args.checkpoint_path):
        parser.error(f"The checkpoint {args.checkpoint_path} does not exist or is not a file")
    if args.reference != "same" and not os.path.isfile(args.reference):
        parser.error(f"The reference {args.reference} does not exist or is not a file")

    out_path_full = get_output_path(args.data_path, args.out_path)
    ask = os.path.exists(out_path_full) and not args.auto_yes
    if ask and not _confirm_overwrite(out_path_full):
        print(f"{out_path_full} was not overwritten: choose another output folder, "
              "or pass -y to overwrite it.", file=sys.stderr)
        sys.exit(1)

    try:
        embed_tractogram(
            args.data_path,
            reference=args.reference,
            out_path=args.out_path,
            checkpoint_path=args.checkpoint_path,
            which=args.which,
            config=None,
            backend=args.backend,
            gpu=args.gpu,
            verbose=args.verbose,
            chunk_dim=args.chunk_dim,
            workers=args.workers,
            per_point=args.per_point,
        )
    except Exception as error:  # noqa: BLE001 (any error ends in one line, not a traceback)
        if args.verbose:
            traceback.print_exc()
        print(f"{parser.prog}: error: {type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
