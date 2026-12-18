"""Command line interface: ``eclipse-embed``.

All the arguments are checked before the checkpoint is downloaded or the tractogram is read.
Argument errors exit with code 2; refusing to overwrite an existing output exits with code 1.
"""

import argparse
import os
import sys

from .inference import check_embedding_params, check_reference, embed_tractogram, get_output_path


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
                        help="Name of the release used to fetch the checkpoint (default: latest)",
                        default="latest", dest="which")

    parser.add_argument("--checkpoint-path",
                        help="Path of a checkpoint to use instead of downloading the released one",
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
                        help="Implementation of the model: webgpu (no PyTorch needed) "
                             "or torch (the original PyTorch model, "
                             "runs with CUDA on the GPU; needs torch and torch_geometric)",
                        choices=["webgpu", "torch"], default="webgpu", dest="backend")

    parser.add_argument("--chunk-dim",
                        help="Number of streamlines embedded at once "
                             "(lower it if you run out of memory)",
                        type=int, default=10000, dest="chunk_dim")

    parser.add_argument("--workers",
                        help="Number of workers used to embed the streamlines",
                        type=int, default=None, dest="workers")

    parser.add_argument("-y",
                        help="Overwrite the output file if it already exists, without asking",
                        action="store_true", dest="auto_yes")

    parser.add_argument("-v",
                        help="Verbose output",
                        action="store_true", dest="verbose")

    return parser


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

    try:
        check_embedding_params(args.chunk_dim, args.workers)
        check_reference(args.data_path, args.reference)
    except ValueError as error:
        parser.error(str(error))

    out_path_full = get_output_path(args.data_path, args.out_path)
    if os.path.exists(out_path_full) and not args.auto_yes:
        answer = input(f"{out_path_full} already exists. Do you want to overwrite it? (y/n) ")
        if answer.lower() != "y" or answer.lower() == "yes":
            print(f"{out_path_full} was not overwritten: choose another output folder, "
                  "or pass -y to overwrite it.", file=sys.stderr)
            sys.exit(1)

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
    )


if __name__ == "__main__":
    main()
