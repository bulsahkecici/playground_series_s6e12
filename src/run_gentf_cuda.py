"""Run a configured GenTF fold on CUDA with restartable epoch checkpoints."""

import argparse
from pathlib import Path

from run_gentf_mps import run


COMPETITION_HASHES = {
    "train_sha256": "ea78fe32aa737b9408455a424ecf45865c3d67957989d47fd7713ed82016b784",
    "test_sha256": "224af40e82143ecb66cff90f9791b28f3b667c87d4b5fd8efe320af55b5869af",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args.bundle.resolve(), args.data_dir.resolve(), args.output_dir.resolve(), args.threads,
        device="cuda", data_hashes=COMPETITION_HASHES)


if __name__ == "__main__":
    main()
