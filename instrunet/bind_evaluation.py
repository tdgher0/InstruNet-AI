"""Bind a legacy evaluation using an independently recorded checkpoint hash."""

import argparse
from pathlib import Path

from .training.provenance import bind_legacy_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("trusted_sha256", help="SHA-256 previously recorded for this report's checkpoint")
    args = parser.parse_args()
    try:
        bind_legacy_evaluation(args.checkpoint, args.trusted_sha256)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Verified evaluation binding in {args.checkpoint.with_name('evaluation.json')}")


if __name__ == "__main__":
    main()
