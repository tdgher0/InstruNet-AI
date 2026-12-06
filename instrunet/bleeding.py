"""Train and benchmark the bass/drums portfolio model using SDXDB23_Bleeding."""

import argparse
from pathlib import Path

import soundfile as sf

from .inference import analyze_bass_drums
from .network import TARGETS, load_portfolio_model, portfolio_model
from .training.stem_metrics import (
    calibrate, promotion_result, scores, select_validation_cutoffs, test_counts, test_sets,
)
from .training.stem_training import prototype
from .training.stems import (
    BASS_GAINS, STEMS, STEM_TO_MIX_RMS, clip_features, collect, inventory, quiet_bass_remix,
    reconstructed_audio,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--songs", type=int, help="Limit songs for a pilot")
    parser.add_argument("--splits-from", type=Path, help="Reuse train, validation, and test song IDs from an evaluation JSON")
    parser.add_argument("--windows", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--stem-omission", action="store_true", help="Include non-quiet stem-omission remixes")
    parser.add_argument("--baseline", type=Path, help="Compare an existing checkpoint on the same test examples")
    parser.add_argument("--reserve-full-tracks", type=Path,
                        help="Reuse the baseline clip test split and reserve the songs in this full-track report")
    parser.add_argument("--train-windows", type=int, help="Override the training-only window cap per song")
    parser.add_argument("--augment-quiet-bass", action="store_true",
                        help="Add training remixes with attenuated bass and preserved activity labels")
    args = parser.parse_args()
    try:
        prototype(args.archive, args.output, args.songs, args.windows, args.epochs,
                  args.stem_omission, args.baseline, args.reserve_full_tracks, args.train_windows,
                  args.augment_quiet_bass, args.splits_from)
    except (OSError, ValueError, sf.LibsndfileError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
