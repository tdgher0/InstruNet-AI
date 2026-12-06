"""Command-line interface for training and instrument analysis."""

import argparse
from pathlib import Path

from soundfile import LibsndfileError

from .finetune import finetune
from .inference import analyze, analyze_bass_drums
from .network import LABELS
from .release_check import check_release
from .reports import write_pdf, write_reports
from .training.clips import evaluate, recalibrate, train


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m instrunet")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train and validate from a labeled clip manifest")
    training.add_argument("manifest", type=Path)
    training.add_argument("checkpoint", type=Path)
    training.add_argument("--epochs", type=int, default=10)
    training.add_argument("--batch-size", type=int, default=16)
    training.add_argument("--min-specificity", type=float, default=0.0,
                          help="Minimum validation true-negative rate for threshold fitting (0 to 1)")
    training.add_argument("--calibration-manifest", type=Path,
                          help="Fit thresholds on this subset of the manifest's validation clips")
    training.add_argument("--selection", choices=("loss", "balanced"), default="loss",
                          help="Select by loss or prioritize the weakest instrument's balanced accuracy")
    evaluation = commands.add_parser("evaluate", help="Measure clip-level scores on a test manifest")
    evaluation.add_argument("manifest", type=Path)
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--by-song", action="store_true", help="Include separate metrics for each song")
    evaluation.add_argument("--instrument", action="append", choices=LABELS, help="Evaluate only selected labels")
    adaptation = commands.add_parser("finetune-head", help="Adapt one instrument output with labeled recordings")
    adaptation.add_argument("manifest", type=Path)
    adaptation.add_argument("checkpoint", type=Path)
    adaptation.add_argument("output", type=Path)
    adaptation.add_argument("--instrument", choices=LABELS, required=True)
    adaptation.add_argument("--epochs", type=int, default=5)
    adaptation.add_argument("--min-recall", type=float, default=0.0,
                            help="Minimum song-averaged validation recall for the selected cutoff")
    gate = commands.add_parser("release-check", help="Check clip and full-track release criteria")
    gate.add_argument("clip_manifest", type=Path)
    gate.add_argument("track_manifest", type=Path)
    gate.add_argument("checkpoint", type=Path)
    gate.add_argument("--min-recall", type=float, required=True)
    gate.add_argument("--min-specificity", type=float, required=True)
    gate.add_argument("--min-tracks-per-class", type=int, required=True)
    gate.add_argument("--bass-drums", action="store_true", help="Use the two-instrument portfolio checkpoint")
    calibration = commands.add_parser("recalibrate", help="Fit selected cutoffs without retraining")
    calibration.add_argument("manifest", type=Path)
    calibration.add_argument("checkpoint", type=Path)
    calibration.add_argument("output", type=Path)
    calibration.add_argument("--instrument", action="append", choices=LABELS, required=True)
    calibration.add_argument("--min-specificity", type=float, default=0.0)
    analysis = commands.add_parser("analyze", help="Analyze a WAV or MP3 and write reports")
    analysis.add_argument("audio", type=Path)
    analysis.add_argument("checkpoint", type=Path)
    analysis.add_argument("output", type=Path, help="New output directory for the reports")
    analysis.add_argument("--bass-drums", action="store_true", help="Use the two-instrument portfolio checkpoint")
    args = parser.parse_args()
    try:
        if args.command == "train":
            train(args.manifest, args.checkpoint, args.epochs, args.batch_size,
                  args.min_specificity, args.calibration_manifest, args.selection)
            print(f"Saved {args.checkpoint}")
        elif args.command == "evaluate":
            evaluate(args.manifest, args.checkpoint, args.by_song, args.instrument or LABELS)
        elif args.command == "finetune-head":
            finetune(args.manifest, args.checkpoint, args.output, args.instrument, args.epochs, args.min_recall)
        elif args.command == "release-check":
            if not check_release(args.clip_manifest, args.track_manifest, args.checkpoint,
                                 args.min_recall, args.min_specificity, args.min_tracks_per_class, args.bass_drums):
                raise SystemExit(2)
        elif args.command == "recalibrate":
            recalibrate(args.manifest, args.checkpoint, args.output, args.instrument, args.min_specificity)
            print(f"Saved {args.output}")
        else:
            if args.output.exists():
                raise ValueError("Choose a new output directory.")
            analyzer = analyze_bass_drums if args.bass_drums else analyze
            result = analyzer(args.audio, args.checkpoint)
            write_reports(args.output, result)
            print(f"Saved JSON and PDF reports in {args.output}")
    except (OSError, ValueError, LibsndfileError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
