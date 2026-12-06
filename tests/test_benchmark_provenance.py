import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from instrunet.compare_checkpoints import compare
from instrunet.full_track_benchmark import benchmark
from instrunet.network import load_portfolio_model, portfolio_model
from instrunet.training.provenance import bind_legacy_evaluation, load_bound_evaluation
from instrunet.training.stem_splits import recorded_splits
from instrunet.training.stem_training import write_candidate


class BenchmarkProvenanceTest(unittest.TestCase):
    def test_training_export_records_the_saved_checkpoint_hash(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "candidate"
            write_candidate(output, portfolio_model(), [0.5, 0.5], {"splits": {}})
            checkpoint = output / "model.pt"
            _, digest, _, _ = load_portfolio_model(checkpoint)
            report = load_bound_evaluation(checkpoint, digest)
            self.assertEqual(report["checkpoint_sha256"], digest)

    def test_both_benchmarks_reject_a_different_archive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive_path = root / "stems.zip"
            with ZipFile(archive_path, "w") as archive:
                for stem in ("bass", "drums", "vocals", "other"):
                    archive.writestr(f"stems/test/{stem}.wav", "fixture with a different fingerprint")
            (root / "evaluation.json").write_text(json.dumps({
                "checkpoint_sha256": "1" * 64,
                "archive_member_fingerprint": "expected",
                "windows_per_song_cap": 24,
                "splits": {"train": ["train"], "validation": ["validation"], "test": ["test"]},
            }), encoding="utf-8")
            split = root / "full-track.json"
            split.write_text(json.dumps({
                "checkpoint_sha256": "1" * 64,
                "song_results": {"validation": {"calibration": {}}},
            }), encoding="utf-8")
            checkpoint = root / "model.pt"
            loaded = (None, "1" * 64, {}, 1)
            with patch("instrunet.compare_checkpoints.load_portfolio_model", return_value=loaded):
                with self.assertRaisesRegex(ValueError, "supplied dataset archive does not match"):
                    compare(archive_path, checkpoint, checkpoint, split, 0.25)
            with patch("instrunet.full_track_benchmark.load_portfolio_model", return_value=loaded):
                with self.assertRaisesRegex(ValueError, "supplied dataset archive does not match"):
                    benchmark(archive_path, checkpoint, root / "report.json", 1)

    def test_checkpoint_mismatch_fails_before_either_benchmark_reads_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.pt"
            checkpoint.with_name("evaluation.json").write_text(
                json.dumps({"checkpoint_sha256": "1" * 64}), encoding="utf-8",
            )
            loaded = (None, "2" * 64, {}, 1)
            with patch("instrunet.compare_checkpoints.load_portfolio_model", return_value=loaded):
                with self.assertRaisesRegex(ValueError, "checkpoint SHA-256 does not match"):
                    compare(root / "missing.zip", checkpoint, checkpoint, root / "missing.json", 0.25)
            with patch("instrunet.full_track_benchmark.load_portfolio_model", return_value=loaded):
                with self.assertRaisesRegex(ValueError, "checkpoint SHA-256 does not match"):
                    benchmark(root / "missing.zip", checkpoint, root / "report.json", 1)

    def test_legacy_binding_requires_the_trusted_checksum_and_never_rebinds(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            checkpoint.write_bytes(b"original")
            evaluation = checkpoint.with_name("evaluation.json")
            evaluation.write_text('{"splits": {}}', encoding="utf-8")
            expected = sha256(b"original").hexdigest()
            with self.assertRaisesRegex(ValueError, "no checkpoint SHA-256"):
                load_bound_evaluation(checkpoint, expected)
            with self.assertRaisesRegex(ValueError, "trusted SHA-256 does not match"):
                bind_legacy_evaluation(checkpoint, "0" * 64)
            self.assertEqual(json.loads(evaluation.read_text()), {"splits": {}})
            bind_legacy_evaluation(checkpoint, expected)
            self.assertEqual(load_bound_evaluation(checkpoint, expected)["checkpoint_sha256"], expected)
            checkpoint.write_bytes(b"replacement")
            replacement = sha256(b"replacement").hexdigest()
            with self.assertRaisesRegex(ValueError, "already bound"):
                bind_legacy_evaluation(checkpoint, replacement)

    def test_recorded_splits_preserve_order_and_reject_overlap(self):
        tracks = {"a": {}, "b": {}, "c": {}, "d": {}}
        report = {"archive_member_fingerprint": "match", "windows_per_song_cap": 24,
                  "splits": {"train": ["b", "a"], "validation": ["c"], "test": ["d"]}}
        self.assertEqual(recorded_splits(tracks, "match", report, 24)["train"], ["b", "a"])
        report["splits"]["test"] = ["a"]
        with self.assertRaisesRegex(ValueError, "must be disjoint"):
            recorded_splits(tracks, "match", report, 24)
