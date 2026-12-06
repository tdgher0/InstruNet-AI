import csv
import json
from pathlib import Path
from shutil import copy2, copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf
from streamlit.testing.v1 import AppTest
import torch

from instrunet.audio import SAMPLE_RATE
from instrunet.network import LABELS, TARGETS, load_portfolio_model, portfolio_model

PROJECT = Path(__file__).resolve().parents[1]


def tone():
    seconds = np.arange(SAMPLE_RATE // 2) / SAMPLE_RATE
    return 0.2 * np.sin(2 * np.pi * 110 * seconds)


def run_cli(*arguments, succeeds=True):
    result = subprocess.run(
        [sys.executable, "-m", "instrunet", *map(str, arguments)],
        cwd=PROJECT, capture_output=True, text=True, encoding="utf-8", timeout=60,
    )
    if (result.returncode == 0) != succeeds:
        raise AssertionError(f"{result.args} returned {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result


class CliSmokeTest(unittest.TestCase):
    def test_incompatible_checkpoint_weights_have_an_actionable_error(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            torch.save({"weights": {}, "labels": TARGETS, "thresholds": [0.5, 0.5]}, checkpoint)
            with self.assertRaisesRegex(ValueError, "weights are incompatible"):
                load_portfolio_model(checkpoint)

    def test_train_and_evaluate_synthetic_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rows = {}
            for split in ("train", "validation", "test"):
                rows[split] = []
                signal = tone()
                for label, samples in (("positive", signal), ("negative", np.zeros_like(signal))):
                    audio = root / f"{split}-{label}.wav"
                    sf.write(audio, samples, SAMPLE_RATE)
                    target = "|".join(LABELS) if label == "positive" else ""
                    rows[split].append((audio.name, split, split, target))
            train_manifest = root / "train.csv"
            test_manifest = root / "test.csv"
            for path, entries in ((train_manifest, rows["train"] + rows["validation"]),
                                  (test_manifest, rows["test"])):
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("path", "source_id", "split", "labels"))
                    writer.writerows(entries)
            checkpoint = root / "trained.pt"
            run_cli("train", train_manifest, checkpoint, "--epochs", 1, "--batch-size", 2)
            result = run_cli("evaluate", test_manifest, checkpoint, "--by-song")
            self.assertIn("2 clips from 1 songs", result.stdout)

    def test_studio_and_cli_exports(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            copy2(PROJECT / "app.py", root)
            for name in ("app_pages", "assets"):
                copytree(PROJECT / name, root / name)
            checkpoint = root / "models" / "bass-drums-benchmark-v2" / "model.pt"
            checkpoint.parent.mkdir(parents=True)
            with torch.no_grad():
                model = portfolio_model()
                for parameter in model.parameters():
                    parameter.zero_()
                model[-1].bias.copy_(torch.tensor([1.0, -1.0]))
            torch.save({"weights": model.state_dict(), "labels": TARGETS, "thresholds": [0.5, 0.5]},
                       checkpoint)

            app = AppTest.from_file(root / "app.py", default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.title[0].value, "InstruNet AI")
            app.switch_page("app_pages/analyze.py").run()
            for extension in ("wav", "mp3"):
                audio = root / f"sample.{extension}"
                sf.write(audio, tone(), SAMPLE_RATE)
                output = root / extension
                run_cli("analyze", audio, checkpoint, output, "--bass-drums")
                expected = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
                self.assertTrue(expected["instruments"]["bass"]["present"])
                self.assertFalse(expected["instruments"]["drums"]["present"])
                self.assertTrue((output / "analysis.pdf").read_bytes().startswith(b"%PDF"))

                app.file_uploader[0].upload(audio.name, audio.read_bytes()).run()
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                result, pdf = app.session_state["studio_result"]
                self.assertEqual(result, expected)
                self.assertTrue(pdf.startswith(b"%PDF"))
                self.assertEqual(len(app.get("download_button")), 2)
                app.slider[0].set_value((0.1, 0.4)).run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get("vega_lite_chart")), 1)
                self.assertEqual(len(app.dataframe[0].value), 1)

            invalid = root / "wrong-format.wav"
            invalid.write_bytes((root / "sample.mp3").read_bytes())
            failure = run_cli("analyze", invalid, checkpoint, root / "invalid-report",
                              "--bass-drums", succeeds=False)
            self.assertIn("format must match", failure.stderr)
            self.assertFalse((root / "invalid-report").exists())

            checkpoint.write_bytes(b"invalid checkpoint")
            failure = run_cli("analyze", audio, checkpoint, root / "invalid-checkpoint",
                              "--bass-drums", succeeds=False)
            self.assertIn("Could not read the checkpoint", failure.stderr)
            self.assertNotIn("Traceback", failure.stderr)
            self.assertFalse((root / "invalid-checkpoint").exists())
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertIn("Could not read the checkpoint", app.error[0].value)
            self.assertNotIn("studio_result", app.session_state)
