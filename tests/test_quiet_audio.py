from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.utils.data import DataLoader

from instrunet.audio import SAMPLE_RATE
from instrunet.model import LABELS, ClipRow, Clips, analyze_track, clip_predictions


class ConfidentModel(nn.Module):
    def forward(self, features):
        return torch.full((len(features), len(LABELS)), 4.0)


class QuietAudioTest(unittest.TestCase):
    def test_silence_and_soft_audio_agree_in_clip_and_track_inference(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            t = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
            tone = np.sin(2 * np.pi * 220 * t)
            rows = []
            paths = []
            signals = [np.zeros_like(tone), 0.0001 * tone, 0.003 * tone]
            for index, samples in enumerate(signals):
                path = root / f"clip-{index}.wav"
                sf.write(path, samples, SAMPLE_RATE, subtype="FLOAT")
                paths.append(path)
                rows.append(ClipRow(path, set(), "fixture"))
            model = ConfidentModel()
            _, scores, _ = clip_predictions(
                model, DataLoader(Clips(rows), batch_size=3), nn.BCEWithLogitsLoss()
            )
            thresholds = dict.fromkeys(LABELS, 0.5)
            for index, path in enumerate(paths):
                result = analyze_track(path, model, "fixture", thresholds, 2)
                with self.subTest(index=index):
                    self.assertEqual(result["timeline"][0]["quiet"], index < 2)
                    self.assertEqual(list(result["timeline"][0]["scores"].values()), scores[index].tolist())
                    self.assertTrue(all(item["present"] == (index == 2) for item in result["instruments"].values()))

            track = root / "with-outro.wav"
            sf.write(track, np.concatenate([signals[2], signals[1]]), SAMPLE_RATE, subtype="FLOAT")
            result = analyze_track(track, model, "fixture", thresholds, 2)
            self.assertFalse(result["timeline"][0]["quiet"])
            self.assertTrue(result["timeline"][-1]["quiet"])
            self.assertTrue(all(value == 0 for value in result["timeline"][-1]["scores"].values()))
