from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from instrunet.prepare_onair_guitar import mix_offset


class OnAirAlignmentTest(unittest.TestCase):
    def test_equal_length_files_can_have_an_offset(self):
        rate = 16000
        delay = rate // 4
        signals = np.random.default_rng(42).normal(0, 0.04, (2, rate * 3))
        mixed = np.concatenate((signals.sum(axis=0)[delay:], np.zeros(delay)))
        with TemporaryDirectory() as temp:
            files = [Path(temp) / f"{index}.wav" for index in range(3)]
            for path, waveform in zip(files, (mixed, *signals)):
                sf.write(path, waveform, rate, subtype="FLOAT")
            with sf.SoundFile(files[0]) as mix, sf.SoundFile(files[1]) as left, sf.SoundFile(files[2]) as right:
                self.assertAlmostEqual(mix_offset(mix, [left, right]) / rate, -0.25, delta=0.001)
