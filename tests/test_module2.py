
import unittest
import tempfile
import hashlib
import json
import os

from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio.validator import validate_audio
from src.audio.preprocessor import preprocess_audio
from src.audio.metadata import (
    calculate_sha256,
    save_metadata
)
from src.audio.visualizer import generate_waveform

from scripts.run_preprocessing import run_pipeline


class TestModule2(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        # Create temporary testing folder
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name)

        cls.sample_rate = 44100
        cls.duration = 3

        # Generate synthetic audio signal
        time = np.arange(
            cls.sample_rate * cls.duration
        ) / cls.sample_rate

        signal = 0.4 * np.sin(
            2 * np.pi * 440 * time
        )

        # Generate stereo audio
        stereo = np.column_stack(
            (signal, signal * 0.8)
        )

        cls.original = cls.folder / "original.wav"
        cls.processed = cls.folder / "processed.wav"

        sf.write(
            cls.original,
            stereo,
            cls.sample_rate,
            subtype="PCM_16"
        )

        cls.original_hash = hashlib.sha256(
            cls.original.read_bytes()
        ).hexdigest()

        preprocess_audio(
            cls.original,
            cls.processed
        )

    @classmethod
    def tearDownClass(cls):

        # Remove temporary testing files
        cls.temp.cleanup()

    # TC01: Valid audio
    def test_01_valid_audio(self):

        result = validate_audio(self.original)

        self.assertEqual(
            result["status"], "valid"
        )

    # TC02: Missing file
    def test_02_missing_file(self):

        with self.assertRaises(
            (FileNotFoundError, ValueError)
        ):

            validate_audio(
                self.folder / "missing.wav"
            )

    # TC03: Unsupported format
    def test_03_unsupported_format(self):

        path = self.folder / "invalid.txt"
        path.write_text("Not an audio file")

        with self.assertRaises(ValueError):
            validate_audio(path)

    # TC04: Silent audio
    def test_04_silent_audio(self):

        path = self.folder / "silent.wav"

        sf.write(
            path,
            np.zeros(16000 * 3),
            16000
        )

        with self.assertRaises(ValueError):
            validate_audio(path)

    # TC05: Short audio
    def test_05_short_audio(self):

        path = self.folder / "short.wav"

        sf.write(
            path,
            np.ones(8000) * 0.2,
            16000
        )

        with self.assertRaises(ValueError):
            validate_audio(path)

    # TC06: Long audio
    def test_06_long_audio(self):

        path = self.folder / "long.wav"

        sf.write(
            path,
            np.ones(16000 * 61) * 0.2,
            16000
        )

        with self.assertRaises(ValueError):
            validate_audio(path)

    # TC07: Sample rate
    def test_07_sample_rate(self):

        info = sf.info(self.processed)

        self.assertEqual(
            info.samplerate, 16000
        )

    # TC08: Mono conversion
    def test_08_mono_conversion(self):

        info = sf.info(self.processed)

        self.assertEqual(info.channels, 1)

    # TC09: Normalization
    def test_09_normalization(self):

        audio, sr = sf.read(self.processed)

        peak = np.max(np.abs(audio))

        self.assertAlmostEqual(
            float(peak),
            0.95,
            places=3
        )

    # TC10: Audio encoding
    def test_10_encoding(self):

        info = sf.info(self.processed)

        self.assertEqual(
            info.subtype, "PCM_16"
        )

    # TC11: Duration preservation
    def test_11_duration(self):

        original = sf.info(self.original)
        processed = sf.info(self.processed)

        self.assertLessEqual(
            abs(original.duration -
                processed.duration),
            0.01
        )

    # TC12: SHA-256 fingerprint
    def test_12_sha256(self):

        actual = calculate_sha256(
            self.original
        )

        self.assertEqual(
            actual,
            self.original_hash
        )

    # TC13: Metadata generation
    def test_13_metadata(self):

        path = self.folder / "metadata.json"

        save_metadata(
            self.original,
            self.processed,
            path
        )

        self.assertTrue(path.exists())

        with open(
            path, "r", encoding="utf-8"
        ) as file:

            report = json.load(file)

        self.assertEqual(
            report["project"], "AURIS"
        )

        self.assertEqual(
            report["preprocessed_audio"]
                  ["sample_rate"],
            16000
        )

        self.assertTrue(
            report["comparison"]["hash_changed"]
        )

    # TC14: Waveform generation
    def test_14_waveform(self):

        path = self.folder / "waveform.png"

        generate_waveform(
            self.original,
            self.processed,
            path
        )

        self.assertTrue(path.exists())

        self.assertGreater(
            path.stat().st_size, 0
        )

        self.assertEqual(
            path.read_bytes()[:8],
            b"\x89PNG\r\n\x1a\n"
        )

    # TC15: Original audio protection
    def test_15_original_unchanged(self):

        current_hash = calculate_sha256(
            self.original
        )

        self.assertEqual(
            current_hash,
            self.original_hash
        )

    # TC16: Complete pipeline
    def test_16_complete_pipeline(self):

        previous_directory = Path.cwd()

        try:

            # Keep pipeline test outputs temporary
            os.chdir(self.folder)

            result = run_pipeline(self.original)

            self.assertEqual(
                result["status"], "success"
            )

            for key in [
                "processed",
                "metadata",
                "waveform"
            ]:

                self.assertTrue(
                    Path(result[key]).exists()
                )

            self.assertEqual(
                calculate_sha256(self.original),
                self.original_hash
            )

        finally:

            os.chdir(previous_directory)


if __name__ == "__main__":
    unittest.main(verbosity=2)
