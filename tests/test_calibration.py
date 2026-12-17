"""Headless tests for calibration storage and persistence.

No camera, no MediaPipe models, no display: every baseline here is synthetic.
Run from the repository root with:

    python -m unittest discover -s tests
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import its_giving_v2 as v2  # noqa: E402


def sample_baseline():
    mean = {"jawOpen": 0.08, "eyeSquintLeft": 0.10, "turn_signed": -0.02}
    sigma = {"jawOpen": 0.03, "eyeSquintLeft": 0.02, "turn_signed": 0.015}
    return v2.Baseline(mean, sigma, 210, "2026-01-02 03:04")


class _FakeFace:
    """The two attributes Collector.add() reads."""

    def __init__(self, jaw, turn):
        self.bs = {"jawOpen": jaw, "eyeSquintLeft": 0.10}
        self.turn_signed = turn


class RoundTripTest(unittest.TestCase):
    def test_saved_baseline_loads_back_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, v2.CALIB_FILE)
            original = sample_baseline()
            original.save(path)
            loaded = v2.Baseline.load(path)

        self.assertFalse(loaded.generic)
        self.assertEqual(loaded.mean, original.mean)
        self.assertEqual(loaded.sigma, original.sigma)
        self.assertEqual(loaded.samples, original.samples)
        self.assertEqual(loaded.made, original.made)

    def test_loaded_baseline_still_scores_expressions(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, v2.CALIB_FILE)
            sample_baseline().save(path)
            loaded = v2.Baseline.load(path)

        # 0.14 is 0.06 above a mean of 0.08 with a sigma of 0.03.
        self.assertAlmostEqual(loaded.z("jawOpen", 0.14), 2.0)

    def test_collector_output_round_trips(self):
        """Whatever --calibrate produces must be a file load() accepts."""
        col = v2.Collector()
        for i in range(v2.CALIB_MIN_SAMPLES):
            col.add(_FakeFace(0.08 + 0.01 * (i % 3), -0.02 + 0.002 * (i % 5)))
        produced = col.finish()

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, v2.CALIB_FILE)
            produced.save(path)
            loaded = v2.Baseline.load(path)

        self.assertFalse(loaded.generic)
        self.assertEqual(loaded.mean, produced.mean)
        self.assertEqual(loaded.sigma, produced.sigma)
        self.assertEqual(loaded.samples, v2.CALIB_MIN_SAMPLES)

    def test_save_creates_the_file_when_none_exists(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, v2.CALIB_FILE)
            sample_baseline().save(path)
            self.assertTrue(os.path.isfile(path))
            self.assertEqual(os.listdir(d), [v2.CALIB_FILE])

    def test_version_one_file_without_optional_fields_loads(self):
        """The format is unchanged: a bare version 1 file is still readable."""
        text = '{"version": 1, "mean": {"jawOpen": 0.1}, "sigma": {"jawOpen": 0.03}}'
        loaded = self.load_text(text)
        self.assertFalse(loaded.generic)
        self.assertEqual(loaded.mean, {"jawOpen": 0.1})
        self.assertEqual(loaded.samples, 0)
        self.assertIsNone(loaded.made)

    def test_unusable_metadata_is_tolerated(self):
        text = ('{"version": 1, "mean": {"jawOpen": 0.1}, "sigma": {"jawOpen": 0.03},'
                ' "samples": "many", "made": 5}')
        loaded = self.load_text(text)
        self.assertFalse(loaded.generic)
        self.assertEqual(loaded.samples, 0)
        self.assertIsNone(loaded.made)

    def load_text(self, text):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, v2.CALIB_FILE)
            with open(path, "w") as fh:
                fh.write(text)
            return v2.Baseline.load(path)


class LoadFallbackTest(unittest.TestCase):
    """Every unusable file must give the generic baseline, never an exception."""

    def assert_generic(self, text):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, v2.CALIB_FILE)
            with open(path, "w") as fh:
                fh.write(text)
            loaded = v2.Baseline.load(path)
        self.assertTrue(loaded.generic)
        self.assertEqual(loaded.mean, {})
        # The generic path must still score a channel without dividing by zero.
        self.assertAlmostEqual(loaded.z("jawOpen", v2.GENERIC_MEAN["jawOpen"]), 0.0)

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            loaded = v2.Baseline.load(os.path.join(d, v2.CALIB_FILE))
        self.assertTrue(loaded.generic)

    def test_unreadable_path(self):
        with tempfile.TemporaryDirectory() as d:
            loaded = v2.Baseline.load(d)  # a directory, not a file
        self.assertTrue(loaded.generic)

    def test_invalid_json_syntax(self):
        self.assert_generic('{"version": 1, "mean": {"jawOpen": 0.1}')

    def test_empty_file(self):
        self.assert_generic("")

    def test_valid_json_of_the_wrong_shape(self):
        for text in ("[]", '"calibration"', "42", "null", "true"):
            with self.subTest(text=text):
                self.assert_generic(text)

    def test_wrong_version(self):
        self.assert_generic('{"version": 2, "mean": {"jawOpen": 0.1}, "sigma": {"jawOpen": 0.03}}')
        self.assert_generic('{"mean": {"jawOpen": 0.1}, "sigma": {"jawOpen": 0.03}}')
        self.assert_generic('{"version": true, "mean": {"jawOpen": 0.1}, "sigma": {"jawOpen": 0.03}}')
        self.assert_generic('{"version": "1", "mean": {"jawOpen": 0.1}, "sigma": {"jawOpen": 0.03}}')

    def test_mean_missing_or_empty(self):
        self.assert_generic('{"version": 1, "sigma": {"jawOpen": 0.03}}')
        self.assert_generic('{"version": 1, "mean": {}, "sigma": {}}')
        self.assert_generic('{"version": 1, "mean": null}')

    def test_mean_not_an_object(self):
        self.assert_generic('{"version": 1, "mean": [0.1, 0.2], "sigma": {"jawOpen": 0.03}}')

    def test_mean_values_not_numbers(self):
        for value in ('"0.1"', "null", "true", "[0.1]", "{}"):
            with self.subTest(value=value):
                self.assert_generic(
                    '{"version": 1, "mean": {"jawOpen": %s}, "sigma": {"jawOpen": 0.03}}' % value)

    def test_non_finite_means(self):
        for value in ("NaN", "Infinity", "-Infinity", "1e999", str(10 ** 400)):
            with self.subTest(value=value):
                self.assert_generic(
                    '{"version": 1, "mean": {"jawOpen": %s}, "sigma": {"jawOpen": 0.03}}' % value)

    def test_sigma_not_an_object(self):
        self.assert_generic('{"version": 1, "mean": {"jawOpen": 0.1}, "sigma": [0.03]}')

    def test_non_positive_sigma(self):
        for value in ("0", "-0.03", "-1"):
            with self.subTest(value=value):
                self.assert_generic(
                    '{"version": 1, "mean": {"jawOpen": 0.1}, "sigma": {"jawOpen": %s}}' % value)

    def test_non_finite_sigma(self):
        for value in ("NaN", "Infinity"):
            with self.subTest(value=value):
                self.assert_generic(
                    '{"version": 1, "mean": {"jawOpen": 0.1}, "sigma": {"jawOpen": %s}}' % value)

    def test_sigma_values_not_numbers(self):
        for value in ('"0.03"', "null", "false"):
            with self.subTest(value=value):
                self.assert_generic(
                    '{"version": 1, "mean": {"jawOpen": 0.1}, "sigma": {"jawOpen": %s}}' % value)

    def test_mean_channel_without_a_sigma(self):
        self.assert_generic('{"version": 1, "mean": {"jawOpen": 0.1}, "sigma": {}}')

    def test_partially_written_file(self):
        self.assert_generic('{"version": 1, "made": "2026-01-02 03:04", "samples": 210, "mean": {"jawOp')


class FailedSaveTest(unittest.TestCase):
    """A save that fails must leave the file that was already there usable."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, v2.CALIB_FILE)
        sample_baseline().save(self.path)
        with open(self.path, "rb") as fh:
            self.before = fh.read()

    def assert_previous_calibration_intact(self):
        with open(self.path, "rb") as fh:
            self.assertEqual(fh.read(), self.before)
        loaded = v2.Baseline.load(self.path)
        self.assertFalse(loaded.generic)
        self.assertEqual(loaded.mean["jawOpen"], 0.08)
        self.assertEqual(loaded.samples, 210)
        # The temporary file must not be left lying around.
        self.assertEqual(os.listdir(self.tmp.name), [v2.CALIB_FILE])

    def test_rename_failure(self):
        newer = v2.Baseline({"jawOpen": 0.5}, {"jawOpen": 0.05}, 99, "later")
        with mock.patch.object(v2.os, "replace", side_effect=OSError(28, "No space left on device")):
            with self.assertRaises(OSError):
                newer.save(self.path)
        self.assert_previous_calibration_intact()

    def test_partial_write_failure(self):
        def half_a_file(payload, fh, **kwargs):
            fh.write('{"version": 1, "mean": {"jawOp')
            raise OSError(28, "No space left on device")

        newer = v2.Baseline({"jawOpen": 0.5}, {"jawOpen": 0.05}, 99, "later")
        with mock.patch.object(v2.json, "dump", side_effect=half_a_file):
            with self.assertRaises(OSError):
                newer.save(self.path)
        self.assert_previous_calibration_intact()

    def test_unserialisable_baseline(self):
        broken = v2.Baseline({"jawOpen": object()}, {"jawOpen": 0.05}, 10, "later")
        with self.assertRaises(TypeError):
            broken.save(self.path)
        self.assert_previous_calibration_intact()

    def test_interrupted_save(self):
        newer = v2.Baseline({"jawOpen": 0.5}, {"jawOpen": 0.05}, 99, "later")
        with mock.patch.object(v2.os, "replace", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                newer.save(self.path)
        self.assert_previous_calibration_intact()


class RepositoryHygieneTest(unittest.TestCase):
    def test_generated_calibration_is_ignored(self):
        with open(os.path.join(HERE, ".gitignore")) as fh:
            entries = {line.strip() for line in fh
                       if line.strip() and not line.strip().startswith("#")}
        self.assertIn(v2.CALIB_FILE, entries)


if __name__ == "__main__":
    unittest.main()
