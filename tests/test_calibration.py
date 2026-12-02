"""Tests for validation-fitted temperature scaling and calibration metrics."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch

from src.calibration import (
    expected_calibration_error,
    fit_temperature_scaling,
    plot_reliability_diagram,
)


class CalibrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.logits = torch.tensor(
            [[8.0, -8.0], [-8.0, 8.0], [5.0, -5.0], [-5.0, 5.0]]
        )
        self.labels = torch.tensor([0, 1, 1, 0])

    def test_temperature_is_positive_and_fitted_on_validation_logits(self) -> None:
        temperature = fit_temperature_scaling(self.logits, self.labels)

        self.assertGreater(temperature, 0)
        uncalibrated_nll = torch.nn.functional.cross_entropy(
            self.logits, self.labels
        )
        calibrated_nll = torch.nn.functional.cross_entropy(
            self.logits / temperature, self.labels
        )
        self.assertLess(float(calibrated_nll), float(uncalibrated_nll))
        self.assertTrue(
            math.isfinite(
                expected_calibration_error(
                    self.logits, self.labels, temperature=temperature
                )
            )
        )

    def test_reliability_diagram_is_written(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "reliability.png"
            plot_reliability_diagram(
                self.logits,
                self.labels,
                output_path,
                temperature=2.0,
                n_bins=5,
            )

            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)

    def test_rejects_mismatched_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "matching logits"):
            expected_calibration_error(self.logits, torch.tensor([0, 1]))


if __name__ == "__main__":
    unittest.main()
