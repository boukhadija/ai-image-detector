"""Tests for the local detector-result support helper."""

from __future__ import annotations

import unittest

from app.support import answer_support


def sample_result(
    decision: str = "fake",
    p_fake: float = 0.82,
    min_side: int = 480,
    sharpness: float = 150,
) -> dict:
    return {
        "decision": decision,
        "p_fake": p_fake,
        "scores": {"clip": 0.8, "npr": 0.86},
        "crops": [{"p_fake": 0.7}, {"p_fake": 0.9}, {"p_fake": 0.4}],
        "checks": {
            "min_side": min_side,
            "min_side_needed": 128,
            "sharpness": sharpness,
            "blur_cut": 120,
            "confidence_band": 0.08,
        },
    }


class SupportAnswerTests(unittest.TestCase):
    def test_score_explanation_uses_model_score_and_components(self):
        answer = answer_support("What does this score mean?", sample_result())
        self.assertIn("82.0% fake", answer)
        self.assertIn("CLIP component", answer)
        self.assertIn("NPR component", answer)
        self.assertIn("not proof", answer)

    def test_explanation_reports_crop_agreement_without_claiming_pixel_cause(self):
        answer = answer_support("Why this result?", sample_result())
        self.assertIn("2 scored at least 50% fake", answer)
        self.assertIn("does not provide pixel-level feature attribution", answer)

    def test_quality_verdicts_use_actual_thresholds(self):
        too_small = answer_support(
            "Why this verdict?", sample_result("too small", min_side=90)
        )
        too_blurry = answer_support(
            "Why this verdict?", sample_result("too blurry", sharpness=75)
        )
        cannot_tell = answer_support(
            "Why this verdict?", sample_result("can't tell", p_fake=0.54)
        )
        self.assertIn("90 px", too_small)
        self.assertIn("128 px minimum", too_small)
        self.assertIn("75.0", too_blurry)
        self.assertIn("120.0 cutoff", too_blurry)
        self.assertIn("inside its 8.0-point uncertainty band", cannot_tell)

    def test_question_validation(self):
        with self.assertRaisesRegex(ValueError, "Enter a question"):
            answer_support(" ", sample_result())
        with self.assertRaisesRegex(ValueError, "500 characters"):
            answer_support("x" * 501, sample_result())


if __name__ == "__main__":
    unittest.main()
