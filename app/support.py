"""Local, rule-based explanations for detector results."""

from __future__ import annotations

import math
from typing import Any


_DECISIONS = {"fake", "real", "can't tell", "too blurry", "too small"}


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Prediction result is missing a valid {label}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Prediction result is missing a valid {label}.")
    return number


def _result_summary(result: dict[str, Any]) -> tuple[str, float, dict[str, Any], dict[str, Any]]:
    decision = result.get("decision")
    if not isinstance(decision, str) or decision not in _DECISIONS:
        raise ValueError("Prediction result has an unsupported decision.")
    p_fake = _number(result.get("p_fake"), "fake score")
    if not 0 <= p_fake <= 1:
        raise ValueError("Prediction result has an out-of-range fake score.")
    checks = result.get("checks")
    scores = result.get("scores")
    if not isinstance(checks, dict) or not isinstance(scores, dict):
        raise ValueError("Prediction result is missing model checks or component scores.")
    return decision, p_fake, checks, scores


def answer_support(question: str, result: dict[str, Any]) -> str:
    """Answer common questions using only the supplied detector result."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a question for the support helper.")
    if len(question) > 500:
        raise ValueError("Questions must be 500 characters or fewer.")

    decision, p_fake, checks, scores = _result_summary(result)
    fake_percent = p_fake * 100
    real_percent = (1 - p_fake) * 100
    query = question.casefold()

    if any(word in query for word in ("score", "confidence", "probability", "percent")):
        reply = (
            f"The displayed score is {fake_percent:.1f}% fake and {real_percent:.1f}% real. "
            "It is the detector's calibrated model score for this input, not proof of the "
            "image's origin or a guarantee that it is correct. The detector averages "
            "predictions from image crops and applies its calibration settings."
        )
        clip = scores.get("clip")
        npr = scores.get("npr")
        if clip is not None:
            reply += f" The CLIP component scored fake at {_number(clip, 'CLIP score') * 100:.1f}%."
        if npr is not None:
            reply += f" The NPR component scored fake at {_number(npr, 'NPR score') * 100:.1f}%."
        crops = result.get("crops")
        if isinstance(crops, list) and crops:
            crop_scores = [
                _number(crop.get("p_fake"), "crop score")
                for crop in crops
                if isinstance(crop, dict)
            ]
            if crop_scores:
                fake_views = sum(score >= 0.5 for score in crop_scores)
                reply += (
                    f" {fake_views} of {len(crop_scores)} analysed crops scored at least "
                    f"50% fake, with crop scores ranging from {min(crop_scores) * 100:.1f}% "
                    f"to {max(crop_scores) * 100:.1f}%."
                )
        return reply

    if any(word in query for word in ("why", "reason", "explain", "wrong", "result")):
        if decision == "too small":
            measured = _number(checks.get("min_side"), "shortest side")
            required = _number(checks.get("min_side_needed"), "minimum side")
            return (
                f"The detector returned “too small” because the shortest image side is "
                f"{measured:.0f} px, below the {required:.0f} px minimum. Use a larger "
                "original image if available; enlarging a small image cannot restore lost detail."
            )
        if decision == "too blurry":
            sharpness = _number(checks.get("sharpness"), "sharpness")
            cutoff = _number(checks.get("blur_cut"), "sharpness threshold")
            return (
                f"The detector returned “too blurry” because its sharpness check is "
                f"{sharpness:.1f}, below the {cutoff:.1f} cutoff. Try the original, sharper "
                "image if you have it. This check is a quality gate, not evidence that the "
                "image is real or AI-generated."
            )
        if decision == "can't tell":
            band = _number(checks.get("confidence_band"), "confidence band")
            distance = abs(p_fake - 0.5)
            return (
                f"The detector returned “can't tell” because the fake score is only "
                f"{distance * 100:.1f} percentage points from 50%, inside its "
                f"{band * 100:.1f}-point uncertainty band. It avoids forcing a real/fake "
                "label when the model scores are too close."
            )

        crops = result.get("crops")
        crop_note = ""
        if isinstance(crops, list) and crops:
            crop_scores = [
                _number(crop.get("p_fake"), "crop score")
                for crop in crops
                if isinstance(crop, dict)
            ]
            if crop_scores:
                fake_views = sum(score >= 0.5 for score in crop_scores)
                crop_note = (
                    f" Across the {len(crop_scores)} analysed crops, {fake_views} scored "
                    f"at least 50% fake; their scores ranged from "
                    f"{min(crop_scores) * 100:.1f}% to {max(crop_scores) * 100:.1f}%."
                )
        return (
            f"The detector labelled this image “{decision}” with a {fake_percent:.1f}% "
            f"fake score. Its real/fake decision is based on the combined, calibrated "
            f"crop-model score and the configured uncertainty band.{crop_note} "
            "The detector does not provide pixel-level feature attribution, so it cannot "
            "identify a specific visual detail as the cause."
        )

    if any(word in query for word in ("small", "resolution", "size", "blurry", "blur")):
        measured = _number(checks.get("min_side"), "shortest side")
        required = _number(checks.get("min_side_needed"), "minimum side")
        sharpness = _number(checks.get("sharpness"), "sharpness")
        cutoff = _number(checks.get("blur_cut"), "sharpness threshold")
        return (
            f"Image checks: shortest side {measured:.0f} px (minimum {required:.0f}); "
            f"sharpness {sharpness:.1f} (cutoff {cutoff:.1f}). "
            "These are input-quality checks, not measures of whether an image is AI-generated."
        )

    if any(word in query for word in ("trust", "accurate", "reliable", "certainty")):
        return (
            "Treat this as a research-model estimate, not proof. The Accuracy & limits "
            "table on this page summarizes measured performance on the listed evaluation "
            "conditions; performance can differ for images outside those conditions. "
            "A high score does not guarantee a correct result, and a low score is not "
            "evidence of image authenticity."
        )

    if any(word in query for word in ("model", "how", "work", "look", "crop")):
        return (
            "The detector harmonizes image format, analyses multiple 128 px crops, "
            "combines its enabled model components, calibrates their scores, and applies "
            "minimum-size, sharpness, and uncertainty rules. The result includes a score "
            "for each crop and component so you can compare their agreement."
        )

    return (
        f"Current result: “{decision}”, with a {fake_percent:.1f}% fake score. I can explain "
        "the score, why the detector chose its label, crop/model agreement, or the image "
        "size and sharpness checks. This offline helper uses detector facts and does not "
        "claim pixel-level explanations."
    )
