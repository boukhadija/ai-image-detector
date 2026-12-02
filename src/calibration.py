"""Confidence calibration utilities for multi-class PyTorch classifiers."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import Tensor


def _validate_logits_and_labels(logits: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("logits must have shape (samples, classes) with at least two classes")
    if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
        raise ValueError("labels must have shape (samples,) matching logits")
    if logits.shape[0] == 0:
        raise ValueError("logits and labels cannot be empty")
    if not torch.isfinite(logits).all():
        raise ValueError("logits must contain only finite values")
    labels = labels.to(device=logits.device, dtype=torch.long)
    if torch.any(labels < 0) or torch.any(labels >= logits.shape[1]):
        raise ValueError("labels must be valid class indices for logits")
    return logits, labels


def expected_calibration_error(
    logits: Tensor,
    labels: Tensor,
    n_bins: int = 15,
    temperature: float = 1.0,
) -> float:
    """Compute top-label expected calibration error with equal-width bins."""
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive")
    logits, labels = _validate_logits_and_labels(logits, labels)
    probabilities = torch.softmax(logits / temperature, dim=1)
    confidences, predictions = probabilities.max(dim=1)
    accuracies = predictions.eq(labels)
    boundaries = torch.linspace(
        0, 1, n_bins + 1, device=logits.device, dtype=confidences.dtype
    )
    ece = torch.zeros((), device=logits.device, dtype=confidences.dtype)
    for index in range(n_bins):
        in_bin = (confidences >= boundaries[index]) & (
            confidences <= boundaries[index + 1]
            if index == n_bins - 1
            else confidences < boundaries[index + 1]
        )
        if in_bin.any():
            ece += in_bin.float().mean() * (
                accuracies[in_bin].float().mean() - confidences[in_bin].mean()
            ).abs()
    return float(ece.item())


def fit_temperature_scaling(
    validation_logits: Tensor,
    validation_labels: Tensor,
    max_iter: int = 100,
) -> float:
    """Fit a single positive temperature by minimizing validation NLL."""
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    logits, labels = _validate_logits_and_labels(validation_logits, validation_labels)
    logits = logits.detach().to(dtype=torch.float64)
    labels = labels.detach()
    log_temperature = torch.nn.Parameter(torch.zeros((), device=logits.device, dtype=logits.dtype))
    optimizer = torch.optim.LBFGS(
        [log_temperature],
        lr=0.1,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        temperature = log_temperature.clamp(-5, 5).exp()
        loss = torch.nn.functional.cross_entropy(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().clamp(-5, 5).exp().item())


def plot_reliability_diagram(
    logits: Tensor,
    labels: Tensor,
    output_path: Path,
    temperature: float = 1.0,
    n_bins: int = 15,
) -> None:
    """Save raw and temperature-scaled top-label reliability curves."""
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive")
    logits, labels = _validate_logits_and_labels(logits, labels)
    import matplotlib.pyplot as plt

    probabilities_by_temperature = (
        ("Uncalibrated", 1.0),
        ("Temperature scaled", temperature),
    )
    boundaries = torch.linspace(
        0, 1, n_bins + 1, device=logits.device, dtype=logits.dtype
    )
    figure, axis = plt.subplots(figsize=(6, 6), layout="constrained")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    for name, scale in probabilities_by_temperature:
        probabilities = torch.softmax(logits / scale, dim=1)
        confidences, predictions = probabilities.max(dim=1)
        accuracies = predictions.eq(labels)
        mean_confidences = []
        mean_accuracies = []
        for index in range(n_bins):
            in_bin = (confidences >= boundaries[index]) & (
                confidences <= boundaries[index + 1]
                if index == n_bins - 1
                else confidences < boundaries[index + 1]
            )
            if in_bin.any():
                mean_confidences.append(float(confidences[in_bin].mean().item()))
                mean_accuracies.append(float(accuracies[in_bin].float().mean().item()))
        axis.plot(
            mean_confidences,
            mean_accuracies,
            marker="o",
            label=name,
        )
    axis.set(
        xlabel="Mean confidence",
        ylabel="Fraction correct",
        title="Test-set reliability diagram",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
