"""Validation-fitted abstention policies shared by content and capture heads."""

from __future__ import annotations

from typing import Mapping

import numpy as np


def select_binary_abstention_policy(
    probabilities: np.ndarray,
    uncertainty: np.ndarray,
    labels: np.ndarray,
    min_coverage: float = 0.80,
    prediction_threshold: float = 0.5,
) -> dict[str, float]:
    """Fit confidence/uncertainty gates on validation data only."""

    probabilities = np.asarray(probabilities, dtype=np.float32).reshape(-1)
    uncertainty = np.asarray(uncertainty, dtype=np.float32).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if not (len(probabilities) == len(uncertainty) == len(labels)):
        raise ValueError("probabilities, uncertainty, and labels must align")
    if (
        not 0.0 < min_coverage <= 1.0
        or not 0.0 < prediction_threshold < 1.0
        or not len(labels)
    ):
        raise ValueError("invalid coverage, threshold, or empty validation data")
    confidence = np.maximum(probabilities, 1.0 - probabilities)
    best: tuple[float, float, float, float] | None = None
    for confidence_gate in np.linspace(0.50, 0.99, 50):
        for uncertainty_gate in np.quantile(uncertainty, np.linspace(0.50, 0.99, 40)):
            accepted = (confidence >= confidence_gate) & (uncertainty <= uncertainty_gate)
            coverage = float(accepted.mean())
            if coverage < min_coverage or not accepted.any():
                continue
            prediction = (probabilities >= prediction_threshold).astype(np.int64)
            accuracy = float(np.mean(prediction[accepted] == labels[accepted]))
            candidate = (accuracy * coverage, accuracy, confidence_gate, uncertainty_gate)
            if best is None or candidate > best:
                best = candidate
    if best is None:
        return {
            "confidence_gate": 0.50,
            "uncertainty_gate": float(np.quantile(uncertainty, 0.99)),
            "prediction_threshold": float(prediction_threshold),
            "validation_coverage": 0.0,
            "validation_selective_accuracy": 0.0,
        }
    _, accuracy, confidence_gate, uncertainty_gate = best
    accepted = (confidence >= confidence_gate) & (uncertainty <= uncertainty_gate)
    return {
        "confidence_gate": float(confidence_gate),
        "uncertainty_gate": float(uncertainty_gate),
        "prediction_threshold": float(prediction_threshold),
        "validation_coverage": float(accepted.mean()),
        "validation_selective_accuracy": float(accuracy),
    }


def apply_binary_abstention_policy(
    probabilities: np.ndarray,
    uncertainty: np.ndarray,
    policy: Mapping[str, float],
    reference_matches: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Return binary predictions with ``-1`` for unknown/abstained inputs."""

    probabilities = np.asarray(probabilities, dtype=np.float32).reshape(-1)
    uncertainty = np.asarray(uncertainty, dtype=np.float32).reshape(-1)
    if len(probabilities) != len(uncertainty):
        raise ValueError("probabilities and uncertainty must align")
    if reference_matches is None:
        reference_matches = np.zeros(len(probabilities), dtype=bool)
    reference_matches = np.asarray(reference_matches, dtype=bool).reshape(-1)
    if len(reference_matches) != len(probabilities):
        raise ValueError("reference_matches must align")
    confidence = np.maximum(probabilities, 1.0 - probabilities)
    accepted = (
        (confidence >= float(policy["confidence_gate"]))
        & (uncertainty <= float(policy["uncertainty_gate"]))
        & ~reference_matches
    )
    predictions = (
        probabilities >= float(policy.get("prediction_threshold", 0.5))
    ).astype(np.int64)
    predictions[~accepted] = -1
    reasons = np.full(len(predictions), "", dtype=object)
    reasons[reference_matches] = "reference_identity_match"
    reasons[~reference_matches & ~accepted] = "low_confidence_or_high_uncertainty"
    return {
        "predictions": predictions,
        "accepted": accepted,
        "confidence": confidence,
        "reasons": reasons,
    }
