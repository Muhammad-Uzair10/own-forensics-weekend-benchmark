"""Separate multi-branch classifier for capture-condition research.

This module deliberately has no access to an AI/real content label.  It uses
decoded image evidence and file-container evidence to predict acquisition
condition, then exposes an abstention signal for exact or unfamiliar inputs.

The design follows three practical findings from the screenshot-forensics
literature:

* chromaticity should remain spatially local;
* residual, edge, and frequency cues are complementary;
* byte-level evidence is represented by the complete transition matrix rather
  than three global summaries;
* container/codec cues are retained as diagnostics and excluded from the
  default model input to avoid format leakage.

It is a research component.  It does not make a physical-camera claim without
real camera/display training data.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping, Sequence

import numpy as np

try:  # Torch is available on the T4 runner but intentionally optional locally.
    import torch
    from torch import nn
except ModuleNotFoundError:  # pragma: no cover - exercised in CPU-only smoke runs.
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from forensics_features import capture_feature_groups


CAPTURE_CLASS_NAMES = (
    "original_file",
    "digital_screenshot",
    "camera_screen_recapture",
)


def pixel_digest(image: Any) -> str:
    """Hash decoded RGB pixels with dimensions for identity comparisons."""

    if hasattr(image, "convert"):
        image = image.convert("RGB")
        width, height = image.size
        raw = image.tobytes()
    else:
        array = np.asarray(image, dtype=np.uint8)
        if array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError("expected an RGB image")
        height, width = array.shape[:2]
        raw = array.tobytes()
    digest = hashlib.sha256()
    digest.update(f"{width}x{height}:RGB:".encode("ascii"))
    digest.update(raw)
    return digest.hexdigest()


def reference_identity_match(
    image: Any,
    file_bytes: bytes | bytearray | memoryview,
    reference_image: Any | None = None,
    reference_bytes: bytes | bytearray | memoryview | None = None,
    reference_role: str = "supplied_original",
) -> dict[str, Any]:
    """Detect identity against a supplied original reference.

    An exact screenshot and its displayed original are indistinguishable from
    pixels alone. A match against a supplied original therefore produces
    ``pixel_identity_unknown``. A match against a prior claim or web reference
    should be reported as ``duplicate_reference_match`` and investigated,
    rather than being treated as an unknown capture condition.
    """

    byte_match = reference_bytes is not None and bytes(file_bytes) == bytes(reference_bytes)
    pixel_match = reference_image is not None and pixel_digest(image) == pixel_digest(reference_image)
    matched = bool(byte_match or pixel_match)
    if reference_role not in {"supplied_original", "prior_claim", "web_reference"}:
        raise ValueError("unsupported reference_role")
    match_type = (
        "no_match"
        if not matched
        else "pixel_identity_unknown"
        if reference_role == "supplied_original"
        else "duplicate_reference_match"
    )
    return {
        "byte_match": bool(byte_match),
        "pixel_match": bool(pixel_match),
        "matched": matched,
        "match_type": match_type,
        "reference_role": reference_role,
    }


def feature_groups_to_vector(
    groups: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Flatten groups in stable order and return the group names."""

    names = tuple(groups)
    values = [np.asarray(groups[name], dtype=np.float32).reshape(-1) for name in names]
    if not values:
        raise ValueError("at least one capture feature group is required")
    return np.concatenate(values).astype(np.float32), names


def capture_image_vector(
    image: Any,
    file_bytes: bytes,
    include_container: bool = False,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Extract one stable input vector for :class:`CaptureEvidenceNet`."""

    return feature_groups_to_vector(
        capture_feature_groups(image, file_bytes, include_container=include_container)
    )


@dataclass(frozen=True)
class FeatureStandardizer:
    """Training-only feature normalization with zero-variance protection."""

    mean: np.ndarray
    scale: np.ndarray
    group_names: tuple[str, ...]

    @classmethod
    def fit(cls, vectors: np.ndarray, group_names: Sequence[str]) -> "FeatureStandardizer":
        values = np.asarray(vectors, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] < 2:
            raise ValueError("vectors must have shape (samples, features)")
        return cls(
            mean=values.mean(axis=0).astype(np.float32),
            scale=np.maximum(values.std(axis=0), 1e-6).astype(np.float32),
            group_names=tuple(group_names),
        )

    def transform(self, vectors: np.ndarray) -> np.ndarray:
        values = np.asarray(vectors, dtype=np.float32)
        if values.shape[-1] != self.mean.shape[0]:
            raise ValueError("feature width does not match the fitted standardizer")
        return ((values - self.mean) / self.scale).astype(np.float32)


def feature_group_slices(
    image: Any, file_bytes: bytes, include_container: bool = False
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Return branch names and widths without requiring a model instance."""

    groups = capture_feature_groups(
        image, file_bytes, include_container=include_container
    )
    return tuple(groups), tuple(int(np.asarray(values).size) for values in groups.values())


if nn is not None:

    class CaptureEvidenceNet(nn.Module):
        """Gated branch model for independent capture-condition evidence."""

        def __init__(
            self,
            group_dims: Sequence[int],
            class_count: int = len(CAPTURE_CLASS_NAMES),
            hidden: int = 32,
        ) -> None:
            super().__init__()
            if not group_dims or any(int(width) <= 0 for width in group_dims):
                raise ValueError("group_dims must contain positive widths")
            self.group_dims = tuple(int(width) for width in group_dims)
            self.class_count = int(class_count)
            self.branches = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(width, hidden),
                        nn.LayerNorm(hidden),
                        nn.GELU(),
                        nn.Dropout(0.10),
                        nn.Linear(hidden, hidden),
                        nn.GELU(),
                    )
                    for width in self.group_dims
                ]
            )
            self.gate = nn.Linear(hidden * len(self.group_dims), len(self.group_dims))
            self.head = nn.Sequential(
                nn.Linear(hidden * (len(self.group_dims) + 1), 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(64, self.class_count),
            )

        def forward(self, values: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
            if values.ndim != 2 or values.shape[1] != sum(self.group_dims):
                raise ValueError("capture feature tensor has the wrong shape")
            pieces = []
            offset = 0
            for branch, width in zip(self.branches, self.group_dims):
                pieces.append(branch(values[:, offset : offset + width]))
                offset += width
            concatenated = torch.cat(pieces, dim=1)
            weights = torch.softmax(self.gate(concatenated), dim=1)
            weighted = torch.cat(
                [
                    piece * weights[:, index : index + 1]
                    for index, piece in enumerate(pieces)
                ],
                dim=1,
            )
            pooled = torch.stack(
                [piece * weights[:, index : index + 1] for index, piece in enumerate(pieces)],
                dim=1,
            ).sum(dim=1)
            logits = self.head(torch.cat([concatenated, pooled], dim=1))
            return logits, weights

else:

    class CaptureEvidenceNet:  # type: ignore[no-redef]
        """Helpful error when the optional T4 dependency is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("CaptureEvidenceNet requires PyTorch")


def out_of_distribution_score(values: np.ndarray) -> np.ndarray:
    """Use standardized feature energy as a simple auditable OOD score."""

    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("values must have shape (samples, features)")
    return np.sqrt(np.mean(values * values, axis=1)).astype(np.float32)


def select_abstention_policy(
    probabilities: np.ndarray,
    ood_scores: np.ndarray,
    labels: np.ndarray,
    min_coverage: float = 0.80,
) -> dict[str, float]:
    """Select probability/OOD gates on validation data only."""

    probabilities = np.asarray(probabilities, dtype=np.float32)
    ood_scores = np.asarray(ood_scores, dtype=np.float32).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    if probabilities.shape[0] != len(ood_scores) or len(labels) != len(ood_scores):
        raise ValueError("probabilities, OOD scores, and labels must align")
    if not 0.0 < min_coverage <= 1.0:
        raise ValueError("min_coverage must be in (0, 1]")
    confidence = probabilities.max(axis=1)
    best: tuple[float, float, float, float] | None = None
    probability_grid = np.linspace(0.34, 0.95, 32)
    ood_grid = np.quantile(ood_scores, np.linspace(0.50, 0.99, 32))
    for probability_gate in probability_grid:
        for ood_gate in ood_grid:
            accepted = (confidence >= probability_gate) & (ood_scores <= ood_gate)
            coverage = float(accepted.mean())
            if coverage < min_coverage or not accepted.any():
                continue
            accuracy = float(np.mean(probabilities[accepted].argmax(axis=1) == labels[accepted]))
            objective = accuracy * coverage
            candidate = (objective, accuracy, probability_gate, ood_gate)
            if best is None or candidate > best:
                best = candidate
    if best is None:
        return {
            "probability_gate": 0.34,
            "ood_gate": float(np.quantile(ood_scores, 0.99)),
            "validation_coverage": 0.0,
            "validation_selective_accuracy": 0.0,
        }
    _, accuracy, probability_gate, ood_gate = best
    accepted = (confidence >= probability_gate) & (ood_scores <= ood_gate)
    return {
        "probability_gate": float(probability_gate),
        "ood_gate": float(ood_gate),
        "validation_coverage": float(accepted.mean()),
        "validation_selective_accuracy": float(accuracy),
    }


def apply_abstention_policy(
    probabilities: np.ndarray,
    ood_scores: np.ndarray,
    policy: Mapping[str, float],
    reference_matches: np.ndarray | None = None,
    reference_match_reason: str = "pixel_identity_unknown",
) -> dict[str, np.ndarray]:
    """Convert probabilities into predictions with an explicit unknown state."""

    probabilities = np.asarray(probabilities, dtype=np.float32)
    scores = np.asarray(ood_scores, dtype=np.float32).reshape(-1)
    confidence = probabilities.max(axis=1)
    if reference_matches is None:
        reference_matches = np.zeros(len(probabilities), dtype=bool)
    reference_matches = np.asarray(reference_matches, dtype=bool).reshape(-1)
    if len(reference_matches) != len(probabilities):
        raise ValueError("reference_matches must align with probabilities")
    accepted = (confidence >= float(policy["probability_gate"])) & (
        scores <= float(policy["ood_gate"])
    ) & ~reference_matches
    predictions = probabilities.argmax(axis=1).astype(np.int64)
    predictions[~accepted] = -1
    reasons = np.full(len(predictions), "", dtype=object)
    reasons[reference_matches] = reference_match_reason
    reasons[~reference_matches & ~accepted] = "low_confidence_or_ood"
    return {
        "predictions": predictions,
        "accepted": accepted,
        "confidence": confidence,
        "ood_score": scores,
        "reasons": reasons,
    }
