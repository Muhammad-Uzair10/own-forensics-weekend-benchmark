"""Frozen external benchmark runner for the insurer evidence-triage stack.

This runner deliberately contains no training, calibration, threshold search, or
model selection.  It consumes the already-frozen content and v5 capture
checkpoints, plus fixed deterministic duplicate thresholds.  Missing provenance
readers and missing source labels are recorded as neutral/unknown.

The input manifest is intentionally simple and can be created by
``download_weekend_slices.py`` or by an external data-preparation step:

    image_id, dataset, slice, path, label, label_status, reference_path

``label`` is 0/1 for real/content-authentic versus manipulated/AI-generated.
``reference_path`` is optional and is used only for duplicate evaluation.
Images and benchmark manifests remain local and are not redistributed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "weekend_benchmark_v1"
CONTENT_CHECKPOINT = ROOT / "runs" / "t4_paired_v1" / "results" / "content_model.pt"
CAPTURE_CHECKPOINT = (
    ROOT / "runs" / "t4_paired_v1" / "results_v5"
    / "capture_classifier_v5_reencoded_train.pt"
)
CONTENT_POLICY = CONTENT_CHECKPOINT.parent / "content_abstention_policy.json"
FROZEN_CAPTURE_VERSION = "capture_classifier_v5_reencoded_train"
MANIFEST_FIELDS = (
    "image_id",
    "dataset",
    "slice",
    "path",
    "label",
    "label_status",
    "reference_path",
    "duplicate_expected",
    "rights_status",
    "notes",
)
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
PHASH_MAX_DISTANCE = 8
EMBEDDING_MIN_COSINE = 0.985
V5_GROUP_NAMES = ("chromaticity_local", "residual_edge", "frequency_blocks")
KNOWN_CAPTURE_GROUP_WIDTHS = {
    "chromaticity_local": 102,
    "residual_edge": 413,
    "frequency_blocks": 192,
    "byte_markov": 256,
}


def is_image_path(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_SUFFIXES


def project_v5_groups(
    vectors: np.ndarray,
    source_names: tuple[str, ...],
) -> np.ndarray:
    """Drop byte/container groups using the frozen extractor schema."""

    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("capture vectors must be a 2D array")
    widths: dict[str, int] = {}
    offset = 0
    for index, name in enumerate(source_names):
        if name in KNOWN_CAPTURE_GROUP_WIDTHS:
            width = KNOWN_CAPTURE_GROUP_WIDTHS[name]
        elif index == len(source_names) - 1:
            width = values.shape[1] - offset
        else:
            raise ValueError(f"unknown capture feature group width: {name}")
        widths[name] = width
        offset += width
    pieces = []
    for selected in V5_GROUP_NAMES:
        if selected not in widths:
            raise ValueError(f"missing v5 feature group: {selected}")
        start = sum(widths[name] for name in source_names[:source_names.index(selected)])
        pieces.append(values[:, start : start + widths[selected]])
    projected = np.concatenate(pieces, axis=1)
    if projected.shape[1] != 707:
        raise ValueError(f"v5 projection has width {projected.shape[1]}, expected 707")
    return projected.astype(np.float32)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_or_absolute(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    missing = [field for field in ("image_id", "dataset", "slice", "path") if field not in (rows[0] if rows else {})]
    if missing:
        raise ValueError(f"manifest is missing required columns: {missing}")
    return rows


def image_bytes(path: Path) -> bytes:
    return path.read_bytes()


def _dct_matrix(size: int = 32) -> np.ndarray:
    values = np.zeros((size, size), dtype=np.float32)
    for u in range(size):
        for x in range(size):
            alpha = math.sqrt(1.0 / size) if u == 0 else math.sqrt(2.0 / size)
            values[u, x] = alpha * math.cos(math.pi * (2 * x + 1) * u / (2 * size))
    return values


_DCT32 = _dct_matrix()


def phash(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    coefficients = _DCT32 @ gray @ _DCT32.T
    block = coefficients[:8, :8]
    return (block > np.median(block[1:, :].reshape(-1))).reshape(-1)


def compact_embedding(image: Image.Image) -> np.ndarray:
    """A deterministic low-resolution/color embedding for reuse screening."""

    rgb = np.asarray(image.convert("RGB").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    rgb /= 255.0
    small = rgb[::2, ::2].reshape(-1)
    gray = rgb.mean(axis=2)
    gx = np.diff(gray, axis=1).reshape(-1)
    gy = np.diff(gray, axis=0).reshape(-1)
    vector = np.concatenate([small, gx, gy]).astype(np.float32)
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator else 0.0


def build_reference_index(paths: Iterable[Path]) -> list[dict[str, Any]]:
    index: list[dict[str, Any]] = []
    for path in paths:
        with Image.open(path) as opened:
            image = opened.convert("RGB").copy()
        index.append({
            "path": path,
            "sha256": sha256(path),
            "phash": phash(image),
            "embedding": compact_embedding(image),
        })
    return index


def duplicate_result(path: Path, reference_index: list[dict[str, Any]]) -> dict[str, Any]:
    if not is_image_path(path):
        return {
            "status": "not_run",
            "match": False,
            "reason": "unsupported_non_image_media",
        }
    with Image.open(path) as opened:
        image = opened.convert("RGB").copy()
    digest = sha256(path)
    query_hash = phash(image)
    query_embedding = compact_embedding(image)
    if not reference_index:
        return {
            "status": "not_run",
            "match": False,
            "reason": "reference_index_empty",
        }
    candidates: list[tuple[float, int, float, str]] = []
    for item in reference_index:
        distance = int(np.count_nonzero(query_hash != item["phash"]))
        similarity = cosine(query_embedding, item["embedding"])
        candidates.append((similarity, distance, 1.0 if digest == item["sha256"] else 0.0, str(item["path"])))
    candidates.sort(reverse=True)
    best_similarity, best_distance, exact, best_path = candidates[0]
    matched = bool(exact or best_distance <= PHASH_MAX_DISTANCE or best_similarity >= EMBEDDING_MIN_COSINE)
    return {
        "status": "completed",
        "match": matched,
        "exact_byte_match": bool(exact),
        "best_reference": relative_or_absolute(Path(best_path)),
        "best_phash_distance": int(best_distance),
        "best_embedding_cosine": float(best_similarity),
        "thresholds": {
            "phash_max_distance": PHASH_MAX_DISTANCE,
            "embedding_min_cosine": EMBEDDING_MIN_COSINE,
        },
    }


def c2pa_result(path: Path) -> dict[str, Any]:
    """Read and validate C2PA; absent manifests stay neutral."""

    executable = shutil.which("c2patool")
    if executable is None:
        try:
            import c2pa  # type: ignore
            reader = c2pa.Reader.try_create(str(path))
            if reader is None:
                return {
                    "status": "completed",
                    "manifest_present": False,
                    "claim_valid": None,
                    "reason": "manifest_not_found",
                }
            try:
                with reader:
                    state = reader.get_validation_state()
                    state_text = str(state)
                    state_lower = state_text.lower()
                    validation_results = str(reader.get_validation_results())
                    return {
                        "status": "completed",
                        "manifest_present": True,
                        "claim_valid": (
                            True if "valid" in state_lower and "invalid" not in state_lower
                            else False if "invalid" in state_lower
                            else None
                        ),
                        "trust_status": (
                            "untrusted"
                            if "untrusted" in validation_results.lower()
                            else "reported_by_reader"
                        ),
                        "validation_state": state_text,
                        "validation_results": validation_results,
                    }
            except Exception:
                try:
                    reader.close()
                except Exception:
                    pass
                raise
        except Exception as exc:
            return {
                "status": "unknown",
                "manifest_present": None,
                "claim_valid": None,
                "reason": f"c2pa_reader_error: {type(exc).__name__}: {exc}",
            }
    command = [executable, "--json", str(path)]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
        payload = json.loads(completed.stdout) if completed.stdout.strip() else {}
        valid = completed.returncode == 0
        return {
            "status": "completed",
            "manifest_present": bool(payload),
            "claim_valid": bool(valid),
            "returncode": completed.returncode,
            "raw_status": payload.get("validation_status") if isinstance(payload, dict) else None,
        }
    except Exception as exc:
        return {
            "status": "unknown",
            "manifest_present": None,
            "claim_valid": None,
            "reason": f"{type(exc).__name__}: {exc}",
        }


def _load_torch_models(device: str) -> tuple[Any, Any, Any, Any]:
    import torch
    from capture_classifier import CaptureEvidenceNet, FeatureStandardizer
    from forensics_core import IndependentForensicsNet

    torch_device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    content_checkpoint = torch.load(CONTENT_CHECKPOINT, map_location=torch_device, weights_only=False)
    content_model = IndependentForensicsNet().to(torch_device)
    content_model.load_state_dict(content_checkpoint["model"])
    content_model.eval()
    capture_checkpoint = torch.load(CAPTURE_CHECKPOINT, map_location=torch_device, weights_only=False)
    capture_model = CaptureEvidenceNet(tuple(capture_checkpoint["group_dims"])).to(torch_device)
    capture_model.load_state_dict(capture_checkpoint["model"])
    capture_model.eval()
    standardizer = FeatureStandardizer(
        mean=np.asarray(capture_checkpoint["standardizer_mean"], dtype=np.float32),
        scale=np.asarray(capture_checkpoint["standardizer_scale"], dtype=np.float32),
        group_names=tuple(capture_checkpoint["group_names"]),
    )
    return torch, torch_device, (content_model, content_checkpoint), (capture_model, capture_checkpoint, standardizer)


def _model_results(paths: list[Path], models: tuple[Any, Any, Any, Any]) -> dict[str, dict[str, Any]]:
    import torch
    from torch.utils.data import DataLoader
    from forensics_core import ForensicsDataset
    from capture_classifier import (
        apply_abstention_policy,
        capture_image_vector,
        out_of_distribution_score,
    )

    torch_module, device, content_pack, capture_pack = models
    content_model, content_checkpoint = content_pack
    capture_model, capture_checkpoint, standardizer = capture_pack
    dataset = ForensicsDataset(
        [{"path": str(path), "label": 0, "split": "test"} for path in paths],
        image_size=224,
        view_count=4,
    )
    loader = DataLoader(dataset, batch_size=min(32, len(paths)), shuffle=False, num_workers=0)
    content_probabilities: list[float] = []
    content_uncertainties: list[float] = []
    with torch.no_grad():
        for batch in loader:
            output = content_model(batch["image"].to(device), batch["views"].to(device))
            content_probabilities.extend(
                torch.sigmoid(output["logits"]).float().cpu().numpy().tolist()
            )
            content_uncertainties.extend(
                output["uncertainty"].float().cpu().numpy().tolist()
            )
    content_threshold = float(content_checkpoint.get("validation_threshold", 0.3))
    content_policy = None
    if CONTENT_POLICY.exists():
        content_policy = json.loads(CONTENT_POLICY.read_text(encoding="utf-8"))["policy"]
    from PIL import Image
    vectors: list[np.ndarray] = []
    for path in paths:
        with Image.open(path) as opened:
            image = opened.convert("RGB").copy()
        vector, names = capture_image_vector(image, path.read_bytes())
        vectors.append(project_v5_groups(vector[None, :], tuple(names))[0])
    standardized = standardizer.transform(np.stack(vectors))
    with torch.no_grad():
        logits, _ = capture_model(torch.tensor(standardized, dtype=torch.float32, device=device))
        capture_probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    capture_ood = out_of_distribution_score(standardized)
    applied = apply_abstention_policy(
        capture_probabilities,
        capture_ood,
        capture_checkpoint["abstention_policy"],
    )
    capture_names = ("original_file", "digital_screenshot", "camera_screen_recapture")
    if content_policy is None:
        content_predictions = (np.asarray(content_probabilities) >= content_threshold).astype(np.int64)
        content_reasons = np.full(len(paths), "", dtype=object)
    else:
        from decision_policy import apply_binary_abstention_policy
        applied_content = apply_binary_abstention_policy(
            np.asarray(content_probabilities),
            np.asarray(content_uncertainties),
            content_policy,
        )
        content_predictions = applied_content["predictions"]
        content_reasons = applied_content["reasons"]
    results: dict[str, dict[str, Any]] = {}
    for index, path in enumerate(paths):
        capture_prediction = int(applied["predictions"][index])
        results[str(path)] = {
            "content": {
                "ai_generated_probability": float(content_probabilities[index]),
                "uncertainty": float(content_uncertainties[index]),
                "prediction": (
                    "unknown" if content_predictions[index] < 0
                    else "ai_generated" if content_predictions[index]
                    else "real"
                ),
                "unknown_reason": str(content_reasons[index]) or None,
            },
            "capture": {
                "probabilities": {
                    name: float(value)
                    for name, value in zip(capture_names, capture_probabilities[index])
                },
                "ood_score": float(capture_ood[index]),
                "prediction": (
                    "unknown" if capture_prediction < 0
                    else capture_names[capture_prediction]
                ),
                "unknown_reason": str(applied["reasons"][index]) or None,
            },
            "model_status": "completed",
        }
    return results


def _model_result(path: Path, models: tuple[Any, Any, Any, Any]) -> dict[str, Any]:
    return _model_results([path], models)[str(path)]


def rank_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positives = labels == 1
    negatives = labels == 0
    if not positives.any() or not negatives.any():
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    return float((ranks[positives].sum() - positives.sum() * (positives.sum() + 1) / 2) / (positives.sum() * negatives.sum()))


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float) -> float | None:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    negative_scores = scores[labels == 0]
    positive_scores = scores[labels == 1]
    if not len(negative_scores) or not len(positive_scores):
        return None
    thresholds = np.unique(np.concatenate([negative_scores, positive_scores]))
    best = 0.0
    for threshold in thresholds:
        fpr = float(np.mean(negative_scores >= threshold))
        if fpr <= target_fpr:
            best = max(best, float(np.mean(positive_scores >= threshold)))
    return best


def summarize_rows(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[f"{record['dataset']}::{record['slice']}"].append(record)
    result: dict[str, Any] = {}
    for name, items in sorted(grouped.items()):
        labeled = [item for item in items if item.get("label_status") == "known" and item.get("label") in (0, 1)]
        scored = [
            item for item in labeled
            if item.get("content", {}).get("ai_generated_probability") is not None
        ]
        scores = np.asarray(
            [item["content"]["ai_generated_probability"] for item in scored],
            dtype=np.float64,
        )
        labels = np.asarray([item["label"] for item in scored], dtype=np.int64)
        result[name] = {
            "rows": len(items),
            "labeled_rows": len(labeled),
            "scored_rows": len(scored),
            "content_roc_auc": rank_auc(labels, scores),
            "content_tpr_at_1pct_fpr": tpr_at_fpr(labels, scores, 0.01),
            "content_tpr_at_5pct_fpr": tpr_at_fpr(labels, scores, 0.05),
            "content_unknown_rate": float(np.mean([item["content"]["prediction"] == "unknown" for item in items])),
            "capture_unknown_rate": float(np.mean([item["capture"]["prediction"] == "unknown" for item in items])),
            "c2pa_unknown_rate": float(np.mean([item["c2pa"]["status"] == "unknown" for item in items])),
            "duplicate_match_rate": float(np.mean([item["duplicate"]["match"] for item in items])),
        }
        duplicate_labeled = [
            item for item in items
            if item.get("duplicate_expected") in {"match", "no_match"}
        ]
        if duplicate_labeled:
            expected_match = np.asarray(
                [item["duplicate_expected"] == "match" for item in duplicate_labeled],
                dtype=bool,
            )
            predicted_match = np.asarray(
                [bool(item["duplicate"].get("match")) for item in duplicate_labeled],
                dtype=bool,
            )
            result[name]["duplicate_recall_at_1"] = (
                float(np.mean(predicted_match[expected_match]))
                if expected_match.any()
                else None
            )
            result[name]["duplicate_false_match_rate"] = (
                float(np.mean(predicted_match[~expected_match]))
                if (~expected_match).any()
                else None
            )
        else:
            result[name]["duplicate_recall_at_1"] = None
            result[name]["duplicate_false_match_rate"] = None
        c2pa_items = [item["c2pa"] for item in items]
        result[name]["c2pa_manifest_present_count"] = int(
            sum(item.get("manifest_present") is True for item in c2pa_items)
        )
        result[name]["c2pa_no_manifest_count"] = int(
            sum(item.get("manifest_present") is False for item in c2pa_items)
        )
        result[name]["c2pa_claim_valid_count"] = int(
            sum(item.get("claim_valid") is True for item in c2pa_items)
        )
        result[name]["c2pa_claim_invalid_count"] = int(
            sum(item.get("claim_valid") is False for item in c2pa_items)
        )
        result[name]["c2pa_reader_unknown_count"] = int(
            sum(item.get("status") == "unknown" for item in c2pa_items)
        )
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    rows = load_rows(args.manifest)
    models = None
    model_error = None
    if not args.skip_models:
        try:
            models = _load_torch_models(args.device)
        except Exception as exc:
            model_error = f"{type(exc).__name__}: {exc}"
    reference_paths = [
        Path(row["reference_path"])
        for row in rows
        if (
            row.get("reference_path")
            and Path(row["reference_path"]).exists()
            and is_image_path(Path(row["reference_path"]))
        )
    ]
    reference_index = build_reference_index(reference_paths)
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "predictions.jsonl"
    records: list[dict[str, Any]] = []
    model_results: dict[str, dict[str, Any]] = {}
    if models is not None:
        image_paths = [
            Path(row["path"])
            for row in rows
            if Path(row["path"]).exists() and is_image_path(Path(row["path"]))
        ]
        for start in range(0, len(image_paths), args.batch_size):
            batch_paths = image_paths[start : start + args.batch_size]
            try:
                model_results.update(_model_results(batch_paths, models))
            except Exception as exc:
                model_error = f"{type(exc).__name__}: {exc}"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            path = Path(row["path"])
            record: dict[str, Any] = {
                "image_id": row["image_id"],
                "dataset": row["dataset"],
                "slice": row["slice"],
                "path": relative_or_absolute(path),
                "sha256": sha256(path) if path.exists() else None,
                "label": int(row["label"]) if row.get("label", "") in {"0", "1"} else None,
            "label_status": row.get("label_status", "unknown"),
            "reference": row.get("reference_path") or None,
            "duplicate_expected": row.get("duplicate_expected") or None,
            "c2pa": c2pa_result(path) if path.exists() else {"status": "unknown", "reason": "missing_image"},
                "duplicate": duplicate_result(path, reference_index) if path.exists() else {"status": "unknown", "match": False, "reason": "missing_image"},
            }
            if str(path) in model_results:
                try:
                    record.update(model_results[str(path)])
                except Exception as exc:
                    record["model_status"] = "unknown"
                    record["model_error"] = f"{type(exc).__name__}: {exc}"
                    record["content"] = {
                        "ai_generated_probability": None,
                        "prediction": "unknown",
                        "unknown_reason": record["model_error"],
                    }
                    record["capture"] = {
                        "prediction": "unknown",
                        "unknown_reason": record["model_error"],
                    }
            else:
                record["model_status"] = "unknown"
                record["model_error"] = (
                    "unsupported_non_image_media"
                    if path.exists() and not is_image_path(path)
                    else model_error or "models_skipped"
                )
                record["content"] = {
                    "ai_generated_probability": None,
                    "prediction": "unknown",
                    "unknown_reason": record["model_error"],
                }
                record["capture"] = {
                    "prediction": "unknown",
                    "unknown_reason": record["model_error"],
                }
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            records.append(record)
    summary = {
        "status": "completed",
        "version": "weekend_benchmark_v1",
        "frozen": True,
        "training_or_threshold_tuning": False,
        "manifest": relative_or_absolute(args.manifest),
        "rows": len(records),
        "reference_index_rows": len(reference_index),
        "fixed_thresholds": {
            "phash_max_distance": PHASH_MAX_DISTANCE,
            "embedding_min_cosine": EMBEDDING_MIN_COSINE,
        },
        "model_status": "completed" if models is not None else "unknown",
        "model_error": model_error,
        "by_slice": summarize_rows(records),
        "limitations": [
            "Scores are research-only and do not establish provenance or truth.",
            "Missing C2PA manifests are neutral/unknown.",
            "TPR at fixed FPR is empirical on each finite slice.",
            "The capture head is frozen v5 and has no real device recapture training.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def freeze(args: argparse.Namespace) -> dict[str, Any]:
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = [CONTENT_CHECKPOINT, CAPTURE_CHECKPOINT]
    dependency_versions: dict[str, str | None] = {}
    try:
        import c2pa  # type: ignore
        dependency_versions["c2pa-python"] = str(getattr(c2pa, "__version__", "installed"))
    except Exception:
        dependency_versions["c2pa-python"] = None
    try:
        import torch
        dependency_versions["torch"] = str(torch.__version__)
        dependency_versions["cuda_available"] = str(bool(torch.cuda.is_available()))
    except Exception:
        dependency_versions["torch"] = None
        dependency_versions["cuda_available"] = None
    freeze_record = {
        "status": "frozen",
        "version": "weekend_benchmark_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": {
            "available": False,
            "reason": "workspace is not a Git repository",
            "commit_sha": None,
        },
        "training_or_threshold_tuning_after_freeze": False,
        "checkpoints": {
            relative_or_absolute(path): {
                "exists": path.exists(),
                "sha256": sha256(path) if path.exists() else None,
            }
            for path in checkpoints
        },
        "capture_version": FROZEN_CAPTURE_VERSION,
        "dependencies": dependency_versions,
        "content_policy": {
            "path": relative_or_absolute(CONTENT_POLICY),
            "sha256": sha256(CONTENT_POLICY) if CONTENT_POLICY.exists() else None,
        },
        "dedup_implementation": {
            "path": relative_or_absolute(Path(__file__)),
            "sha256": sha256(Path(__file__)),
        },
        "fixed_duplicate_thresholds": {
            "phash_max_distance": PHASH_MAX_DISTANCE,
            "embedding_min_cosine": EMBEDDING_MIN_COSINE,
        },
        "optional_public_baseline": "buildborderless/CommunityForensics-DeepfakeDet-ViT",
        "c2pa_policy": "missing manifest is neutral/unknown",
    }
    path = output / "freeze_record.json"
    path.write_text(json.dumps(freeze_record, indent=2) + "\n", encoding="utf-8")
    return freeze_record


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze_parser = subparsers.add_parser("freeze")
    freeze_parser.add_argument("--output", type=Path, default=RUN)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--manifest", type=Path, required=True)
    run_parser.add_argument("--output", type=Path, default=RUN)
    run_parser.add_argument("--device", default="")
    run_parser.add_argument("--batch-size", type=int, default=32)
    run_parser.add_argument("--skip-models", action="store_true")
    args = parser.parse_args()
    result = freeze(args) if args.command == "freeze" else run(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
