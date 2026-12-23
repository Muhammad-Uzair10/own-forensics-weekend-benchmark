"""Train and evaluate a capture model without byte/container features.

This is a local, research-only retraining gate after the v3 exporter shortcut
finding. The predictive input contains only decoded-image groups:
local chromaticity, residual/edge, and block-frequency features.
"""

from __future__ import annotations

import copy
import csv
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

from capture_classifier import (
    CaptureEvidenceNet,
    FeatureStandardizer,
    capture_image_vector,
    out_of_distribution_score,
    select_abstention_policy,
)


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "t4_paired_v1"
CORPUS = ROOT / "compact_robustness_corpus"
FEATURES = RUN / "features_v2"
OUT = RUN / "results_v4"
CHECKPOINT = OUT / "capture_classifier_v4_no_byte.pt"
METRICS = OUT / "capture_classifier_v4_no_byte_metrics.json"
GROUP_NAMES = ("chromaticity_local", "residual_edge", "frequency_blocks")


def load_shards(prefix: str, count: int) -> tuple[np.ndarray, tuple[str, ...]]:
    parts: list[np.ndarray] = []
    names: tuple[str, ...] | None = None
    for start in range(0, count, 250):
        end = min(start + 250, count)
        shard = np.load(FEATURES / f"{prefix}_features_{start:04d}_{end:04d}.npz")
        parts.append(shard["vectors"])
        names = tuple(shard["group_names"].tolist())
    if names is None:
        raise ValueError("empty feature shard set")
    return np.concatenate(parts, axis=0), names


def project_groups(
    vectors: np.ndarray,
    source_names: tuple[str, ...],
    selected_names: tuple[str, ...] = GROUP_NAMES,
) -> np.ndarray:
    widths = {name: 0 for name in source_names}
    first = np.load(FEATURES / "paired_features_0000_0250.npz")
    first_vector = first["vectors"][0]
    offset = 0
    for name in source_names:
        if name == source_names[-1]:
            widths[name] = int(first_vector.size - offset)
        else:
            known = {
                "chromaticity_local": 102,
                "residual_edge": 413,
                "frequency_blocks": 192,
                "byte_markov": 256,
            }
            widths[name] = known[name]
        offset += widths[name]
    slices: list[np.ndarray] = []
    for selected in selected_names:
        offset = sum(widths[name] for name in source_names[: source_names.index(selected)])
        slices.append(vectors[..., offset : offset + widths[selected]])
    return np.concatenate(slices, axis=-1).astype(np.float32)


def probabilities(model: CaptureEvidenceNet, values: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits, _ = model(
            torch.tensor(values, dtype=torch.float32, device=device)
        )
        return torch.softmax(logits, dim=1).cpu().numpy()


def encode(image: Image.Image, fmt: str) -> bytes:
    buffer = io.BytesIO()
    if fmt == "JPEG":
        image.save(buffer, format=fmt, quality=90)
    else:
        image.save(buffer, format=fmt)
    return buffer.getvalue()


def image_vector(path: Path, mode: str) -> np.ndarray:
    with Image.open(path) as opened:
        image = opened.convert("RGB").copy()
    if mode == "raw":
        data = path.read_bytes()
    else:
        data = encode(image, mode)
        with Image.open(io.BytesIO(data)) as reopened:
            image = reopened.convert("RGB").copy()
    vector, names = capture_image_vector(image, data)
    return project_groups(vector[None, :], tuple(names))[0]


def pair_reencoding_evaluation(
    model: CaptureEvidenceNet,
    standardizer: FeatureStandardizer,
    device: torch.device,
) -> list[dict[str, Any]]:
    with (RUN / "paired.csv").open(encoding="utf-8", newline="") as handle:
        paired = list(csv.DictReader(handle))
    with (RUN / "browser.csv").open(encoding="utf-8", newline="") as handle:
        browser = list(csv.DictReader(handle))
    originals = {
        row["content_group_id"]: row
        for row in paired
        if row["split"] == "test" and row["condition"] == "original_file"
    }
    chrome = {
        row["content_group_id"]: row
        for row in browser
        if row["split"] == "test"
    }
    groups = sorted(set(originals) & set(chrome))
    output: list[dict[str, Any]] = []
    for mode in ("raw", "PNG", "JPEG"):
        vectors: list[np.ndarray] = []
        labels: list[int] = []
        sources: list[str] = []
        for group in groups:
            original_path = CORPUS / originals[group]["path"]
            chrome_path = CORPUS / chrome[group]["path"]
            vectors.extend(
                [image_vector(original_path, mode), image_vector(chrome_path, mode)]
            )
            labels.extend([0, 1])
            sources.extend(["original", "chrome"])
        values = standardizer.transform(np.stack(vectors))
        prob = probabilities(model, values, device)
        prediction = prob.argmax(axis=1)
        labels_array = np.asarray(labels)
        result: dict[str, Any] = {
            "mode": mode,
            "rows": len(labels),
            "accuracy": int(np.sum(prediction == labels_array)),
            "total": len(labels),
            "predicted_class_counts": {
                str(index): int(np.sum(prediction == index)) for index in range(3)
            },
        }
        for source in ("original", "chrome"):
            selected = np.asarray([value == source for value in sources])
            result[f"{source}_correct"] = int(
                np.sum(prediction[selected] == labels_array[selected])
            )
            result[f"{source}_total"] = int(selected.sum())
        output.append(result)
    return output


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (RUN / "paired.csv").open(encoding="utf-8", newline="") as handle:
        paired_rows = list(csv.DictReader(handle))
    with (RUN / "browser.csv").open(encoding="utf-8", newline="") as handle:
        browser_rows = list(csv.DictReader(handle))
    paired_x, source_names = load_shards("paired", len(paired_rows))
    browser_x, browser_names = load_shards("browser", len(browser_rows))
    if source_names != browser_names:
        raise ValueError("paired/browser feature group order differs")
    paired_x = project_groups(paired_x, source_names)
    browser_x = project_groups(browser_x, browser_names)
    label_map = {
        "original_file": 0,
        "digital_screenshot_resampled": 1,
        "physical_screen_photo_simulated": 2,
    }
    paired_y = np.asarray([label_map[row["condition"]] for row in paired_rows])
    browser_y = np.ones(len(browser_rows), dtype=np.int64)
    paired_split = np.asarray([row["split"] for row in paired_rows])
    browser_split = np.asarray([row["split"] for row in browser_rows])
    x = np.concatenate([paired_x, browser_x])
    y = np.concatenate([paired_y, browser_y])
    split = np.concatenate([paired_split, browser_split])
    source = np.asarray(["synthetic"] * len(paired_rows) + ["chrome"] * len(browser_rows))
    train = split == "train"
    val = split == "val"
    test = split == "test"
    standardizer = FeatureStandardizer.fit(x[train], GROUP_NAMES)
    values = standardizer.transform(x)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(8, max(1, torch.get_num_threads())))
    torch.manual_seed(17)
    np.random.seed(17)
    group_dims = (102, 413, 192)
    model = CaptureEvidenceNet(group_dims).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    train_values = torch.tensor(values[train], dtype=torch.float32, device=device)
    train_labels = torch.tensor(y[train], dtype=torch.long, device=device)
    best_state = None
    best_validation = -1.0
    history: list[dict[str, float]] = []
    for epoch in range(1, 101):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(train_values)
        loss = torch.nn.functional.cross_entropy(logits, train_labels)
        loss.backward()
        optimizer.step()
        val_prob = probabilities(model, values[val], device)
        accuracy = float(np.mean(val_prob.argmax(axis=1) == y[val]))
        history.append(
            {
                "epoch": float(epoch),
                "loss": float(loss.detach().cpu()),
                "validation_accuracy": accuracy,
            }
        )
        if accuracy > best_validation:
            best_validation = accuracy
            best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    val_prob = probabilities(model, values[val], device)
    test_prob = probabilities(model, values[test], device)
    policy = select_abstention_policy(
        val_prob,
        out_of_distribution_score(values[val]),
        y[val],
        min_coverage=0.80,
    )
    test_result = {
        "predictions": test_prob.argmax(axis=1),
        "accepted": np.ones(len(test_prob), dtype=bool),
    }
    test_source = source[test]
    test_labels = y[test]
    chrome_test = test_source == "chrome"
    synthetic_test = test_source == "synthetic"
    reencoding = pair_reencoding_evaluation(model, standardizer, device)
    metrics = {
        "status": "completed",
        "version": "capture_classifier_v4_no_byte",
        "device": str(device),
        "architecture": {
            "name": "gated_local_chromaticity_residual_frequency_no_byte_markov",
            "feature_count": int(x.shape[1]),
            "groups": list(GROUP_NAMES),
            "group_dims": list(group_dims),
            "byte_markov_predictive_input": False,
            "container_branch_used": False,
        },
        "split_summary": dict(
            Counter(f"{source[i]}:{split[i]}:{y[i]}" for i in range(len(y)))
        ),
        "validation": {
            "accuracy": best_validation,
            "abstention_policy": policy,
        },
        "synthetic_test": {
            "rows": int(synthetic_test.sum()),
            "correct": int(np.sum(test_result["predictions"][synthetic_test] == test_labels[synthetic_test])),
            "accuracy": float(np.mean(test_result["predictions"][synthetic_test] == test_labels[synthetic_test])),
        },
        "chrome_test": {
            "rows": int(chrome_test.sum()),
            "correct": int(np.sum(test_result["predictions"][chrome_test] == 1)),
            "accuracy": float(np.mean(test_result["predictions"][chrome_test] == 1)),
        },
        "matched_reencoding": reencoding,
        "history_tail": history[-5:],
        "warning": (
            "Research-only retraining. Removing byte features reduces one "
            "shortcut but does not establish browser/device generalization."
        ),
    }
    METRICS.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    torch.save(
        {
            "model": model.state_dict(),
            "group_names": GROUP_NAMES,
            "group_dims": group_dims,
            "standardizer_mean": standardizer.mean,
            "standardizer_scale": standardizer.scale,
            "abstention_policy": policy,
        },
        CHECKPOINT,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
