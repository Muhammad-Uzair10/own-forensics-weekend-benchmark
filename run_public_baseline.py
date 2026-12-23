"""Run the frozen CommunityForensics ViT comparator on a benchmark manifest.

This script has no training or calibration.  The model's published output
configuration is used as-is; when its labels are ambiguous, pass
``--positive-index`` explicitly and the choice is recorded in the output.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


MODEL_ID = "buildborderless/CommunityForensics-DeepfakeDet-ViT"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def infer_positive_index(config: Any, explicit: int | None) -> int | None:
    if explicit is not None:
        return explicit
    if int(getattr(config, "num_labels", 2)) == 1:
        return None
    labels = getattr(config, "id2label", {}) or {}
    for index, label in labels.items():
        text = str(label).lower()
        if any(token in text for token in ("fake", "ai", "synthetic", "generated")):
            return int(index)
    raise ValueError("model labels are ambiguous; provide --positive-index after checking the model card")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/weekend_benchmark_v1/public_baseline_predictions.jsonl"))
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--positive-index", type=int)
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification
    except Exception as exc:
        raise SystemExit(f"public baseline unavailable: {type(exc).__name__}: {exc}")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForImageClassification.from_pretrained(args.model).to(device)
    model.eval()
    positive_index = infer_positive_index(model.config, args.positive_index)
    items = rows(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for start in range(0, len(items), args.batch_size):
            batch_rows = items[start : start + args.batch_size]
            images = []
            valid_rows = []
            for row in batch_rows:
                path = Path(row["path"])
                try:
                    with Image.open(path) as opened:
                        images.append(opened.convert("RGB").copy())
                    valid_rows.append(row)
                except Exception as exc:
                    handle.write(json.dumps({
                        "image_id": row["image_id"],
                        "status": "unknown",
                        "reason": f"{type(exc).__name__}: {exc}",
                    }) + "\n")
            if not images:
                continue
            inputs = processor(images=images, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = model(**inputs).logits
                if positive_index is None:
                    probabilities = logits.cpu().numpy()
                else:
                    probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            for row, probability in zip(valid_rows, probabilities):
                if positive_index is None:
                    score = float(1.0 / (1.0 + np.exp(-probability[0])))
                    score_convention = "single_logit_sigmoid"
                else:
                    score = float(probability[positive_index])
                    score_convention = "softmax_positive_index"
                handle.write(json.dumps({
                    "image_id": row["image_id"],
                    "dataset": row["dataset"],
                    "slice": row["slice"],
                    "status": "completed",
                    "model": args.model,
                    "positive_index": positive_index,
                    "score_convention": score_convention,
                    "ai_generated_probability": score,
                    "predicted_label": int(score >= 0.5),
                }) + "\n")
    print(json.dumps({
        "status": "completed",
        "model": args.model,
        "device": str(device),
        "rows": len(items),
        "positive_index": positive_index,
        "score_convention": (
            "single_logit_sigmoid" if positive_index is None else "softmax_positive_index"
        ),
        "threshold": 0.5,
        "warning": "Published comparator output is a model signal, not a provenance or truth verdict.",
    }, indent=2))


if __name__ == "__main__":
    main()
