"""Summarize public-baseline JSONL against the frozen benchmark manifest."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from weekend_benchmark import rank_auc, tpr_at_fpr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    predictions = {}
    with args.predictions.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            predictions[row["image_id"]] = row
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for row in manifest:
        prediction = predictions.get(row["image_id"], {})
        if (
            row.get("label_status") == "known"
            and row.get("label") in {"0", "1"}
            and prediction.get("status") == "completed"
        ):
            grouped[f"{row['dataset']}::{row['slice']}"].append(
                (int(row["label"]), float(prediction["ai_generated_probability"]))
            )
    by_slice = {}
    for name, values in sorted(grouped.items()):
        labels = np.asarray([value[0] for value in values], dtype=np.int64)
        scores = np.asarray([value[1] for value in values], dtype=np.float64)
        by_slice[name] = {
            "rows": len(values),
            "roc_auc": rank_auc(labels, scores),
            "tpr_at_1pct_fpr": tpr_at_fpr(labels, scores, 0.01),
            "tpr_at_5pct_fpr": tpr_at_fpr(labels, scores, 0.05),
            "threshold": 0.5,
            "accuracy_at_0_5": float(np.mean((scores >= 0.5) == labels)),
        }
    result = {
        "status": "completed",
        "model": "buildborderless/CommunityForensics-DeepfakeDet-ViT",
        "score_convention": "single_logit_sigmoid",
        "threshold": 0.5,
        "by_slice": by_slice,
        "warning": "Published comparator output is a model signal, not a provenance or truth verdict.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
