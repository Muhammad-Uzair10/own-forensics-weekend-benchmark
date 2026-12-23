"""Build a neutral C2PA public-testfiles manifest.

Directory names provide expected categories only when they are unambiguous.
The C2PA reader remains responsible for pass/fail validation during inference.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".mp4", ".mov", ".pdf", ".wav", ".m4a"}
FIELDS = (
    "image_id", "dataset", "slice", "path", "label", "label_status",
    "reference_path", "duplicate_expected", "rights_status", "notes",
)


def expected_category(path: Path) -> str:
    text = str(path).lower()
    if any(token in text for token in ("unsigned", "no_manifest", "unmanifested")):
        return "unsigned"
    if any(token in text for token in ("bad", "invalid", "broken", "edit", "tamper")):
        return "edited_or_broken"
    if any(token in text for token in ("good", "valid", "manifest")):
        return "valid_candidate"
    return "unknown_category"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/weekend_benchmark_v1/c2pa_manifest.csv"))
    args = parser.parse_args()
    rows = []
    for path in sorted(args.root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        category = expected_category(path)
        rows.append({
            "image_id": f"c2pa-{len(rows):05d}",
            "dataset": "c2pa-public-testfiles",
            "slice": category,
            "path": str(path),
            "label": "",
            "label_status": "unknown",
            "reference_path": "",
            "duplicate_expected": "",
            "rights_status": "research_only",
            "notes": json.dumps({
                "category_source": "directory-name heuristic",
                "reader_result_is_authoritative": True,
                "missing_manifest_policy": "neutral_unknown",
            }, sort_keys=True),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"status": "completed", "rows": len(rows), "manifest": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
