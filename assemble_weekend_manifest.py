"""Combine prepared benchmark manifests without changing any rows."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


FIELDS = (
    "image_id", "dataset", "slice", "path", "label", "label_status",
    "reference_path", "duplicate_expected", "rights_status", "notes",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/weekend_benchmark_v1/benchmark_manifest.csv"))
    parser.add_argument("manifests", type=Path, nargs="+")
    args = parser.parse_args()
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for manifest in args.manifests:
        with manifest.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                image_id = row["image_id"]
                if image_id in seen:
                    raise ValueError(f"duplicate image_id: {image_id}")
                seen.add(image_id)
                rows.append({field: row.get(field, "") for field in FIELDS})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
