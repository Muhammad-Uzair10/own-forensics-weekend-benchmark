"""Prepare small, local benchmark slices without training or threshold fitting.

The downloader is conservative: CommunityForensics uses Hugging Face streaming,
and the large IMD2020/NIST sources are accepted as user-provided local roots.
It never downloads the full CommunityForensics archive.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def write_manifest(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("image_id", "dataset", "slice", "path", "label", "label_status", "reference_path", "duplicate_expected", "rights_status", "notes")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect_hf_commfor(
    output: Path,
    real_count: int = 1000,
    fake_count: int = 1000,
    shard_count: int = 32,
) -> list[dict[str, str]]:
    from datasets import load_dataset
    import requests

    output.mkdir(parents=True, exist_ok=True)
    listing = requests.get(
        "https://huggingface.co/api/datasets/OwensLab/CommunityForensics-Eval/tree/main",
        params={"recursive": "true", "limit": 1000},
        timeout=60,
    )
    listing.raise_for_status()
    parquet_files = [
        item for item in listing.json()
        if str(item.get("path", "")).startswith("data/")
        and str(item.get("path", "")).endswith(".parquet")
        and int(item.get("size", 0)) <= 25_000_000
    ]
    parquet_files.sort(key=lambda item: item["path"])
    if len(parquet_files) < shard_count:
        raise RuntimeError(f"found only {len(parquet_files)} bounded CompEval shards")
    indexes = np.linspace(0, len(parquet_files) - 1, shard_count, dtype=int)
    selected_files = [parquet_files[int(index)] for index in sorted(set(indexes))]
    urls = [
        "https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval/resolve/main/"
        + item["path"]
        for item in selected_files
    ]
    dataset = load_dataset(
        "parquet",
        data_files={"CompEval": urls},
        split="CompEval",
        streaming=True,
    ).shuffle(seed=42, buffer_size=2000)
    kept = {0: 0, 1: 0}
    rows: list[dict[str, str]] = []
    for source_index, item in enumerate(dataset):
        label = int(item["label"])
        if label not in kept or kept[label] >= (real_count if label == 0 else fake_count):
            continue
        image_data = item["image_data"]
        if isinstance(image_data, list):
            data = bytes(image_data)
        else:
            data = image_data
        image = Image.open(io.BytesIO(data)).convert("RGB")
        category = "real" if label == 0 else "fake"
        filename = f"{category}_{kept[label]:04d}_{item.get('image_name', source_index)}.jpg"
        path = output / filename
        image.save(path, format="JPEG", quality=95)
        rows.append({
            "image_id": f"commfor-{category}-{kept[label]:04d}",
            "dataset": "CommunityForensics-Eval",
            "slice": "CompEval",
            "path": str(path),
            "label": str(label),
            "label_status": "known",
            "reference_path": "",
            "duplicate_expected": "",
            "rights_status": "research_only",
            "notes": json.dumps({
                "source_index": source_index,
                "image_name": item.get("image_name"),
                "model_name": item.get("model_name"),
                "label_mapping_verified": "dataset_card_0_real_1_fake",
                "selected_shard_count": len(selected_files),
            }, sort_keys=True),
        })
        kept[label] += 1
        if kept[0] >= real_count and kept[1] >= fake_count:
            break
    if kept[0] < real_count or kept[1] < fake_count:
        raise RuntimeError(f"stream ended with counts {kept}, requested {real_count}/{fake_count}")
    return rows


def collect_directory(root: Path, dataset: str, slice_name: str, label: int | None = None) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        inferred = label
        lowered = str(path).lower()
        if inferred is None:
            if any(token in lowered for token in ("fake", "ai", "manip", "tamper", "synthetic")):
                inferred = 1
            elif any(token in lowered for token in ("real", "orig", "camera", "authentic")):
                inferred = 0
        rows.append({
            "image_id": f"{dataset}-{slice_name}-{len(rows):06d}",
            "dataset": dataset,
            "slice": slice_name,
            "path": str(path),
            "label": "" if inferred is None else str(inferred),
            "label_status": "known" if inferred in (0, 1) else "unknown",
            "reference_path": "",
            "rights_status": "research_only",
            "notes": "directory collection; verify source license before use",
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("benchmark_cache"))
    parser.add_argument("--manifest", type=Path, default=Path("runs/weekend_benchmark_v1/benchmark_manifest.csv"))
    parser.add_argument("--communityforensics", action="store_true")
    parser.add_argument("--commfor-real", type=int, default=1000)
    parser.add_argument("--commfor-fake", type=int, default=1000)
    parser.add_argument("--commfor-shards", type=int, default=32)
    parser.add_argument("--cifar-root", type=Path)
    parser.add_argument("--imd-root", type=Path)
    args = parser.parse_args()
    rows: list[dict[str, str]] = []
    if args.communityforensics:
        rows.extend(
            collect_hf_commfor(
                args.output / "communityforensics",
                args.commfor_real,
                args.commfor_fake,
                args.commfor_shards,
            )
        )
    if args.cifar_root:
        rows.extend(collect_directory(args.cifar_root, "CIFAR-Synthetic-Evidence", "provided"))
    if args.imd_root:
        rows.extend(collect_directory(args.imd_root, "IMD2020", "provided"))
    if not rows:
        raise SystemExit("provide at least one source flag; no benchmark images were downloaded")
    write_manifest(rows, args.manifest)
    print(json.dumps({"rows": len(rows), "manifest": str(args.manifest), "training": False}, indent=2))


if __name__ == "__main__":
    main()
