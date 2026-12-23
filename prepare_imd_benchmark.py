"""Create fixed IMD2020 control, messaging, and duplicate slices.

The IMD2020 archive is supplied by the operator after license/terms review.
This script does not download it or alter source files. Sampling uses seed 42.
Duplicate thresholds remain frozen in ``weekend_benchmark.py``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageEnhance

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
FIELDS = (
    "image_id", "dataset", "slice", "path", "label", "label_status",
    "reference_path", "duplicate_expected", "rights_status", "notes",
)


def save(image: Image.Image, path: Path, fmt: str, **kwargs: object) -> None:
    output = BytesIO()
    image.convert("RGB").save(output, format=fmt, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(output.getvalue())


def fit_max(image: Image.Image, maximum: int) -> Image.Image:
    scale = min(1.0, maximum / max(image.size))
    if scale >= 1.0:
        return image.copy()
    return image.resize(
        (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
        Image.Resampling.LANCZOS,
    )


def sample_files(root: Path, count: int) -> list[Path]:
    candidates = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED
    )
    if len(candidates) < count:
        raise RuntimeError(f"need {count} camera images, found {len(candidates)}")
    return sorted(random.Random(42).sample(candidates, count))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("benchmark_cache/imd2020_prepared"))
    parser.add_argument("--count", type=int, default=1000)
    args = parser.parse_args()
    files = args.output / "files"
    originals = args.output / "originals"
    files.mkdir(parents=True, exist_ok=True)
    originals.mkdir(parents=True, exist_ok=True)
    selected = sample_files(args.source_root, args.count)
    original_paths: list[Path] = []
    rows: list[dict[str, str]] = []

    for index, source in enumerate(selected):
        with Image.open(source) as opened:
            image = opened.convert("RGB").copy()
        reference = originals / f"camera_{index:04d}.png"
        save(image, reference, "PNG")
        original_paths.append(reference)
        variants = (
            ("original_exif_stripped", image, "PNG", {}),
            ("resize1600_jpeg75", fit_max(image, 1600), "JPEG", {"quality": 75, "optimize": True}),
            ("resize1280_jpeg65_double_save", fit_max(image, 1280), "JPEG", {"quality": 65, "optimize": True}),
        )
        for variant, transformed, fmt, options in variants:
            path = files / f"camera_{index:04d}__{variant}.{fmt.lower()}"
            save(transformed, path, fmt, **options)
            if variant.endswith("double_save"):
                with Image.open(path) as reopened:
                    save(reopened, path, "JPEG", quality=65, optimize=True)
            rows.append({
                "image_id": f"imd-camera-{index:04d}-{variant}",
                "dataset": "IMD2020",
                "slice": variant,
                "path": str(path),
                "label": "0",
                "label_status": "known",
                "reference_path": str(reference),
                "duplicate_expected": "",
                "rights_status": "research_only",
                "notes": json.dumps({"source_path": str(source), "seed": 42}, sort_keys=True),
            })

    query_indexes = random.Random(42).sample(range(len(original_paths)), min(200, len(original_paths)))
    for query_number, source_index in enumerate(query_indexes):
        reference = original_paths[source_index]
        with Image.open(reference) as opened:
            image = opened.convert("RGB").copy()
        transform = query_number % 4
        path = files / f"duplicate_{query_number:04d}.jpg"
        if transform == 0:
            save(fit_max(image, 1280), path, "JPEG", quality=65, optimize=True)
            variant = "duplicate_whatsapp_resize"
        elif transform == 1:
            crop = image.crop((
                int(image.width * .03), int(image.height * .03),
                int(image.width * .97), int(image.height * .97),
            ))
            save(crop, path, "JPEG", quality=78, optimize=True)
            variant = "duplicate_crop"
        elif transform == 2:
            save(ImageEnhance.Brightness(image).enhance(1.04), path, "JPEG", quality=78, optimize=True)
            variant = "duplicate_brightness"
        else:
            save(image, path, "JPEG", quality=65, optimize=True)
            variant = "duplicate_jpeg_recompression"
        rows.append({
            "image_id": f"imd-duplicate-{query_number:04d}",
            "dataset": "IMD2020",
            "slice": variant,
            "path": str(path),
            "label": "0",
            "label_status": "known",
            "reference_path": str(reference),
            "duplicate_expected": "match",
            "rights_status": "research_only",
            "notes": json.dumps({"reference_index": source_index, "seed": 42}, sort_keys=True),
        })

    selected_query_sources = {selected[index] for index in query_indexes}
    nonduplicates = [source for source in selected if source not in selected_query_sources]
    if len(nonduplicates) < 200:
        nonduplicates = selected
    for number, source in enumerate(nonduplicates[:200]):
        with Image.open(source) as opened:
            image = opened.convert("RGB").copy()
        path = files / f"similar_nonduplicate_{number:04d}.jpg"
        save(fit_max(image, 1280), path, "JPEG", quality=65, optimize=True)
        rows.append({
            "image_id": f"imd-similar-nonduplicate-{number:04d}",
            "dataset": "IMD2020",
            "slice": "visually_similar_nonduplicate",
            "path": str(path),
            "label": "0",
            "label_status": "known",
            "reference_path": "",
            "duplicate_expected": "no_match",
            "rights_status": "research_only",
            "notes": json.dumps({"source_path": str(source), "seed": 42}, sort_keys=True),
        })

    manifest = args.output / "imd_benchmark_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "status": "completed",
        "rows": len(rows),
        "camera_controls": args.count * 3,
        "duplicate_queries": min(200, args.count),
        "similar_nonduplicates": min(200, args.count),
        "manifest": str(manifest),
        "seed": 42,
    }, indent=2))


if __name__ == "__main__":
    main()
