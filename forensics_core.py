"""Independent phase-1 image-forensics research components.

This module intentionally contains no code imported from the local SPAI or
AlignedForensics repositories.  The implementation is a small, random-init
PyTorch baseline intended for controlled research experiments.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageOps

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


MANIFEST_COLUMNS = (
    "path",
    "label",
    "source_id",
    "generator_id",
    "group_id",
    "rights_status",
    "width",
    "height",
    "format",
    "sha256",
    "split",
)
OPTIONAL_MANIFEST_COLUMNS = (
    "source_dataset",
    "source_license",
    "variant_type",
    "edit_parameters",
    "source_row_index",
    "content_group_id",
    "parent_group_id",
    "capture_session_id",
    "capture_type",
    "capture_label",
    "underlying_label",
    "device_id",
    "display_id",
    "browser_id",
    "os_id",
)
ALL_MANIFEST_COLUMNS = MANIFEST_COLUMNS + OPTIONAL_MANIFEST_COLUMNS
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class Phase1Config:
    """Run controls kept in one serializable object for reproducibility."""

    seed: int = 17
    image_size: int = 224
    batch_size: int = 8
    num_workers: int = 2
    epochs: int = 3
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    grad_accumulation_steps: int = 2
    max_train_batches: Optional[int] = 200
    max_val_batches: Optional[int] = 100
    view_count: int = 4
    amp: bool = True
    localization_loss_weight: float = 0.05
    uncertainty_loss_weight: float = 0.10
    output_dir: str = "/content/own_forensics_runs"
    manifest_path: str = "/content/own_forensics/manifest.csv"
    allow_external_downloads: bool = False
    train_fraction: float = 0.70
    val_fraction: float = 0.15
    test_fraction: float = 0.15

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch; deterministic CUDA is optional."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # The flags are reproducibility defaults.  They can be relaxed for speed
    # after a baseline has been recorded.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def environment_report() -> Dict[str, Any]:
    """Return a compact environment report suitable for an experiment log."""

    report: Dict[str, Any] = {
        "python": os.sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
    }
    if torch.cuda.is_available():
        report["device_name"] = torch.cuda.get_device_name(0)
        report["device_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / (1024**3), 2
        )
    else:
        report["device_name"] = "cpu"
    return report


def hash_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Hash original file bytes, preserving provenance across transformations."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_image(path: str | Path, max_pixels: int = 100_000_000) -> Dict[str, Any]:
    """Verify an image and return dimensions/format/hash for a manifest row."""

    path = Path(path)
    row: Dict[str, Any] = {"path": str(path), "valid": False}
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
            if width < 8 or height < 8:
                raise ValueError("image is smaller than 8x8 pixels")
            if width * height > max_pixels:
                raise ValueError("image exceeds max_pixels")
            row.update(
                {
                    "valid": True,
                    "width": width,
                    "height": height,
                    "format": (image.format or path.suffix.lstrip(".")).lower(),
                    "sha256": hash_file(path),
                }
            )
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _group_key(row: Mapping[str, Any]) -> str:
    content_group = str(row.get("content_group_id", "")).strip()
    if content_group:
        return f"content::{content_group}"
    parent_group = str(row.get("parent_group_id", "")).strip()
    if parent_group:
        return f"parent::{parent_group}"
    explicit_group = str(row.get("group_id", "")).strip()
    if explicit_group:
        return explicit_group
    source = str(row.get("source_id", "")).strip()
    generator = str(row.get("generator_id", "")).strip()
    if source or generator:
        return f"{source or 'unknown_source'}::{generator or 'unknown_generator'}"
    return "unknown_group"


def validate_manifest(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """Validate the explicit schema before any training split is created."""

    errors: List[str] = []
    required = {"path", "label", "source_id", "generator_id", "rights_status"}
    for index, row in enumerate(rows):
        missing = sorted(key for key in required if not str(row.get(key, "")).strip())
        if missing:
            errors.append(f"row {index}: missing {', '.join(missing)}")
        try:
            label = int(row.get("label"))
            if label not in (0, 1):
                errors.append(f"row {index}: label must be 0 or 1")
        except (TypeError, ValueError):
            errors.append(f"row {index}: label is not an integer")
        if str(row.get("rights_status", "")).lower() not in {
            "cleared",
            "owned",
            "licensed",
            "research_only",
        }:
            errors.append(f"row {index}: rights_status must document permission")
        split = str(row.get("split", "")).strip().lower()
        if split and split not in {"train", "val", "test"}:
            errors.append(f"row {index}: split must be train, val, test, or empty")
        capture_type = str(row.get("capture_type", "")).strip()
        if capture_type and capture_type not in {
            "unknown",
            "original_file",
            "digital_screenshot",
            "digital_screenshot_resampled",
            "camera_screen_recapture",
            "physical_screen_photo_simulated",
        }:
            errors.append(f"row {index}: unsupported capture_type")
    return errors


def scan_image_directory(
    root: str | Path,
    label: int,
    source_id: str,
    generator_id: str,
    rights_status: str,
    recursive: bool = True,
) -> List[Dict[str, Any]]:
    """Create manifest rows from a rights-cleared directory.

    The caller must supply provenance fields rather than inferring them from a
    filename.  Invalid files are omitted and reported in the returned rows.
    """

    root = Path(root)
    paths = root.rglob("*") if recursive else root.glob("*")
    rows: List[Dict[str, Any]] = []
    for path in sorted(paths):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        checked = validate_image(path)
        if not checked.get("valid"):
            continue
        checked.update(
            {
                "label": int(label),
                "source_id": source_id,
                "generator_id": generator_id,
                "group_id": f"{source_id}::{generator_id}",
                # Directory scanning cannot infer descendants. Use the supplied
                # source/generator group rather than inventing a per-file
                # content ID that could split near-duplicates.
                "content_group_id": f"{source_id}::{generator_id}",
                "parent_group_id": "",
                "rights_status": rights_status,
                "split": "",
                "capture_type": "unknown",
            }
        )
        rows.append(checked)
    errors = validate_manifest(rows)
    if errors:
        raise ValueError("manifest validation failed: " + "; ".join(errors[:5]))
    return rows


def write_manifest(rows: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    """Write a stable CSV manifest with the documented schema."""

    errors = validate_manifest(rows)
    if errors:
        raise ValueError("cannot write invalid manifest: " + "; ".join(errors[:5]))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ALL_MANIFEST_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in ALL_MANIFEST_COLUMNS})


def read_manifest(path: str | Path) -> List[Dict[str, str]]:
    """Read CSV rows and fail early if required columns are absent."""

    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in MANIFEST_COLUMNS if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"manifest missing columns: {missing}")
        rows = []
        for row in reader:
            normalized = dict(row)
            normalized.setdefault("content_group_id", "")
            normalized.setdefault("parent_group_id", "")
            normalized.setdefault("capture_type", "unknown")
            rows.append(normalized)
    errors = validate_manifest(rows)
    if errors:
        raise ValueError("invalid manifest: " + "; ".join(errors[:5]))
    return rows


def group_aware_split(
    rows: Sequence[Mapping[str, Any]],
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 17,
) -> List[Dict[str, Any]]:
    """Assign whole source/generator groups to train/val/test.

    A source/generator pair is never divided between splits.  This protects
    against near-duplicate images and generator-specific fingerprints leaking
    into validation.  Exact fractions are not promised when groups are large.
    """

    fractions = [train_fraction, val_fraction, test_fraction]
    if any(fraction < 0 for fraction in fractions) or not math.isclose(sum(fractions), 1.0):
        raise ValueError("split fractions must be non-negative and sum to 1")
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        copied = dict(row)
        groups[_group_key(copied)].append(copied)
    rng = random.Random(seed)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    # Keep the split group-safe while also distributing the two labels. A
    # size-only greedy split can put an entire class in one small split, which
    # makes ROC-AUC and calibration summaries undefined.
    group_items.sort(key=lambda item: -len(item[1]))
    targets = [len(rows) * fraction for fraction in fractions]
    class_targets = {
        label: [
            sum(int(row.get("label")) == label for row in rows) * fraction
            for fraction in fractions
        ]
        for label in (0, 1)
    }
    split_sizes = [0, 0, 0]
    split_class_counts = [{0: 0, 1: 0} for _ in range(3)]
    assignments: Dict[str, int] = {}

    group_class_counts = {
        group_name: {
            label: sum(int(row.get("label")) == label for row in group_rows)
            for label in (0, 1)
        }
        for group_name, group_rows in group_items
    }

    def assignment_score(
        split_index: int,
        group_name: str,
        include_size: bool = True,
        focus_label: Optional[int] = None,
    ) -> float:
        group_rows = groups[group_name]
        group_size = len(group_rows)
        next_size = split_sizes[split_index] + group_size
        size_error = (
            (next_size - targets[split_index]) / max(1.0, targets[split_index])
        ) ** 2
        class_error = 0.0
        for label in (0, 1):
            if focus_label is not None and label != focus_label:
                continue
            next_count = (
                split_class_counts[split_index][label]
                + group_class_counts[group_name][label]
            )
            target = class_targets[label][split_index]
            class_error += ((next_count - target) / max(1.0, target)) ** 2
        return class_error + (0.25 * size_error if include_size else 0.0)

    def assign_group(group_name: str, split_index: int) -> None:
        assignments[group_name] = split_index
        split_sizes[split_index] += len(groups[group_name])
        for label in (0, 1):
            split_class_counts[split_index][label] += group_class_counts[group_name][label]

    # Most manifests have groups containing a single label. Assign those
    # groups label-by-label so each class gets representation in every split.
    pure_groups = {
        label: [
            group_name
            for group_name, _ in group_items
            if group_class_counts[group_name][label] > 0
            and group_class_counts[group_name][1 - label] == 0
        ]
        for label in (0, 1)
    }
    for label in (0, 1):
        label_groups = list(pure_groups[label])
        rng.shuffle(label_groups)
        label_groups.sort(key=lambda name: -len(groups[name]))
        for group_name in label_groups:
            split_index = min(
                range(3),
                key=lambda index: assignment_score(
                    index,
                    group_name,
                    include_size=False,
                    focus_label=label,
                ),
            )
            assign_group(group_name, split_index)

    # A group containing both labels must stay intact; place it using the
    # combined class and size objective after pure groups have been assigned.
    for group_name, _ in group_items:
        if group_name in assignments:
            continue
        split_index = min(
            range(3),
            key=lambda index: assignment_score(index, group_name, include_size=True),
        )
        assign_group(group_name, split_index)

    output: List[Dict[str, Any]] = []
    for group_name, group_rows in group_items:
        split_index = assignments[group_name]
        split_name = ("train", "val", "test")[split_index]
        for row in group_rows:
            row["group_id"] = group_name
            row["split"] = split_name
            output.append(row)
    return output


def _square_resize(image: Image.Image, size: int) -> Image.Image:
    """Center crop to square before resizing to remove aspect-ratio surprises."""

    side = min(image.size)
    left = (image.width - side) // 2
    top = (image.height - side) // 2
    cropped = image.crop((left, top, left + side, top + side))
    return cropped.resize((size, size), Image.Resampling.LANCZOS)


def _roundtrip(image: Image.Image, fmt: str, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    save_options = {"quality": quality}
    if fmt == "WEBP":
        save_options["method"] = 6
    image.save(buffer, format=fmt, **save_options)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB").copy()


def pil_to_tensor(image: Image.Image) -> Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def controlled_views(image_path: str | Path, image_size: int = 224) -> Tensor:
    """Return deterministic views used to expose processing sensitivity.

    View order is: clean resize, JPEG, WebP, mild blur, and screenshot-like
    resampling plus JPEG.  These are controlled probes rather than random
    augmentation, so evaluation can measure consistency across the same views.
    """

    with Image.open(image_path) as opened:
        image = opened.convert("RGB").copy()
    base = _square_resize(image, image_size)
    screenshot_small = base.resize(
        (max(32, int(image_size * 0.85)), max(32, int(image_size * 0.85))),
        Image.Resampling.BICUBIC,
    )
    screenshot_like = screenshot_small.resize((image_size, image_size), Image.Resampling.BICUBIC)
    views = [
        base,
        _roundtrip(base, "JPEG", 75),
        _roundtrip(base, "WEBP", 80),
        base.filter(ImageFilter.GaussianBlur(radius=1.1)),
        _roundtrip(screenshot_like, "JPEG", 85),
    ]
    return torch.stack([pil_to_tensor(view) for view in views], dim=0)


class ForensicsDataset(Dataset):
    """Manifest-backed dataset returning a base image and deterministic views."""

    def __init__(self, rows: Sequence[Mapping[str, Any]], image_size: int, view_count: int = 4):
        self.rows = list(rows)
        self.image_size = image_size
        self.view_count = max(1, min(view_count, 5))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.rows[index]
        views = controlled_views(row["path"], self.image_size)[: self.view_count]
        return {
            "image": views[0],
            "views": views,
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "path": str(row["path"]),
        }


def make_loaders(
    rows: Sequence[Mapping[str, Any]],
    config: Phase1Config,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Make loaders after the split has already been assigned."""

    datasets = {
        split: ForensicsDataset(
            [row for row in rows if row.get("split") == split],
            config.image_size,
            config.view_count,
        )
        for split in ("train", "val", "test")
    }
    common = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": config.num_workers > 0,
    }
    train_loader = DataLoader(datasets["train"], shuffle=True, drop_last=False, **common)
    val_loader = DataLoader(datasets["val"], shuffle=False, drop_last=False, **common)
    test_loader = DataLoader(datasets["test"], shuffle=False, drop_last=False, **common)
    return train_loader, val_loader, test_loader


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = min(8, out_channels)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class SmallImageEncoder(nn.Module):
    """Compact encoder sized for T4 experiments with batch sizes of 4-16."""

    def __init__(self, in_channels: int, embedding_dim: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_channels, 24),
            ConvBlock(24, 48),
            ConvBlock(48, 96),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.projection = nn.Sequential(
            nn.Linear(96, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_with_map(x)[0]

    def forward_with_map(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        feature_map = self.features(x)
        embedding = self.projection(self.pool(feature_map).flatten(1))
        return embedding, feature_map


class PatchTokenEncoder(nn.Module):
    """Encode a four-by-four full-coverage patch grid.

    Patch evidence is pooled separately from the global RGB branch so small
    synthesis traces are not discarded by a single center crop.
    """

    def __init__(self, in_channels: int, embedding_dim: int = 128, grid_size: int = 4):
        super().__init__()
        self.grid_size = grid_size
        self.encoder = SmallImageEncoder(in_channels, embedding_dim)
        self.query = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=4,
            dropout=0.10,
            batch_first=True,
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        batch, channels, height, width = x.shape
        target_size = (
            self.grid_size * max(16, height // self.grid_size),
            self.grid_size * max(16, width // self.grid_size),
        )
        tiled = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        patch_height = target_size[0] // self.grid_size
        patch_width = target_size[1] // self.grid_size
        patches = (
            tiled.unfold(2, patch_height, patch_height)
            .unfold(3, patch_width, patch_width)
            .permute(0, 2, 3, 1, 4, 5)
            .contiguous()
            .reshape(batch, self.grid_size * self.grid_size, channels, patch_height, patch_width)
        )
        patch_embeddings = self.encoder(
            patches.reshape(batch * self.grid_size * self.grid_size, channels, patch_height, patch_width)
        ).reshape(batch, self.grid_size * self.grid_size, -1)
        query = self.query.expand(batch, -1, -1)
        pooled, weights = self.attention(query, patch_embeddings, patch_embeddings, need_weights=True)
        return pooled[:, 0], weights[:, 0]


class IndependentForensicsNet(nn.Module):
    """Random-init multi-branch detector with attention and auditable outputs.

    The localization branch is weakly supervised from the image label because
    phase 1 has no pixel masks. Its map is therefore a learned artifact
    *candidate* map, not a validated segmentation.
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        use_patch_spectral: bool = True,
        use_residual_bank: bool = False,
        use_view_attention: bool = False,
        use_radial_spectrum: bool = False,
    ):
        super().__init__()
        self.use_patch_spectral = bool(use_patch_spectral)
        self.use_residual_bank = bool(use_residual_bank)
        self.use_view_attention = bool(use_view_attention)
        self.use_radial_spectrum = bool(use_radial_spectrum)
        self.rgb_branch = SmallImageEncoder(3, embedding_dim)
        self.residual_branch = SmallImageEncoder(
            4 if self.use_residual_bank else 3, embedding_dim
        )
        self.frequency_branch = SmallImageEncoder(1, embedding_dim)
        if self.use_patch_spectral:
            self.patch_branch = PatchTokenEncoder(3, embedding_dim, grid_size=4)
            self.spectral_profile = nn.Sequential(
                nn.Linear(32 if self.use_radial_spectrum else 16 * 16, embedding_dim),
                nn.LayerNorm(embedding_dim),
                nn.GELU(),
            )
        if self.use_view_attention:
            self.view_query = nn.Parameter(torch.zeros(1, 1, embedding_dim))
            self.view_attention = nn.MultiheadAttention(
                embed_dim=embedding_dim,
                num_heads=4,
                dropout=0.10,
                batch_first=True,
            )
        # A fixed Laplacian-like filter makes the residual input explicit.
        kernel = torch.tensor(
            [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
            dtype=torch.float32,
        ) / 4.0
        self.register_buffer("highpass_kernel", kernel.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        residual_bank = torch.zeros(4, 1, 5, 5, dtype=torch.float32)
        residual_bank[0, 0, 1:4, 1:4] = torch.tensor(
            [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]]
        ) / 4.0
        residual_bank[1, 0, 2, 1:4] = torch.tensor([-0.5, 0.0, 0.5])
        residual_bank[2, 0, 1:4, 2] = torch.tensor([-0.5, 0.0, 0.5])
        residual_bank[3, 0, 1:4, 1:4] = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, -12.0, 2.0], [1.0, 2.0, 1.0]]
        ) / 16.0
        if self.use_residual_bank:
            self.register_buffer("residual_bank", residual_bank)
        self.consistency_projection = nn.Sequential(
            nn.Linear(4, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )
        self.branch_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=4,
            dropout=0.10,
            batch_first=True,
        )
        self.fusion_query = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim + 4, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )
        self.uncertainty_head = nn.Sequential(
            nn.Linear(embedding_dim + 4, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.localization_head = nn.Sequential(
            nn.Conv2d(192, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )

    def _residual(self, x: Tensor) -> Tensor:
        if self.use_residual_bank:
            return F.conv2d(x.mean(dim=1, keepdim=True), self.residual_bank, padding=2)
        return F.conv2d(x, self.highpass_kernel, padding=1, groups=3)

    def _frequency(self, x: Tensor) -> Tensor:
        gray = x.mean(dim=1, keepdim=True)
        spectrum = torch.fft.rfft2(gray, norm="ortho").abs()
        spectrum = torch.log1p(spectrum)
        return F.interpolate(spectrum, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def _spectral_profile(self, x: Tensor) -> Tensor:
        gray = x.mean(dim=1, keepdim=True)
        spectrum = torch.fft.fftshift(torch.fft.fft2(gray, norm="ortho")).abs()
        spectrum = torch.log1p(spectrum)
        if self.use_radial_spectrum:
            height, width = spectrum.shape[-2:]
            y = torch.linspace(-1.0, 1.0, height, device=x.device)
            x_axis = torch.linspace(-1.0, 1.0, width, device=x.device)
            radius = torch.sqrt(y[:, None] ** 2 + x_axis[None, :] ** 2)
            bins = torch.clamp((radius / math.sqrt(2.0) * 32).long(), max=31)
            radial = []
            for bin_index in range(32):
                mask = bins == bin_index
                values = spectrum[:, 0][:, mask]
                radial.append(values.mean(dim=1) if values.shape[1] else spectrum[:, 0].mean(dim=(-2, -1)))
            profile = torch.stack(radial, dim=1)
            profile = (profile - profile.mean(dim=1, keepdim=True)) / (
                profile.std(dim=1, keepdim=True, unbiased=False) + 1e-6
            )
            return self.spectral_profile(profile)
        spectrum = (spectrum - spectrum.mean(dim=(-2, -1), keepdim=True)) / (
            spectrum.std(dim=(-2, -1), keepdim=True, unbiased=False) + 1e-6
        )
        return self.spectral_profile(F.adaptive_avg_pool2d(spectrum, (16, 16)).flatten(1))

    def forward(self, image: Tensor, views: Optional[Tensor] = None) -> Dict[str, Tensor]:
        if views is None:
            views = image.unsqueeze(1)
        batch, view_count, channels, height, width = views.shape
        flattened_views = views.reshape(batch * view_count, channels, height, width)
        view_embeddings = self.rgb_branch(flattened_views).reshape(batch, view_count, -1)
        if self.use_view_attention:
            view_query = self.view_query.expand(batch, -1, -1)
            pooled_views, view_attention_weights = self.view_attention(
                view_query, view_embeddings, view_embeddings, need_weights=True
            )
            rgb_features = pooled_views[:, 0]
        else:
            rgb_features = view_embeddings[:, 0]
            view_attention_weights = torch.zeros(
                batch, view_count, device=image.device, dtype=rgb_features.dtype
            )
        residual_features, residual_map = self.residual_branch.forward_with_map(self._residual(image))
        frequency_features, frequency_map = self.frequency_branch.forward_with_map(
            self._frequency(image)
        )
        if self.use_patch_spectral:
            patch_features, patch_attention = self.patch_branch(image)
            spectral_profile = self._spectral_profile(image)
        else:
            patch_features = torch.zeros_like(rgb_features)
            spectral_profile = torch.zeros_like(rgb_features)
            patch_attention = torch.zeros(
                batch, 16, device=image.device, dtype=rgb_features.dtype
            )
        center = F.normalize(view_embeddings.mean(dim=1), dim=1)
        normalized_views = F.normalize(view_embeddings, dim=2)
        cosine_to_center = (normalized_views * center.unsqueeze(1)).sum(dim=2)
        deviations = view_embeddings - view_embeddings.mean(dim=1, keepdim=True)
        consistency = torch.stack(
            (
                cosine_to_center.mean(dim=1),
                cosine_to_center.std(dim=1, unbiased=False),
                deviations.abs().mean(dim=(1, 2)),
                deviations.std(dim=(1, 2), unbiased=False),
            ),
            dim=1,
        )
        branch_tokens = torch.stack(
            (
                rgb_features,
                residual_features,
                frequency_features,
                self.consistency_projection(consistency),
            )
            + (
                (patch_features, spectral_profile)
                if self.use_patch_spectral
                else ()
            ),
            dim=1,
        )
        query = self.fusion_query.expand(batch, -1, -1)
        attended, attention_weights = self.branch_attention(
            query, branch_tokens, branch_tokens, need_weights=True
        )
        attended = attended[:, 0]
        fused = torch.cat((attended, consistency), dim=1)
        logits = self.fusion(fused).squeeze(1)
        probability = torch.sigmoid(logits)
        uncertainty_logit = self.uncertainty_head(fused).squeeze(1)
        uncertainty = torch.sigmoid(uncertainty_logit)
        localization_logits = self.localization_head(
            torch.cat((residual_map, frequency_map), dim=1)
        )
        localization_map = torch.sigmoid(
            F.interpolate(
                localization_logits,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
        )
        return {
            "logits": logits,
            "probability": probability,
            "uncertainty_logit": uncertainty_logit,
            "uncertainty": uncertainty,
            "localization_logits": localization_logits,
            "localization_map": localization_map,
            "attention_weights": attention_weights[:, 0],
            "embedding": fused,
            "consistency": consistency,
            "rgb": rgb_features,
            "residual": residual_features,
            "frequency": frequency_features,
            "patch": patch_features,
            "spectral_profile": spectral_profile,
            "patch_attention": patch_attention,
            "view_attention_weights": view_attention_weights[:, 0],
        }


def _autocast_context(device: torch.device, enabled: bool):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=bool(enabled and device.type == "cuda"),
    )


def _make_scaler(device: torch.device, enabled: bool):
    enabled = bool(enabled and device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = labels == 1
    negatives = labels == 0
    if not positives.any() or not negatives.any():
        return float("nan")
    # Midranks give tied positive/negative pairs half credit, including AMP ties.
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]
    positive_ranks = ranks[positives].sum()
    return float((positive_ranks - positives.sum() * (positives.sum() + 1) / 2) /
                 (positives.sum() * negatives.sum()))


def binary_metrics(
    labels: Sequence[float],
    scores: Sequence[float],
    threshold: Optional[float] = None,
) -> Dict[str, float]:
    """Compute threshold-free and calibrated binary metrics without sklearn."""

    labels_array = np.asarray(labels, dtype=np.int64)
    scores_array = np.asarray(scores, dtype=np.float64)
    probabilities = np.clip(scores_array, 1e-7, 1 - 1e-7)
    if threshold is None:
        best_threshold, best_f1 = 0.5, -1.0
        for candidate in np.linspace(0.05, 0.95, 19):
            predictions = probabilities >= candidate
            true_positive = np.sum((predictions == 1) & (labels_array == 1))
            false_positive = np.sum((predictions == 1) & (labels_array == 0))
            false_negative = np.sum((predictions == 0) & (labels_array == 1))
            precision = true_positive / max(1, true_positive + false_positive)
            recall = true_positive / max(1, true_positive + false_negative)
            f1 = 2 * precision * recall / max(1e-8, precision + recall)
            if f1 > best_f1:
                best_threshold, best_f1 = float(candidate), float(f1)
    else:
        best_threshold = float(np.clip(threshold, 0.0, 1.0))
    predictions = probabilities >= best_threshold
    tp = np.sum((predictions == 1) & (labels_array == 1))
    tn = np.sum((predictions == 0) & (labels_array == 0))
    fp = np.sum((predictions == 1) & (labels_array == 0))
    fn = np.sum((predictions == 0) & (labels_array == 1))
    accuracy = (tp + tn) / max(1, len(labels_array))
    balanced_accuracy = 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    confidence = np.where(predictions, probabilities, 1 - probabilities)
    correctness = (predictions == labels_array).astype(np.float64)
    ece = 0.0
    for lower in np.linspace(0.0, 1.0, 11)[:-1]:
        upper = lower + 0.1
        mask = (confidence >= lower) & (confidence < upper if upper < 1 else confidence <= upper)
        if mask.any():
            ece += mask.mean() * abs(confidence[mask].mean() - correctness[mask].mean())
    brier = float(np.mean((probabilities - labels_array) ** 2))
    return {
        "n": float(len(labels_array)),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2 * precision * recall / max(1e-8, precision + recall)),
        "roc_auc": _safe_auc(labels_array, probabilities),
        "ece": float(ece),
        "brier": brier,
        "threshold": best_threshold,
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool = True,
    max_batches: Optional[int] = None,
    uncertainty_calibration: Optional[Mapping[str, Any]] = None,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    model.eval()
    labels: List[float] = []
    scores: List[float] = []
    uncertainties: List[float] = []
    calibration_fallback = bool(
        uncertainty_calibration is not None
        and uncertainty_calibration.get("fallback", False)
    )
    calibration_applied = bool(
        uncertainty_calibration is not None
        and uncertainty_calibration.get("calibrated", False)
    )
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        image = batch["image"].to(device, non_blocking=True)
        views = batch["views"].to(device, non_blocking=True)
        with _autocast_context(device, amp):
            output = model(image, views)
        labels.extend(batch["label"].cpu().numpy().tolist())
        scores.extend(torch.sigmoid(output["logits"]).float().cpu().numpy().tolist())
        if not calibration_applied:
            calibrated_uncertainty = output["uncertainty"]
        else:
            temperature = max(float(uncertainty_calibration["temperature"]), 1e-4)
            bias = float(uncertainty_calibration["bias"])
            calibrated_uncertainty = torch.sigmoid(
                output["uncertainty_logit"] / temperature + bias
            )
        uncertainties.extend(calibrated_uncertainty.float().cpu().numpy().tolist())
    if not labels:
        return {"n": 0.0}
    metrics = binary_metrics(labels, scores, threshold=threshold)
    label_array = np.asarray(labels, dtype=np.float64)
    score_array = np.asarray(scores, dtype=np.float64)
    uncertainty_array = np.asarray(uncertainties, dtype=np.float64)
    error_targets = (np.rint(score_array) != label_array).astype(np.float64)
    uncertainty_ece = 0.0
    for lower in np.linspace(0.0, 1.0, 11)[:-1]:
        upper = lower + 0.1
        mask = (uncertainty_array >= lower) & (
            uncertainty_array < upper if upper < 1 else uncertainty_array <= upper
        )
        if mask.any():
            uncertainty_ece += mask.mean() * abs(
                uncertainty_array[mask].mean() - error_targets[mask].mean()
            )
    metrics.update(
        {
            "uncertainty_mae": float(np.mean(np.abs(uncertainty_array - error_targets))),
            "uncertainty_brier": float(np.mean((uncertainty_array - error_targets) ** 2)),
            "uncertainty_ece": float(uncertainty_ece),
            "uncertainty_calibrated": float(calibration_applied),
            "uncertainty_calibration_fallback": float(calibration_fallback),
        }
    )
    return metrics


@torch.no_grad()
def _uncertainty_calibration_inputs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
) -> Tuple[Tensor, Tensor]:
    logits: List[Tensor] = []
    targets: List[Tensor] = []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        views = batch["views"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        with _autocast_context(device, amp):
            output = model(image, views)
        logits.append(output["uncertainty_logit"].float())
        targets.append(
            (torch.sigmoid(output["logits"]).float().round() != label).float()
        )
    if not logits:
        return torch.empty(0, device=device), torch.empty(0, device=device)
    return torch.cat(logits), torch.cat(targets)


def fit_uncertainty_calibrator(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool = True,
    min_samples: int = 8,
) -> Dict[str, Any]:
    """Fit a scalar temperature and bias when calibration data are adequate.

    A validation set with too few examples or only one error target class
    cannot identify a useful calibration transform. In that case, return an
    explicit identity fallback and leave the model's uncertainty unchanged.
    """

    was_training = model.training
    model.eval()
    logits, targets = _uncertainty_calibration_inputs(model, loader, device, amp)
    if was_training:
        model.train()
    sample_count = int(len(logits))
    target_classes = sorted(int(value) for value in torch.unique(targets).cpu().tolist())
    identity = {
        "temperature": 1.0,
        "bias": 0.0,
        "calibrated": False,
        "fallback": True,
        "sample_count": sample_count,
        "minimum_samples": int(min_samples),
        "target_classes": target_classes,
    }
    if sample_count < min_samples:
        return {**identity, "reason": "insufficient_samples"}
    if len(target_classes) < 2:
        return {**identity, "reason": "single_target_class"}
    raw_temperature = nn.Parameter(torch.zeros((), device=device))
    bias = nn.Parameter(torch.zeros((), device=device))
    optimizer = torch.optim.LBFGS(
        [raw_temperature, bias], max_iter=50, line_search_fn="strong_wolfe"
    )
    criterion = nn.BCEWithLogitsLoss()

    def closure() -> Tensor:
        optimizer.zero_grad()
        temperature = F.softplus(raw_temperature) + 1e-4
        loss = criterion(logits / temperature + bias, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return {
        "temperature": float((F.softplus(raw_temperature) + 1e-4).detach().cpu()),
        "bias": float(bias.detach().cpu()),
        "calibrated": True,
        "fallback": False,
        "reason": "fitted",
        "sample_count": sample_count,
        "minimum_samples": int(min_samples),
        "target_classes": target_classes,
    }


def _save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    epoch: int,
    metrics: Mapping[str, Any],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "metrics": dict(metrics),
        },
        path,
    )


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Phase1Config,
    device: Optional[torch.device] = None,
) -> List[Dict[str, Any]]:
    """Train with AMP, gradient accumulation, and per-epoch checkpoints."""

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scaler = _make_scaler(device, config.amp)
    criterion = nn.BCEWithLogitsLoss()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, Any]] = []
    best_score = -float("inf")
    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        batches_seen = 0
        for batch_index, batch in enumerate(train_loader):
            if config.max_train_batches is not None and batch_index >= config.max_train_batches:
                break
            image = batch["image"].to(device, non_blocking=True)
            views = batch["views"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)
            with _autocast_context(device, config.amp):
                output = model(image, views)
                classification_loss = criterion(output["logits"], label)
                error_target = (
                    (torch.sigmoid(output["logits"]).detach().round() != label).float()
                )
                uncertainty_loss = F.binary_cross_entropy_with_logits(
                    output["uncertainty_logit"], error_target
                )
                localization_target = label[:, None, None, None].expand_as(
                    output["localization_logits"]
                )
                localization_loss = criterion(
                    output["localization_logits"], localization_target
                )
                loss = (
                    classification_loss
                    + config.uncertainty_loss_weight * uncertainty_loss
                    + config.localization_loss_weight * localization_loss
                ) / config.grad_accumulation_steps
            scaler.scale(loss).backward()
            if (batch_index + 1) % config.grad_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            running_loss += float(loss.detach().cpu()) * config.grad_accumulation_steps
            batches_seen += 1
        if batches_seen and batches_seen % config.grad_accumulation_steps:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        val_metrics = evaluate_model(
            model, val_loader, device, config.amp, config.max_val_batches
        )
        record = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, batches_seen),
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(record)
        _save_checkpoint(
            model, optimizer, scaler, epoch, record, output_dir / f"checkpoint_epoch_{epoch:03d}.pt"
        )
        score = float(val_metrics.get("roc_auc", float("nan")))
        if math.isnan(score):
            score = float(val_metrics.get("f1", 0.0))
        if score >= best_score:
            best_score = score
            _save_checkpoint(model, optimizer, scaler, epoch, record, output_dir / "best.pt")
        print(record)
    return history


def append_experiment_log(path: str | Path, entry: Mapping[str, Any]) -> None:
    """Append a JSON-safe run record while retaining prior experiment history."""

    path = Path(path)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
    else:
        data = {}
    data.setdefault("runs", []).append(
        {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **dict(entry),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
