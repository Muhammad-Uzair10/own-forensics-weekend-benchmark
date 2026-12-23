"""Small, deterministic image-forensic feature extractors.

These features are reusable evidence inputs.  They are deliberately not
connected to the AI/real classifier by default: a feature that is useful for
screen recapture must not silently become an AI-generation label shortcut.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image


def _as_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("expected an RGB image with shape (height, width, 3)")
    if array.max(initial=0.0) > 1.0:
        array = array / 255.0
    return np.clip(array, 0.0, 1.0)


def chromaticity_map(image: Image.Image | np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """Return RGB chromaticity (r/sum, g/sum, b/sum) at each pixel.

    Luminance is removed, which is useful for studying display subpixel and
    color-processing evidence.  The returned array has shape HxWx3 and values
    in [0, 1].  It is evidence only; it is not a capture classification.
    """

    rgb = _as_rgb_array(image)
    total = rgb.sum(axis=-1, keepdims=True)
    return rgb / np.maximum(total, epsilon)


def chromaticity_summary(image: Image.Image | np.ndarray) -> np.ndarray:
    """Return deterministic global moments of the chromaticity map."""

    values = chromaticity_map(image).reshape(-1, 3)
    return np.concatenate((values.mean(axis=0), values.std(axis=0))).astype(np.float32)


def byte_transition_matrix(
    data: bytes | bytearray | memoryview | BinaryIO | str | Path,
    bins: int = 16,
    normalize: bool = True,
) -> np.ndarray:
    """Compute a coarse first-order byte-transition/Markov matrix.

    Bytes are quantized into ``bins`` equal-width states.  This is a compact
    container/compression evidence feature, not a semantic image feature.
    Files are read as bytes so the feature can be used before decoding.
    """

    if bins < 2 or bins > 256:
        raise ValueError("bins must be between 2 and 256")
    if isinstance(data, (str, Path)):
        raw = Path(data).read_bytes()
    elif hasattr(data, "read"):
        raw = data.read()
    else:
        raw = bytes(data)
    if len(raw) < 2:
        return np.zeros((bins, bins), dtype=np.float32)
    values = np.frombuffer(raw, dtype=np.uint8)
    states = (values.astype(np.int32) * bins // 256).clip(0, bins - 1)
    matrix = np.zeros((bins, bins), dtype=np.float64)
    np.add.at(matrix, (states[:-1], states[1:]), 1.0)
    if normalize:
        matrix /= max(matrix.sum(), 1.0)
    return matrix.astype(np.float32)


def byte_transition_vector(
    data: bytes | bytearray | memoryview | BinaryIO | str | Path,
    bins: int = 16,
) -> np.ndarray:
    """Flatten the normalized byte-transition matrix for model input."""

    return byte_transition_matrix(data, bins=bins, normalize=True).reshape(-1)


def screen_periodicity_features(
    image: Image.Image | np.ndarray,
    min_period: int = 2,
    max_period: int = 32,
) -> np.ndarray:
    """Summarize directional periodic energy that can occur in screen captures.

    The feature uses luminance gradients and FFT power.  It does not assume a
    particular display pixel pitch and must be validated on real captures.
    Output is [horizontal energy, vertical energy, peak period, peak strength].
    """

    if min_period < 2 or max_period < min_period:
        raise ValueError("invalid period range")
    rgb = _as_rgb_array(image)
    luminance = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(luminance - luminance.mean())))
    power = spectrum * spectrum
    height, width = luminance.shape
    cy, cx = height // 2, width // 2
    horizontal = power[cy, :]
    vertical = power[:, cx]
    horizontal = np.delete(horizontal, min(cx, len(horizontal) - 1))
    vertical = np.delete(vertical, min(cy, len(vertical) - 1))
    horizontal_energy = float(horizontal.sum() / max(power.sum(), 1e-12))
    vertical_energy = float(vertical.sum() / max(power.sum(), 1e-12))

    frequencies = np.fft.rfftfreq(width)
    profile = np.abs(np.fft.rfft(luminance.mean(axis=0) - luminance.mean()))
    valid = (frequencies > 0) & (frequencies >= 1.0 / max_period) & (
        frequencies <= 1.0 / min_period
    )
    if valid.any():
        selected = np.where(valid)[0]
        peak_index = selected[int(np.argmax(profile[selected]))]
        peak_period = float(1.0 / max(frequencies[peak_index], 1e-12))
        peak_strength = float(profile[peak_index] / max(profile[valid].sum(), 1e-12))
    else:
        peak_period, peak_strength = 0.0, 0.0
    return np.asarray(
        [horizontal_energy, vertical_energy, peak_period, peak_strength],
        dtype=np.float32,
    )


def image_from_bytes(data: bytes) -> Image.Image:
    """Decode bytes for callers that already have an upload in memory."""

    with Image.open(BytesIO(data)) as opened:
        return opened.convert("RGB").copy()


def _feature_image(image: Image.Image | np.ndarray, max_side: int = 512) -> np.ndarray:
    """Return a bounded RGB array for deterministic forensic features."""

    if isinstance(image, Image.Image):
        working = image.convert("RGB")
        if max(working.size) > max_side:
            scale = max_side / max(working.size)
            working = working.resize(
                (
                    max(16, round(working.width * scale)),
                    max(16, round(working.height * scale)),
                ),
                Image.Resampling.BILINEAR,
            )
        return np.asarray(working, dtype=np.float32) / 255.0
    array = _as_rgb_array(image)
    height, width = array.shape[:2]
    if max(height, width) <= max_side:
        return array
    row_index = np.linspace(0, height - 1, max_side).astype(np.int32)
    col_index = np.linspace(0, width - 1, max_side).astype(np.int32)
    return array[row_index][:, col_index]


def _summary(values: np.ndarray) -> np.ndarray:
    """Robust low-order statistics used by the capture evidence branches."""

    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size == 0:
        return np.zeros(6, dtype=np.float32)
    centered = values - values.mean()
    scale = float(values.std())
    return np.asarray(
        [
            values.mean(),
            scale,
            np.mean(np.abs(centered)),
            np.quantile(values, 0.05),
            np.quantile(values, 0.95),
            np.mean(np.abs(centered) ** 3) / max(scale**3, 1e-8),
        ],
        dtype=np.float32,
    )


def _grid_cells(array: np.ndarray, grid: int = 4) -> list[np.ndarray]:
    """Split an array into fixed cells, dropping no pixels at the boundaries."""

    height, width = array.shape[:2]
    cells: list[np.ndarray] = []
    for row in range(grid):
        y0, y1 = round(row * height / grid), round((row + 1) * height / grid)
        for column in range(grid):
            x0, x1 = round(column * width / grid), round((column + 1) * width / grid)
            cells.append(array[y0:y1, x0:x1])
    return cells


def local_chromaticity_features(
    image: Image.Image | np.ndarray, grid: int = 4
) -> np.ndarray:
    """Preserve local normalized-RGB color artifacts instead of global moments."""

    rgb = _feature_image(image)
    chroma = rgb / np.maximum(rgb.sum(axis=-1, keepdims=True), 1e-6)
    values = [_summary(chroma)]
    values.extend(_summary(cell) for cell in _grid_cells(chroma, grid))
    return np.concatenate(values).astype(np.float32)


def residual_edge_features(
    image: Image.Image | np.ndarray, grid: int = 4
) -> np.ndarray:
    """Describe local high-pass, edge, and display-boundary evidence."""

    rgb = _feature_image(image)
    luminance = rgb @ np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
    horizontal = np.diff(luminance, axis=1, prepend=luminance[:, :1])
    vertical = np.diff(luminance, axis=0, prepend=luminance[:1, :])
    diagonal = luminance - np.roll(luminance, 1, axis=(0, 1))
    laplacian = (
        -4.0 * luminance
        + np.roll(luminance, 1, axis=0)
        + np.roll(luminance, -1, axis=0)
        + np.roll(luminance, 1, axis=1)
        + np.roll(luminance, -1, axis=1)
    )
    residuals = (horizontal, vertical, diagonal, laplacian)
    features: list[np.ndarray] = []
    for residual in residuals:
        features.append(_summary(residual))
        features.extend(_summary(cell) for cell in _grid_cells(residual, grid))
    gradient = np.hypot(horizontal, vertical)
    edge_thresholds = np.asarray(
        [np.mean(gradient > threshold) for threshold in (0.01, 0.03, 0.08, 0.2)],
        dtype=np.float32,
    )
    direction = np.mean(np.abs(horizontal)) / max(float(np.mean(np.abs(vertical))), 1e-6)
    features.extend([edge_thresholds, np.asarray([direction], dtype=np.float32)])
    return np.concatenate(features).astype(np.float32)


def block_frequency_features(
    image: Image.Image | np.ndarray, grid: int = 4, radial_bins: int = 8
) -> np.ndarray:
    """Retain local FFT energy profiles and directional grid evidence."""

    rgb = _feature_image(image)
    luminance = rgb @ np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
    features: list[np.ndarray] = []
    for cell in _grid_cells(luminance, grid):
        height, width = cell.shape
        if height < 4 or width < 4:
            features.append(np.zeros(radial_bins + 4, dtype=np.float32))
            continue
        spectrum = np.abs(np.fft.fftshift(np.fft.fft2(cell - cell.mean()))) ** 2
        yy, xx = np.indices(spectrum.shape)
        radius = np.sqrt(
            ((yy - (height - 1) / 2) / max(height / 2, 1.0)) ** 2
            + ((xx - (width - 1) / 2) / max(width / 2, 1.0)) ** 2
        )
        total = max(float(spectrum.sum()), 1e-12)
        profile = np.asarray(
            [
                float(spectrum[(radius >= index / radial_bins) & (radius < (index + 1) / radial_bins)].sum())
                / total
                for index in range(radial_bins)
            ],
            dtype=np.float32,
        )
        cy, cx = height // 2, width // 2
        horizontal = np.delete(spectrum[cy], min(cx, width - 1)).sum() / total
        vertical = np.delete(spectrum[:, cx], min(cy, height - 1)).sum() / total
        high = spectrum[radius >= 0.5].sum() / total
        peak = float(spectrum[radius >= 0.2].max(initial=0.0) / total)
        features.append(
            np.concatenate(
                [profile, np.asarray([horizontal, vertical, high, peak], dtype=np.float32)]
            )
        )
    return np.concatenate(features).astype(np.float32)


def _container_features(file_bytes: bytes | bytearray | memoryview) -> np.ndarray:
    """Expose encoder/container evidence as a small, explicitly auditable group."""

    raw = bytes(file_bytes)
    signatures = (
        b"\x89PNG\r\n\x1a\n",
        b"\xff\xd8\xff",
        b"RIFF",
        b"GIF8",
        b"BM",
        b"II*\x00",
        b"MM\x00*",
    )
    marker_counts = (
        b"IHDR",
        b"IDAT",
        b"IEND",
        b"eXIf",
        b"JFIF",
        b"Exif",
        b"ICC_PROFILE",
    )
    values = [float(raw.startswith(signature)) for signature in signatures]
    values.extend(float(raw.count(marker)) / max(len(raw), 1) for marker in marker_counts)
    if raw:
        byte_values = np.frombuffer(raw, dtype=np.uint8)
        histogram = np.bincount(byte_values, minlength=256).astype(np.float64)
        probability = histogram / histogram.sum()
        entropy = -np.sum(probability[probability > 0] * np.log2(probability[probability > 0]))
        values.extend(
            [
                np.log1p(len(raw)),
                entropy / 8.0,
                float(np.mean(byte_values == 0)),
                float(np.mean(byte_values >= 240)),
            ]
        )
    else:
        values.extend([0.0, 0.0, 0.0, 0.0])
    return np.asarray(values, dtype=np.float32)


def capture_feature_groups(
    image: Image.Image | np.ndarray,
    file_bytes: bytes | bytearray | memoryview,
    include_container: bool = False,
) -> dict[str, np.ndarray]:
    """Return the richer multi-branch evidence representation.

    The byte branch keeps the complete 16x16 Markov matrix.  The earlier
    interface reduced that matrix to three statistics, which discarded the
    local transition structure used by byte-level screenshot research.
    """

    markov = byte_transition_matrix(file_bytes, bins=16, normalize=True)
    groups = {
        "chromaticity_local": local_chromaticity_features(image),
        "residual_edge": residual_edge_features(image),
        "frequency_blocks": block_frequency_features(image),
        "byte_markov": np.log1p(markov * 1_000.0).reshape(-1).astype(np.float32),
    }
    if include_container:
        groups["container"] = _container_features(file_bytes)
    return groups


def rich_capture_evidence_features(
    image: Image.Image | np.ndarray,
    file_bytes: bytes | bytearray | memoryview,
) -> dict[str, float]:
    """Flatten :func:`capture_feature_groups` for manifests and diagnostics."""

    flattened: dict[str, float] = {}
    for group, values in capture_feature_groups(
        image, file_bytes, include_container=True
    ).items():
        flattened.update(
            {f"{group}_{index}": float(value) for index, value in enumerate(values)}
        )
    return flattened
