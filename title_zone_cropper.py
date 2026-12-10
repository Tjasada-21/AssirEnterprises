from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np

try:
    from spatial_table_slicer import normalize_rapidocr_boxes
except ImportError:
    normalize_rapidocr_boxes = None  # type: ignore[assignment]


def _clahe_boost(crop: np.ndarray, clip_limit: float = 2.2) -> np.ndarray:
    """Apply CLAHE contrast enhancement on luminance channel to bring out faint dot-matrix ink."""
    try:
        if crop.ndim == 3:
            lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
            l_ch = clahe.apply(l_ch)
            return cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        return clahe.apply(crop)
    except Exception:
        return crop


def _crop_and_scale(
    image: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    is_norm: bool,
    scale: float = 1.8,
    max_width: int = 2600,
    pad_px: int = 16,
) -> np.ndarray | None:
    if image is None or getattr(image, "size", 0) == 0:
        return None
    h, w = image.shape[:2]
    sx = float(w) if is_norm else 1.0
    sy = float(h) if is_norm else 1.0
    ix1 = max(0, int(round(x1 * sx)) - pad_px)
    iy1 = max(0, int(round(y1 * sy)) - pad_px)
    ix2 = min(w, int(round(x2 * sx)) + pad_px)
    iy2 = min(h, int(round(y2 * sy)) + pad_px)
    if ix2 - ix1 < 24 or iy2 - iy1 < 12:
        return None
    crop = _clahe_boost(image[iy1:iy2, ix1:ix2])
    eff_scale = min(scale, max(1.0, max_width / float(max(1, crop.shape[1]))))
    if eff_scale > 1.03:
        crop = cv2.resize(crop, (0, 0), fx=eff_scale, fy=eff_scale, interpolation=cv2.INTER_CUBIC)
    return crop


def extract_title_zones(
    image: np.ndarray,
    ocr_output: Any = None,
    scale: float = 1.8,
) -> list[tuple[str, np.ndarray]]:
    """Split a land title page into focused high-res horizontal crops:
    - ('metadata', crop): title/lot/plan/owner/location/area/notes block
    - ('boundaries', crop): BOUNDARIES table (or prose 'Bounded on the...' block)
    - ('traverse', crop): TIE POINT + LINE / BEARING / DISTANCE table
    """
    if image is None or getattr(image, "size", 0) == 0:
        return []
    h, w = image.shape[:2]
    if h < 420 or w < 300:
        return []

    boxes = normalize_rapidocr_boxes(ocr_output) if normalize_rapidocr_boxes is not None else []
    if not boxes:
        return []

    is_norm = max(b.x2 for b in boxes) <= 1.5 and max(b.y2 for b in boxes) <= 1.5
    med_h = float(np.median([b.h for b in boxes])) if boxes else (0.015 if is_norm else 20.0)
    min_x = min(b.x1 for b in boxes)
    max_x = max(b.x2 for b in boxes)
    max_y = max(b.y2 for b in boxes)

    y_bnd_top: float | None = None
    y_trav_top: float | None = None

    for b in boxes:
        up = b.text.upper()
        if y_bnd_top is None and re.search(r"\bBOUNDARIES\b|\bBOUNDED\s+ON\b", up):
            y_bnd_top = b.y1
        if y_trav_top is None and re.search(
            r"\bTIE\s+POINT\b|\bTO\s+CORNER\s+1\b|\b(?:LINE|LINES)\s+BEARING\s+DISTANCE\b", up
        ):
            if y_bnd_top is None or b.y1 > y_bnd_top + med_h * 0.5:
                y_trav_top = b.y1

    if y_bnd_top is None and y_trav_top is not None:
        for b in boxes:
            if b.y1 < y_trav_top and re.search(r"\b(?:BOUNDED|BOUND|ADJOINING)\b", b.text.upper()):
                y_bnd_top = b.y1 if y_bnd_top is None else min(y_bnd_top, b.y1)

    if y_bnd_top is None and y_trav_top is None:
        return []

    zones: list[tuple[str, np.ndarray]] = []
    first_table_y = min(y for y in (y_bnd_top, y_trav_top) if y is not None)

    if first_table_y - med_h * 0.5 > (0.04 if is_norm else 35.0):
        meta_crop = _crop_and_scale(
            image, min_x, 0.0, max_x, first_table_y - med_h * 0.3,
            is_norm, scale=scale, pad_px=14
        )
        if meta_crop is not None:
            zones.append(("metadata", meta_crop))

    if y_bnd_top is not None:
        bnd_end = (
            y_trav_top - med_h * 0.3
            if (y_trav_top is not None and y_trav_top > y_bnd_top + med_h)
            else min(max_y, y_bnd_top + med_h * 18.0)
        )
        bnd_crop = _crop_and_scale(
            image, min_x, max(0.0, y_bnd_top - med_h * 0.6), max_x, bnd_end,
            is_norm, scale=max(scale, 2.0), pad_px=16
        )
        if bnd_crop is not None:
            zones.append(("boundaries", bnd_crop))

    if y_trav_top is not None:
        trav_crop = _crop_and_scale(
            image, min_x, max(0.0, y_trav_top - med_h * 0.6), max_x, max_y,
            is_norm, scale=max(scale, 1.9), pad_px=16
        )
        if trav_crop is not None:
            zones.append(("traverse", trav_crop))

    return zones
