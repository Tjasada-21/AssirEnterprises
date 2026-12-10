from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

# Works with:
#   1. RapidOCR v3+ (RapidOCROutput with .boxes / .txts / .scores)
#   2. Legacy rapidocr_onnxruntime tuple ((result, elapse)) or raw list of [4-pt box, text, score]
#   3. Normalized line dicts [{"box": [x1, y1, x2, y2], "text": ..., "confidence": ...}]

_LINE_ID_RE = re.compile(
    r"^(?:(?:LINES?|CORNERS?|COR\.?|PT\.?)\s*)?"
    r"(?P<pts>\d{1,3}(?:\s*(?:[-–—]|to)\s*\d{1,3})+)$",
    re.IGNORECASE,
)
_DIR_TOKEN_RE = re.compile(
    r"^(?:(?:NORTH\s*[- ]?\s*EAST|NORTH\s*[- ]?\s*WEST|SOUTH\s*[- ]?\s*EAST|SOUTH\s*[- ]?\s*WEST|"
    r"NORTHEASTERLY|NORTHWESTERLY|SOUTHEASTERLY|SOUTHWESTERLY|"
    r"NORTHEAST|NORTHWEST|SOUTHEAST|SOUTHWEST|NORTHERLY|SOUTHERLY|EASTERLY|WESTERLY|"
    r"NORTH|SOUTH|EAST|WEST|N\.?\s*E\.?|N\.?\s*W\.?|S\.?\s*E\.?|S\.?\s*W\.?|N|S|E|W|ADJ\.?)"
    r"(?:\s*(?:,|&|/|AND)\s*)?)+$",
    re.IGNORECASE,
)
_PLAN_WRAP_PREFIX_RE = re.compile(
    r"\b(?:PCS|PSD|BSD|CSD|CCS|CAD|PLS|PSU|FLS|SWO|GSS|MSI|MSA|FPA|AP|AS|RS|SP)-[A-Z0-9-]*$",
    re.IGNORECASE,
)


@dataclass
class OcrBox:
    x1: float
    y1: float
    x2: float
    y2: float
    text: str
    score: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def w(self) -> float:
        return max(1e-4, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(1e-4, self.y2 - self.y1)


def normalize_rapidocr_boxes(ocr_output: Any) -> list[OcrBox]:
    """Normalize RapidOCR v3+, legacy tuple/list detections, or line dicts into OcrBox items."""
    boxes_out: list[OcrBox] = []
    if ocr_output is None:
        return boxes_out

    if hasattr(ocr_output, "boxes") and hasattr(ocr_output, "txts"):
        raw_boxes = getattr(ocr_output, "boxes", None)
        raw_txts = getattr(ocr_output, "txts", None)
        raw_scores = getattr(ocr_output, "scores", None)
        if raw_boxes is None or raw_txts is None:
            return boxes_out
        scores_seq = raw_scores if raw_scores is not None else [1.0] * len(raw_txts)
        for pts, txt, sc in zip(raw_boxes, raw_txts, scores_seq):
            txt_s = str(txt or "").strip()
            if not txt_s:
                continue
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            boxes_out.append(OcrBox(min(xs), min(ys), max(xs), max(ys), txt_s, float(sc or 0.0)))
        return boxes_out

    seq = ocr_output[0] if (isinstance(ocr_output, tuple) and len(ocr_output) >= 1) else ocr_output
    if not isinstance(seq, (list, tuple)):
        return boxes_out
    for item in seq:
        if isinstance(item, dict):
            txt_s = str(item.get("text") or "").strip()
            box = item.get("box")
            sc = float(item.get("confidence", 1.0) or 0.0)
            if txt_s and isinstance(box, (list, tuple)) and len(box) == 4:
                boxes_out.append(OcrBox(float(box[0]), float(box[1]), float(box[2]), float(box[3]), txt_s, sc))
            continue
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        pts = item[0]
        txt_s = str(item[1] or "").strip()
        sc = float(item[2]) if len(item) >= 3 and item[2] is not None else 1.0
        if not txt_s or not pts:
            continue
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        boxes_out.append(OcrBox(min(xs), min(ys), max(xs), max(ys), txt_s, sc))
    return boxes_out


def _join_cell_lines(lines: list[OcrBox]) -> str:
    """Join multi-line OCR boxes inside one cell cleanly, rejoining split plan numbers."""
    if not lines:
        return ""
    ordered = sorted(lines, key=lambda b: (round(b.cy / max(1e-4, b.h * 0.55)), b.x1))
    merged_rows: list[list[OcrBox]] = []
    for box in ordered:
        if merged_rows and abs(box.cy - merged_rows[-1][0].cy) <= max(box.h, merged_rows[-1][0].h) * 0.55:
            merged_rows[-1].append(box)
        else:
            merged_rows.append([box])

    line_texts: list[str] = []
    for row in merged_rows:
        row.sort(key=lambda b: b.x1)
        line_texts.append(" ".join(b.text.strip() for b in row if b.text.strip()))

    out = line_texts[0]
    for nxt in line_texts[1:]:
        nxt_clean = nxt.strip()
        if not nxt_clean:
            continue
        if _PLAN_WRAP_PREFIX_RE.search(out.rstrip()) and re.match(r"^[A-Z]?\d[A-Z0-9-]*\b", nxt_clean, re.IGNORECASE):
            out = out.rstrip() + nxt_clean
        else:
            out = out.rstrip() + " " + nxt_clean
    return re.sub(r"\s+", " ", out).strip(" ,;.|")


def crop_cell_for_zoom_ocr(
    image: np.ndarray,
    boxes: list[OcrBox],
    pad_px: int = 12,
    scale: float = 2.5,
) -> np.ndarray | None:
    """Crop and upscale a low-confidence cell for targeted Vision AI re-read."""
    if image is None or not boxes:
        return None
    h, w = image.shape[:2]
    is_normalized = max(b.x2 for b in boxes) <= 1.5 and max(b.y2 for b in boxes) <= 1.5
    sx = float(w) if is_normalized else 1.0
    sy = float(h) if is_normalized else 1.0
    x1 = max(0, int(min(b.x1 * sx for b in boxes)) - pad_px)
    y1 = max(0, int(min(b.y1 * sy for b in boxes)) - pad_px)
    x2 = min(w, int(max(b.x2 * sx for b in boxes)) + pad_px)
    y2 = min(h, int(max(b.y2 * sy for b in boxes)) + pad_px)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    crop = image[y1:y2, x1:x2]
    if scale > 1.0:
        crop = cv2.resize(crop, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return crop


def slice_boundaries_table(
    ocr_output: Any,
    image: np.ndarray | None = None,
    low_conf_threshold: float = 0.78,
    cell_reread_fn: Callable[[np.ndarray, str], str] | None = None,
) -> dict[str, Any]:
    """Spatially reconstruct the 3-column LRA eTitle BOUNDARIES table from (x, y) word boxes."""
    boxes = normalize_rapidocr_boxes(ocr_output)
    if not boxes:
        return {"found": False, "rows": [], "formatted_block": "", "low_conf_cells": []}

    y_top = None
    y_bottom = None
    hdr_line_box = None
    hdr_dir_box = None
    hdr_adj_box = None

    for b in boxes:
        up = b.text.upper()
        if y_top is None and re.search(r"\bBOUNDARIES\b", up):
            y_top = b.y2
        elif re.search(r"\bTIE\s+POINT\b|\bTO\s+CORNER\s+1\b|\bBEARING\b", up):
            if y_top is not None and b.y1 > y_top:
                y_bottom = b.y1 if y_bottom is None else min(y_bottom, b.y1)

    if y_top is None:
        return {"found": False, "rows": [], "formatted_block": "", "low_conf_cells": []}

    med_h = float(np.median([b.h for b in boxes])) if boxes else 20.0
    if y_bottom is None:
        y_bottom = max(b.y2 for b in boxes) + med_h

    band = [b for b in boxes if b.cy >= (y_top - med_h * 0.4) and b.cy <= (y_bottom - med_h * 0.2)]
    if not band:
        return {"found": False, "rows": [], "formatted_block": "", "low_conf_cells": []}

    content_boxes: list[OcrBox] = []
    for b in band:
        up = b.text.upper().strip()
        if b.cy <= y_top + med_h * 4.5:
            if re.fullmatch(r"LINES?", up):
                hdr_line_box = b
                continue
            if re.fullmatch(r"DIRECTIONS?", up):
                hdr_dir_box = b
                continue
            if re.search(r"\bADJOINING\s+LOT", up):
                hdr_adj_box = b
                continue
        if re.search(r"\bBOUNDARIES\b", up):
            continue
        content_boxes.append(b)

    min_x = min(b.x1 for b in band)
    max_x = max(b.x2 for b in band)
    span_x = max(1e-3, max_x - min_x)

    x_dir_start = hdr_dir_box.x1 - med_h * 1.2 if hdr_dir_box else (min_x + span_x * 0.25)
    x_adj_start = hdr_adj_box.x1 - med_h * 1.2 if hdr_adj_box else (min_x + span_x * 0.52)
    if x_adj_start <= x_dir_start + med_h:
        x_dir_start = min_x + span_x * 0.25
        x_adj_start = min_x + span_x * 0.52

    col_line: list[OcrBox] = []
    col_dir: list[OcrBox] = []
    col_adj: list[OcrBox] = []

    for b in content_boxes:
        txt = b.text.strip()
        if not txt or re.fullmatch(r"[-–—.,:|_]+", txt):
            continue
        # Skip rotated vertical serial numbers printed on the far-left LRA margin
        if b.h > b.w * 2.2 and b.x1 < min_x + span_x * 0.08:
            continue
        if b.x1 < x_dir_start and _LINE_ID_RE.match(txt):
            col_line.append(b)
        elif b.x1 < x_adj_start and _DIR_TOKEN_RE.match(txt):
            col_dir.append(b)
        elif b.x1 >= x_adj_start - med_h * 0.8:
            col_adj.append(b)
        else:
            m_combo = re.match(r"^(\d{1,3}(?:\s*[-–—]\s*\d{1,3})+)\s+(.+)$", txt)
            if m_combo and _DIR_TOKEN_RE.match(m_combo.group(2).strip()):
                col_line.append(OcrBox(b.x1, b.y1, b.cx, b.y2, m_combo.group(1).strip(), b.score))
                col_dir.append(OcrBox(b.cx, b.y1, b.x2, b.y2, m_combo.group(2).strip(), b.score))
            elif _LINE_ID_RE.match(txt):
                col_line.append(b)
            elif _DIR_TOKEN_RE.match(txt):
                col_dir.append(b)
            else:
                col_adj.append(b)

    if not col_line or not col_adj:
        return {"found": False, "rows": [], "formatted_block": "", "low_conf_cells": []}

    col_line.sort(key=lambda b: b.cy)
    col_dir.sort(key=lambda b: b.cy)
    col_adj.sort(key=lambda b: b.cy)

    # Measure vertical baseline shift between LINE and ADJOINING columns
    adj_y_shift = 0.0
    if hdr_line_box and hdr_adj_box:
        adj_y_shift = max(-med_h * 1.5, min(med_h * 2.5, hdr_adj_box.cy - hdr_line_box.cy))

    row_centers = [b.cy + adj_y_shift for b in col_line]
    n_rows = len(col_line)
    row_adj_buckets: list[list[OcrBox]] = [[] for _ in range(n_rows)]
    row_dir_buckets: list[list[OcrBox]] = [[] for _ in range(n_rows)]

    for db in col_dir:
        best_i = min(range(n_rows), key=lambda idx: abs(db.cy - col_line[idx].cy))
        row_dir_buckets[best_i].append(db)

    for ab in col_adj:
        assigned = n_rows - 1
        for i in range(n_rows - 1):
            split_y = row_centers[i + 1] - med_h * 0.45
            if ab.cy < split_y:
                assigned = i
                break
        row_adj_buckets[assigned].append(ab)

    rows_out: list[dict[str, Any]] = []
    low_conf_cells: list[dict[str, Any]] = []
    formatted_lines = ["BOUNDARIES:", "LINE DIRECTION ADJOINING LOT(S)"]

    for i, lb in enumerate(col_line):
        pts_norm = re.sub(r"\s*(?:[-–—]|to)\s*", "-", lb.text.strip(), flags=re.IGNORECASE)
        dir_txt = _join_cell_lines(row_dir_buckets[i])
        adj_boxes = row_adj_buckets[i]
        adj_txt = _join_cell_lines(adj_boxes)

        min_conf = min([lb.score] + [b.score for b in adj_boxes]) if adj_boxes else lb.score
        if min_conf < low_conf_threshold:
            cell_info = {
                "row_index": i,
                "line": pts_norm,
                "direction": dir_txt,
                "adjoining": adj_txt,
                "min_confidence": round(min_conf, 3),
            }
            if image is not None and cell_reread_fn is not None and adj_boxes:
                crop = crop_cell_for_zoom_ocr(image, adj_boxes)
                if crop is not None:
                    reread = (cell_reread_fn(crop, adj_txt) or "").strip()
                    if reread:
                        adj_txt = reread
                        cell_info["reread_adjoining"] = reread
            low_conf_cells.append(cell_info)

        if adj_txt:
            rows_out.append(
                {
                    "line": pts_norm,
                    "direction": dir_txt,
                    "adjoining": adj_txt,
                    "confidence": round(min_conf, 3),
                }
            )
            formatted_lines.append(f"{pts_norm} {dir_txt} {adj_txt}".strip() if dir_txt else f"{pts_norm} {adj_txt}")

    return {
        "found": bool(rows_out),
        "rows": rows_out,
        "formatted_block": "\n".join(formatted_lines),
        "low_conf_cells": low_conf_cells,
        "adj_y_shift_px": round(adj_y_shift, 1),
    }


def splice_spatial_boundaries_into_text(raw_text: str, spatial_result: dict[str, Any]) -> str:
    """Replace the noisy BOUNDARIES: block inside a full transcript with the spatially sliced table."""
    if not raw_text or not spatial_result.get("found"):
        return raw_text
    clean_block = str(spatial_result.get("formatted_block") or "").strip()
    if not clean_block:
        return raw_text
    bnd_re = re.compile(
        r"\bBOUNDARIES\s*:[\s\S]*?(?=\bTIE\s+POINT\s*:|\b(?:LINES?|CORNERS?|FROM\s*\|?\s*TO)\s*\|?\s*BEARINGS?\b|\b(?:BEGINNING|COMMENCING|STARTING)\s+AT\b|\bAREA\s*[:=]|$)",
        re.IGNORECASE,
    )
    if bnd_re.search(raw_text):
        return bnd_re.sub(lambda _: clean_block + "\n", raw_text, count=1)
    return raw_text


def slice_image_boundaries(
    image: np.ndarray,
    ocr_engine: Any,
    low_conf_threshold: float = 0.78,
    cell_reread_fn: Callable[[np.ndarray, str], str] | None = None,
) -> dict[str, Any]:
    """Run RapidOCR on an OpenCV image and spatially slice its BOUNDARIES table."""
    raw_out = ocr_engine(image)
    return slice_boundaries_table(
        raw_out,
        image=image,
        low_conf_threshold=low_conf_threshold,
        cell_reread_fn=cell_reread_fn,
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: py -3.11 spatial_table_slicer.py <path_to_land_title_image>")
        raise SystemExit(1)
    img_path = sys.argv[1]
    img = cv2.imread(img_path)
    if img is None:
        print(f"[ERROR] Could not read image: {img_path}")
        raise SystemExit(1)

    try:
        from rapidocr import RapidOCR
        engine = RapidOCR()
    except ImportError:
        from rapidocr_onnxruntime import RapidOCR
        engine = RapidOCR()

    res = slice_image_boundaries(img, engine)
    if not res["found"]:
        print("[INFO] No tabular BOUNDARIES: section detected in this image (prose or page 1/encumbrances).")
        raise SystemExit(0)

    print(f"[OK] Spatially reconstructed {len(res['rows'])} boundary row(s) (baseline shift={res['adj_y_shift_px']} px):\n")
    print(res["formatted_block"])
    if res["low_conf_cells"]:
        print("\n[LOW-CONF CELLS FOR 2.5x ZOOM RE-READ]:")
        for c in res["low_conf_cells"]:
            print(f"  Row {c['row_index'] + 1} ({c['line']}): {c['adjoining']!r} (conf={c['min_confidence']})")