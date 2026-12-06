"""
modules/doors.py — gap-walking version (the one that worked on FloorPlan1).
"""

import cv2
import numpy as np
from loguru import logger


def _wall_mask_for_class(class_mm, hsv, cfg):
    key = "red" if class_mm == 230 else "blue"
    ranges = cfg["walls"]["hsv_ranges"][key]
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for (hmin, hmax, smin, smax, vmin, vmax) in ranges:
        mask |= cv2.inRange(hsv, np.array([hmin, smin, vmin]),
                                 np.array([hmax, smax, vmax]))
    return mask


def _find_gaps(mask, x1, y1, x2, y2, min_gap_px=8, corner_tol=20):
    length = float(np.hypot(x2 - x1, y2 - y1))
    if length < 1:
        return []
    n = int(length)
    xs = np.linspace(x1, x2, n).astype(int)
    ys = np.linspace(y1, y2, n).astype(int)
    h, w = mask.shape
    on = np.zeros(n, dtype=bool)
    for i, (x, y) in enumerate(zip(xs, ys)):
        if 0 <= x < w and 0 <= y < h and mask[y, x] > 0:
            on[i] = True
    gaps = []
    i = 0
    while i < n:
        if not on[i]:
            j = i
            while j < n and not on[j]:
                j += 1
            if (j - i) >= min_gap_px and i > corner_tol and j < n - corner_tol:
                gaps.append({
                    "len_px": j - i,
                    "x1": int(xs[i]), "y1": int(ys[i]),
                    "x2": int(xs[j - 1]), "y2": int(ys[j - 1]),
                })
            i = j
        else:
            i += 1
    return gaps


def detect_doors(walls_df, bgr, hsv, scale_mm_per_px, cfg):
    """Walk walls, find door-sized gaps (600-1200mm)."""
    op = cfg["openings"]
    min_gap = op.get("min_gap_px", 8)
    min_w = op.get("min_width_mm", 600)
    max_w = 1200  # doors only

    doors = []
    for _, wall in walls_df.iterrows():
        class_mm = int(wall["thickness_class_mm"])
        mask = _wall_mask_for_class(class_mm, hsv, cfg)
        x1, y1 = int(wall["x1_px"]), int(wall["y1_px"])
        x2, y2 = int(wall["x2_px"]), int(wall["y2_px"])
        if np.hypot(x2 - x1, y2 - y1) < 100:
            continue
        gaps = _find_gaps(mask, x1, y1, x2, y2,
                          min_gap_px=min_gap, corner_tol=25)
        for g in gaps:
            w_mm = g["len_px"] * scale_mm_per_px
            if w_mm < min_w or w_mm > max_w:
                continue
            doors.append({
                "x1": g["x1"], "y1": g["y1"],
                "x2": g["x2"], "y2": g["y2"],
                "cx": (g["x1"] + g["x2"]) // 2,
                "cy": (g["y1"] + g["y2"]) // 2,
                "width_mm": round(w_mm, 1),
                "wall_id": wall["wall_id"],
                "wall_thickness_mm": class_mm,
            })

    logger.info(f"Doors (gap-based): {len(doors)}")

    # Merge nearby
    if not doors:
        return doors
    doors.sort(key=lambda d: (d["cx"], d["cy"]))
    merged = []
    for d in doors:
        placed = False
        for m in merged:
            if abs(d["cx"] - m["cx"]) < 40 and abs(d["cy"] - m["cy"]) < 40:
                m["x1"] = min(m["x1"], d["x1"])
                m["y1"] = min(m["y1"], d["y1"])
                m["x2"] = max(m["x2"], d["x2"])
                m["y2"] = max(m["y2"], d["y2"])
                m["cx"] = (m["x1"] + m["x2"]) // 2
                m["cy"] = (m["y1"] + m["y2"]) // 2
                m["width_mm"] = round(
                    max(m["x2"] - m["x1"], m["y2"] - m["y1"]) * scale_mm_per_px, 1)
                placed = True
                break
        if not placed:
            merged.append(dict(d))
    logger.info(f"Doors after merge: {len(merged)}")
    return merged
