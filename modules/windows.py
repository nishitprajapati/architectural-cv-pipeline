"""
modules/windows.py
------------------
Window detection via wall-mask hole analysis, classified by width >= 1200mm.

Self-contained: no imports from doors.py.
"""

import cv2
import numpy as np
from loguru import logger


def _combined_wall_mask(hsv, cfg):
    red_ranges = cfg["walls"]["hsv_ranges"]["red"]
    cyan_ranges = cfg["walls"]["hsv_ranges"]["blue"]
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for r in (red_ranges, cyan_ranges):
        for (hmin, hmax, smin, smax, vmin, vmax) in r:
            mask |= cv2.inRange(hsv, np.array([hmin, smin, vmin]),
                                     np.array([hmax, smax, vmax]))
    return mask


def _find_all_holes(wall_mask, scale_mm_per_px, cfg):
    op = cfg["openings"]
    min_w = op.get("min_width_mm", 600)
    max_w = op.get("max_width_mm", 3500)
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(wall_mask, cv2.MORPH_CLOSE, kernel)
    inverted = cv2.bitwise_not(closed)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(inverted, 8)

    holes = []
    h, w = wall_mask.shape
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if x == 0 or y == 0 or x + ww == w or y + hh == h:
            continue
        min_dim_px = min(ww, hh)
        max_dim_px = max(ww, hh)
        if min_dim_px > 40:
            continue
        length_mm = max_dim_px * scale_mm_per_px
        if length_mm < min_w or length_mm > max_w:
            continue
        if max_dim_px / max(min_dim_px, 1) < 1.5:
            continue
        holes.append({
            "x": x, "y": y, "w": ww, "h": hh,
            "cx": int(centroids[i][0]),
            "cy": int(centroids[i][1]),
            "length_mm": round(length_mm, 1),
        })
    logger.info(f"Windows: wall-mask holes: {len(holes)}")
    return holes


def _nearest_wall(cx, cy, walls_df):
    best_wall, best_dist = None, float("inf")
    for _, wall in walls_df.iterrows():
        x1, y1 = wall["x1_px"], wall["y1_px"]
        x2, y2 = wall["x2_px"], wall["y2_px"]
        dx, dy = x2 - x1, y2 - y1
        if dx == 0 and dy == 0:
            d = np.hypot(cx - x1, cy - y1)
        else:
            t = ((cx - x1) * dx + (cy - y1) * dy) / (dx * dx + dy * dy)
            t = max(0, min(1, t))
            d = np.hypot(cx - (x1 + t*dx), cy - (y1 + t*dy))
        if d < best_dist:
            best_dist, best_wall = d, wall
    return best_wall, best_dist


def detect_windows(walls_df, bgr, hsv, scale_mm_per_px, cfg):
    wall_mask = _combined_wall_mask(hsv, cfg)
    holes = _find_all_holes(wall_mask, scale_mm_per_px, cfg)

    WINDOW_MIN_MM = 1200
    windows = []
    for hole in holes:
        if hole["length_mm"] < WINDOW_MIN_MM:
            continue
        wall, dist = _nearest_wall(hole["cx"], hole["cy"], walls_df)
        if wall is None or dist > 150:
            continue
        windows.append({
            "x1": hole["x"], "y1": hole["y"],
            "x2": hole["x"] + hole["w"], "y2": hole["y"] + hole["h"],
            "cx": hole["cx"], "cy": hole["cy"],
            "width_mm": hole["length_mm"],
            "wall_id": wall["wall_id"],
            "wall_thickness_mm": int(wall["thickness_class_mm"]),
        })

    logger.info(f"Windows (width >= {WINDOW_MIN_MM}mm): {len(windows)}")

    if not windows:
        return windows
    windows.sort(key=lambda w: (w["cx"], w["cy"]))
    merged = []
    for w in windows:
        placed = False
        for m in merged:
            if abs(w["cx"] - m["cx"]) < 50 and abs(w["cy"] - m["cy"]) < 50:
                m["x1"] = min(m["x1"], w["x1"])
                m["y1"] = min(m["y1"], w["y1"])
                m["x2"] = max(m["x2"], w["x2"])
                m["y2"] = max(m["y2"], w["y2"])
                m["cx"] = (m["x1"] + m["x2"]) // 2
                m["cy"] = (m["y1"] + m["y2"]) // 2
                m["width_mm"] = round(
                    max(m["x2"] - m["x1"], m["y2"] - m["y1"]) * scale_mm_per_px, 1)
                placed = True
                break
        if not placed:
            merged.append(dict(w))
    logger.info(f"Windows after merge: {len(merged)} (was {len(windows)})")
    return merged
