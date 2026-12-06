"""
modules/walls.py
----------------
Wall detection via skeleton + polyline approximation (Path A).

Strategy:
  1. Color mask (red) -> close gaps -> skeletonize.
  2. Find connected components on skeleton.
  3. For each component, approxPolyDP -> polyline.
  4. Split polyline at corners -> axis-aligned segments.
  5. Merge duplicates (same wall traced twice).
"""

import cv2
import numpy as np
from skimage.morphology import skeletonize
from loguru import logger


def detect_walls(hsv, cfg):
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for (hmin, hmax, smin, smax, vmin, vmax) in cfg["walls"]["hsv_ranges"]["red"]:
        lo = np.array([hmin, smin, vmin]); hi = np.array([hmax, smax, vmax])
        mask |= cv2.inRange(hsv, lo, hi)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Skeletonize
    skel = skeletonize(mask > 0).astype(np.uint8)

    # Find connected components
    n, labels = cv2.connectedComponents(skel, connectivity=8)
    logger.info(f"Skeleton has {n - 1} connected components")

    all_segments = []
    for comp_id in range(1, n):
        comp = (labels == comp_id).astype(np.uint8) * 255
        if np.count_nonzero(comp) < 50:
            continue  # tiny noise
        segs = _trace_polyline(comp)
        all_segments.extend(segs)

    logger.info(f"Raw polyline segments: {len(all_segments)}")
    merged = _dedupe_segments(all_segments, perp_tol=8, angle_tol=5)
    logger.info(f"After dedup: {len(merged)} segments")
    return merged


def _trace_polyline(mask):
    """Trace a binary mask as a polyline, split at corners."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    # Take largest contour
    cnt = max(contours, key=cv2.contourArea)
    epsilon = 2.0
    approx = cv2.approxPolyDP(cnt, epsilon, closed=False)

    if len(approx) < 2:
        return []

    pts = approx.reshape(-1, 2)
    segs = []
    for i in range(len(pts) - 1):
        x1, y1 = int(pts[i][0]), int(pts[i][1])
        x2, y2 = int(pts[i+1][0]), int(pts[i+1][1])
        length = np.hypot(x2 - x1, y2 - y1)
        if length < 20:
            continue
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        # Snap to horizontal or vertical if close
        if abs(angle) < 5: angle = 0.0
        elif abs(abs(angle) - 90) < 5: angle = 90.0 if angle > 0 else -90.0
        elif abs(abs(angle) - 180) < 5: angle = 180.0
        # Only keep near-axis-aligned segments (walls are orthogonal)
        if abs(angle) > 5 and abs(abs(angle) - 90) > 5 and abs(abs(angle) - 180) > 5:
            continue
        segs.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "length_px": float(length), "angle": float(angle),
        })
    return segs


def _dedupe_segments(segments, perp_tol=8, angle_tol=5):
    """Remove segments that trace the same physical wall."""
    segments.sort(key=lambda s: s["length_px"], reverse=True)
    out = []
    for s in segments:
        dup = False
        for o in out:
            if abs(s["angle"] - o["angle"]) > angle_tol and abs(abs(s["angle"] - o["angle"]) - 180) > angle_tol:
                continue
            d = _point_line_dist(s["x1"], s["y1"], o["x1"], o["y1"], o["x2"], o["y2"])
            if d < perp_tol:
                dup = True
                break
        if not dup:
            out.append(s)
    return out


def _point_line_dist(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return np.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    t = max(0, min(1, t))
    return np.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def measure_thickness(mask, x1, y1, x2, y2, half_range=20):
    if abs(x2 - x1) > abs(y2 - y1):
        # horizontal
        xm, ym = (x1 + x2) // 2, (y1 + y2) // 2
        col = mask[max(0, ym-half_range):min(mask.shape[0], ym+half_range), xm]
        on = np.where(col > 0)[0]
        return int(on[-1] - on[0] + 1) if len(on) else 0
    else:
        xm, ym = (x1 + x2) // 2, (y1 + y2) // 2
        row = mask[ym, max(0, xm-half_range):min(mask.shape[1], xm+half_range)]
        on = np.where(row > 0)[0]
        return int(on[-1] - on[0] + 1) if len(on) else 0
