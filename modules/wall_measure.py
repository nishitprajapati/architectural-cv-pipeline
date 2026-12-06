"""
modules/wall_measure.py
-----------------------
Task 1: measured walls with IDs, thickness class, and lengths in mm.

Strategy (Option B — colour metadata classification):
    The drawings encode wall thickness using fill colour:
        - Solid red fill    -> thick structural walls (230 mm)
        - Cyan/blue lines   -> thin partitions (125 mm)
        - Green lines       -> medium walls (150 mm)
    We do NOT measure pixel thickness (walls are outlines, so measuring
    stroke width is meaningless). Instead, we run wall detection
    independently on each colour mask. The mask a wall came from IS its
    thickness class.

    To prevent cyan over-detection (grid lines, door arcs, text), we filter
    the cyan mask before skeletonization:
        - Remove long straight lines (grid lines) via Hough.
        - Remove small components (text) via area.
        - Remove curved components (door arcs) via contour circularity.
"""

import cv2
import numpy as np
from scipy.signal import find_peaks
from loguru import logger


def _classify_orientation(angle_deg):
    a = abs(angle_deg) % 180
    if a > 90:
        a = 180 - a
    return "horizontal" if a < 45 else "vertical"


def _clean_grid_from_mask(mask, img_width):
    """Remove long Hough lines (grid lines) from a mask."""
    lines = cv2.HoughLinesP(mask, 1, np.pi/180, threshold=100,
                            minLineLength=int(img_width * 0.55), maxLineGap=60)
    cleaned = mask.copy()
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.reshape(-1)[:4]
            cv2.line(cleaned, (x1, y1), (x2, y2), 0, 5)   # 5-px erase
    return cleaned


def _remove_small_and_curved(mask, min_area=200, max_circularity=0.55):
    """Remove small text blobs and curved door arcs."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        comp = (labels == i).astype(np.uint8) * 255
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter < 1:
            continue
        circularity = 4 * np.pi * cv2.contourArea(cnt) / (perimeter * perimeter)
        if circularity > max_circularity:
            continue  # discard curved shapes (door arcs)
        out[labels == i] = 255
    return out


def _mask_from_hsv(hsv, ranges):
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for (hmin, hmax, smin, smax, vmin, vmax) in ranges:
        mask |= cv2.inRange(hsv, np.array([hmin, smin, vmin]),
                                 np.array([hmax, smax, vmax]))
    return mask


def _merge_clusters(fragments, orientation, perp_tol, gap_tol):
    if not fragments:
        return []
    perp_axis = "y" if orientation == "horizontal" else "x"
    items = []
    for f in fragments:
        if perp_axis == "y":
            perp = (f["y1"] + f["y2"]) / 2
            lo = min(f["x1"], f["x2"]); hi = max(f["x1"], f["x2"])
        else:
            perp = (f["x1"] + f["x2"]) / 2
            lo = min(f["y1"], f["y2"]); hi = max(f["y1"], f["y2"])
        items.append((perp, lo, hi))
    items.sort(key=lambda t: (t[0], t[1]))
    clusters = []
    for perp, lo, hi in items:
        placed = False
        for c in clusters:
            if abs(c["perp_mean"] - perp) <= perp_tol:
                if lo <= c["hi"] + gap_tol and hi >= c["lo"] - gap_tol:
                    c["items"].append((perp, lo, hi))
                    c["perp_mean"] = np.mean([it[0] for it in c["items"]])
                    c["lo"] = min(c["lo"], lo)
                    c["hi"] = max(c["hi"], hi)
                    placed = True
                    break
        if not placed:
            clusters.append({"perp_mean": perp, "lo": lo, "hi": hi,
                             "items": [(perp, lo, hi)]})
    merged = []
    for c in clusters:
        p = int(round(c["perp_mean"]))
        lo = int(round(c["lo"]))
        hi = int(round(c["hi"]))
        if orientation == "horizontal":
            merged.append({"x1": lo, "y1": p, "x2": hi, "y2": p,
                           "orientation": "horizontal"})
        else:
            merged.append({"x1": p, "y1": lo, "x2": p, "y2": hi,
                           "orientation": "vertical"})
    return merged


def _extract_walls_from_mask(mask, class_mm, scale_mm_per_px, cfg):
    """Skeleton + Hough + merge on a single binary mask."""
    from skimage.morphology import skeletonize

    h, w = mask.shape
    if mask.max() == 0:
        return []

    skel = skeletonize(mask > 0).astype(np.uint8) * 255
    lines = cv2.HoughLinesP(skel, 1, np.pi/180, threshold=15,
                            minLineLength=20, maxLineGap=10)
    if lines is None:
        return []
    segments = []
    for line in lines:
        x1, y1, x2, y2 = line.reshape(-1)[:4]
        length = np.hypot(x2 - x1, y2 - y1)
        if length < 20:
            continue
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        segments.append({"x1": int(x1), "y1": int(y1),
                         "x2": int(x2), "y2": int(y2),
                         "length_px": float(length), "angle": float(angle)})

    wm = cfg["wall_measure"]
    perp = wm.get("merge_perp_tol_px", 15)
    gap = wm.get("merge_gap_tol_px", 100)
    min_len = wm.get("min_wall_length_px", 40)
    colour = tuple(wm["thickness_classes_mm"].get(class_mm, [128,128,128]))

    h_f = [s for s in segments if _classify_orientation(s["angle"]) == "horizontal"]
    v_f = [s for s in segments if _classify_orientation(s["angle"]) == "vertical"]
    merged = _merge_clusters(h_f, "horizontal", perp, gap) + \
             _merge_clusters(v_f, "vertical", perp, gap)

    walls = []
    for m in merged:
        length_px = float(np.hypot(m["x2"] - m["x1"], m["y2"] - m["y1"]))
        if length_px < min_len:
            continue
        walls.append({
            "x1": m["x1"], "y1": m["y1"], "x2": m["x2"], "y2": m["y2"],
            "orientation": m["orientation"],
            "length_px": round(length_px, 1),
            "length_mm": round(length_px * scale_mm_per_px, 1),
            "thickness_class_mm": class_mm,
            "thickness_mm": class_mm,
            "colour_bgr": colour,
        })
    return walls


def measure_walls(hsv, scale_mm_per_px, cfg, img_width):
    """Task 1 entry point: dual-mask colour classification."""
    wm = cfg["wall_measure"]
    red_class = int(wm.get("red_mask_thickness_class_mm", 230))
    cyan_class = int(wm.get("cyan_mask_thickness_class_mm", 125))

    # --- Thick walls (red fill) ---
    red_mask = _mask_from_hsv(hsv, cfg["walls"]["hsv_ranges"]["red"])
    logger.info(f"Red mask: {int((red_mask > 0).sum())} px")
    thick = _extract_walls_from_mask(red_mask, red_class, scale_mm_per_px, cfg)
    logger.info(f"Thick ({red_class}mm) walls: {len(thick)}")

    # --- Thin walls (cyan outlines) with aggressive filtering ---
    cyan_mask = _mask_from_hsv(hsv, cfg["walls"]["hsv_ranges"]["blue"])
    logger.info(f"Cyan mask (raw): {int((cyan_mask > 0).sum())} px")
    cyan_clean = _clean_grid_from_mask(cyan_mask, img_width)
    logger.info(f"Cyan mask (grid removed): {int((cyan_clean > 0).sum())} px")
    cyan_clean = _remove_small_and_curved(cyan_clean, min_area=400, max_circularity=0.5)
    logger.info(f"Cyan mask (curved/small removed): {int((cyan_clean > 0).sum())} px")
    thin = _extract_walls_from_mask(cyan_clean, cyan_class, scale_mm_per_px, cfg)
    logger.info(f"Thin ({cyan_class}mm) walls: {len(thin)}")

    walls = thick + thin
    walls.sort(key=lambda w: (min(w["y1"], w["y2"]), min(w["x1"], w["x2"])))
    for i, w in enumerate(walls, start=1):
        w["id"] = f"W{i}"
    logger.info(f"Total walls: {len(walls)} ({len(thick)} thick, {len(thin)} thin)")
    return walls


def annotate_walls(bgr, walls):
    """Coloured line per wall + large RED ID label."""
    vis = bgr.copy()
    for w in walls:
        colour = w["colour_bgr"]
        cv2.line(vis, (w["x1"], w["y1"]), (w["x2"], w["y2"]), colour, 3)
        mid_x = (w["x1"] + w["x2"]) // 2
        mid_y = (w["y1"] + w["y2"]) // 2
        label = w["id"]
        # Large RED text, black outline, bigger font
        pos = (mid_x - 15, mid_y - 6)
        cv2.putText(vis, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(vis, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 0, 255), 2, cv2.LINE_AA)

    legend_y = bgr.shape[0] - 90
    for i, (mm, col) in enumerate([(125, (0, 0, 255)),
                                    (150, (255, 0, 0)),
                                    (230, (0, 255, 0))]):
        yy = legend_y + i * 25
        cv2.rectangle(vis, (10, yy), (40, yy + 18), col, -1)
        cv2.putText(vis, f"{mm} mm", (50, yy + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return vis


def write_walls_csv(walls, csv_path):
    import csv, os
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "wall_id", "orientation", "x1_px", "y1_px", "x2_px", "y2_px",
            "length_px", "length_mm", "thickness_class_mm", "colour_hex",
        ])
        for w in walls:
            b, g, r = w["colour_bgr"]
            writer.writerow([
                w["id"], w["orientation"],
                w["x1"], w["y1"], w["x2"], w["y2"],
                w["length_px"], w["length_mm"],
                w["thickness_class_mm"], f"#{r:02X}{g:02X}{b:02X}",
            ])
    logger.info(f"Wrote {csv_path}")


if __name__ == "__main__":
    import yaml
    from loguru import logger as _l
    _l.remove()
    _l.add(lambda m: print(m, end=""), level="INFO")

    from modules.calibrate import load_scale

    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    for name in ["FloorPlan1", "FloorPlan2"]:
        bgr = cv2.imread(f"outputs/{name}.png")
        if bgr is None:
            continue
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        scale = load_scale(name, cfg)

        walls = measure_walls(hsv, scale, cfg, img_width=bgr.shape[1])
        print(f"\n=== {name}: {len(walls)} walls ===")
        for w in walls[:8]:
            print(f"  {w['id']:>4} {w['orientation']:>10} "
                  f"len={w['length_mm']:>7.0f}mm  class={w['thickness_class_mm']}mm")
        print(f"  ... ({max(0, len(walls)-8)} more)")

        cv2.imwrite(f"outputs/{name}_walls_annotated.png", annotate_walls(bgr, walls))
        write_walls_csv(walls, f"outputs/{name}_walls.csv")
