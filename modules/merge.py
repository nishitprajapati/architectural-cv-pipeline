"""
modules/merge.py
----------------
Merge collinear Hough line segments into one representative segment per wall.
"""

import numpy as np
from loguru import logger


def classify_orientation(angle_deg):
    a = ((angle_deg + 180) % 180)
    if a > 90:
        a = 180 - a
    return "horizontal" if a < 45 else "vertical"


def merge_collinear(segments, perp_tol_px=10, bridge_gap_px=20, min_length_px=30):
    h_segs, v_segs = [], []
    for s in segments:
        if classify_orientation(s["angle"]) == "horizontal":
            h_segs.append(s)
        else:
            v_segs.append(s)

    def merge_group(group, axis):
        if not group:
            return []
        perp_coords = np.array([
            (s["y1"] + s["y2"]) / 2 if axis == "x" else (s["x1"] + s["x2"]) / 2
            for s in group
        ])
        order = np.argsort(perp_coords)
        group = [group[i] for i in order]
        perp_coords = perp_coords[order]

        merged = []
        used = [False] * len(group)

        for i, s in enumerate(group):
            if used[i]:
                continue
            cluster = [s]
            used[i] = True
            base_perp = perp_coords[i]
            if axis == "x":
                lo = min(s["x1"], s["x2"]); hi = max(s["x1"], s["x2"])
            else:
                lo = min(s["y1"], s["y2"]); hi = max(s["y1"], s["y2"])

            for j in range(i + 1, len(group)):
                if used[j]:
                    continue
                if abs(perp_coords[j] - base_perp) > perp_tol_px:
                    continue
                t = group[j]
                if axis == "x":
                    tlo = min(t["x1"], t["x2"]); thi = max(t["x1"], t["x2"])
                else:
                    tlo = min(t["y1"], t["y2"]); thi = max(t["y1"], t["y2"])
                if tlo > hi + bridge_gap_px or thi < lo - bridge_gap_px:
                    continue
                cluster.append(t)
                used[j] = True
                lo = min(lo, tlo); hi = max(hi, thi)

            perp = float(np.median([
                (c["y1"] + c["y2"]) / 2 if axis == "x" else (c["x1"] + c["x2"]) / 2
                for c in cluster
            ]))
            length = hi - lo
            if length < min_length_px:
                continue
            if axis == "x":
                merged.append({
                    "x1": int(lo), "y1": int(round(perp)),
                    "x2": int(hi), "y2": int(round(perp)),
                    "angle": 0.0, "length": float(length),
                    "merged_from": len(cluster),
                })
            else:
                merged.append({
                    "x1": int(round(perp)), "y1": int(lo),
                    "x2": int(round(perp)), "y2": int(hi),
                    "angle": 90.0, "length": float(length),
                    "merged_from": len(cluster),
                })
        return merged

    merged_h = merge_group(h_segs, axis="x")
    merged_v = merge_group(v_segs, axis="y")

    logger.info(
        f"Merged: {len(segments)} raw -> {len(merged_h) + len(merged_v)} walls "
        f"(H={len(merged_h)}, V={len(merged_v)})"
    )
    return merged_h + merged_v
