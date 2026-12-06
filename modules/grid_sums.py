"""
modules/grid_sums.py
--------------------
Task 2: grid-wise wall length sums.

Fix v3:
  - Every wall is assigned to its NEAREST grid line (no tolerance filter).
    This matches architectural convention: walls are grouped by their
    nearest grid reference, not rejected for being offset from one.
  - Pandas agg column mismatch fixed.
"""

import os
import cv2
import yaml
import pandas as pd
from loguru import logger

from modules.calibrate import detect_grid_peaks


def assign_walls_to_grids(walls_df, vx, hy):
    """Assign each wall to its NEAREST grid line. Every wall gets a grid."""
    vx_sorted = sorted(vx)
    hy_sorted = sorted(hy)
    v_labels = {x: f"V{i+1}" for i, x in enumerate(vx_sorted)}
    h_labels = {y: f"H{i+1}" for i, y in enumerate(hy_sorted)}

    if not vx_sorted or not hy_sorted:
        logger.warning("No grid peaks detected — cannot assign walls")
        out = walls_df.copy()
        out["grid_id"] = None
        out["grid_type"] = None
        out["grid_px"] = None
        out["distance_px"] = None
        return out

    grid_ids, grid_types, grid_pxs, distances = [], [], [], []

    for _, w in walls_df.iterrows():
        orientation = w["orientation"]

        if orientation == "vertical":
            wall_x = float(w["x1_px"])
            best = min(vx_sorted, key=lambda gx: abs(wall_x - gx))
            grid_ids.append(v_labels[best])
            grid_types.append("vertical")
            grid_pxs.append(best)
            distances.append(round(abs(wall_x - best), 1))
        else:
            wall_y = float(w["y1_px"])
            best = min(hy_sorted, key=lambda gy: abs(wall_y - gy))
            grid_ids.append(h_labels[best])
            grid_types.append("horizontal")
            grid_pxs.append(best)
            distances.append(round(abs(wall_y - best), 1))

    out = walls_df.copy()
    out["grid_id"] = grid_ids
    out["grid_type"] = grid_types
    out["grid_px"] = grid_pxs
    out["distance_px"] = distances
    return out


def summarize_by_grid(assigned_df):
    """Sum wall lengths per grid line."""
    if len(assigned_df) == 0:
        return pd.DataFrame(columns=["grid_type", "grid_id",
                                     "total_length_mm", "wall_count"]), 0

    rows = []
    for (gtype, gid), group in assigned_df.groupby(["grid_type", "grid_id"]):
        rows.append({
            "grid_type": gtype,
            "grid_id": gid,
            "total_length_mm": round(group["length_mm"].sum(), 1),
            "wall_count": len(group),
        })
    summary = pd.DataFrame(rows)

    def sort_key(row):
        return (0 if row["grid_type"] == "vertical" else 1, int(row["grid_id"][1:]))

    summary["_sort"] = summary.apply(sort_key, axis=1)
    summary = summary.sort_values("_sort").drop(columns="_sort").reset_index(drop=True)
    return summary, 0


def run_for_plan(name, cfg):
    walls_csv = f"outputs/{name}_walls.csv"
    if not os.path.exists(walls_csv):
        logger.error(f"Missing {walls_csv}")
        return
    walls_df = pd.read_csv(walls_csv)
    logger.info(f"{name}: {len(walls_df)} walls loaded")

    bgr = cv2.imread(f"outputs/{name}.png")
    if bgr is None:
        logger.error(f"Missing outputs/{name}.png")
        return

    vx, hy = detect_grid_peaks(bgr, cfg)
    logger.info(f"{name}: grid peaks V={len(vx)}, H={len(hy)}")

    assigned = assign_walls_to_grids(walls_df, vx, hy)

    out_assign = f"outputs/{name}_walls_to_grid.csv"
    assigned.to_csv(out_assign, index=False)

    summary, _ = summarize_by_grid(assigned)

    # Remap V1..Vn / H1..Hn to drawing labels (A, B, C... / 1, 2, 3...)
    label_map = cfg.get("grid_labels", {}).get(name, {})
    if label_map:
        v_labels = label_map.get("vertical", [])
        h_labels = label_map.get("horizontal", [])
        for idx, row in summary.iterrows():
            gid = row["grid_id"]
            if row["grid_type"] == "vertical" and gid.startswith("V"):
                try:
                    v_idx = int(gid[1:]) - 1
                    if 0 <= v_idx < len(v_labels):
                        summary.at[idx, "grid_id"] = v_labels[v_idx]
                except ValueError:
                    pass
            elif row["grid_type"] == "horizontal" and gid.startswith("H"):
                try:
                    h_idx = int(gid[1:]) - 1
                    if 0 <= h_idx < len(h_labels):
                        summary.at[idx, "grid_id"] = h_labels[h_idx]
                except ValueError:
                    pass


    out_sum = f"outputs/{name}_grid_sums.csv"
    summary.to_csv(out_sum, index=False)

    print(f"\n=== {name}: grid-wise wall sums ===")
    for _, row in summary.iterrows():
        print(f"  {row['grid_type']:>10} {row['grid_id']:>3}  "
              f"total={row['total_length_mm']:>8.0f} mm  "
              f"(from {row['wall_count']} walls)")

    total_assigned = summary["total_length_mm"].sum() if not summary.empty else 0
    total_all = walls_df["length_mm"].sum()
    pct = 100 * total_assigned / total_all if total_all > 0 else 0
    print(f"  Assigned: {total_assigned:.0f} / {total_all:.0f} mm ({pct:.1f}%)")

    # Distance sanity check — how far are walls from their nearest grid?
    median_dist = assigned["distance_px"].median()
    max_dist = assigned["distance_px"].max()
    print(f"  Wall-to-grid distance: median={median_dist:.0f}px, max={max_dist:.0f}px")


if __name__ == "__main__":
    from loguru import logger as _l
    _l.remove()
    _l.add(lambda m: print(m, end=""), level="INFO")

    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    for name in ["FloorPlan1", "FloorPlan2"]:
        run_for_plan(name, cfg)
        print()
