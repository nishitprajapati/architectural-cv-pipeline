"""
modules/openings.py
-------------------
Task 3 orchestrator: calls modules.doors and modules.windows, merges,
assigns IDs, writes CSV + annotated image.
"""

import csv
import os
import cv2
import numpy as np
import pandas as pd
from loguru import logger

from modules.doors import detect_doors
from modules.windows import detect_windows


def build_openings(walls_df, bgr, hsv, scale_mm_per_px, cfg):
    doors = detect_doors(walls_df, bgr, hsv, scale_mm_per_px, cfg)
    windows = detect_windows(walls_df, bgr, hsv, scale_mm_per_px, cfg)

    openings = []

    # Doors first — they take priority in conflicts
    for i, d in enumerate(doors, start=1):
        openings.append({
            "opening_id": f"D{i}",
            "type": "door",
            "width_mm": d["width_mm"],
            "associated_wall_id": d["wall_id"],
            "wall_thickness_mm": d["wall_thickness_mm"],
            "x1": d["x1"], "y1": d["y1"],
            "x2": d["x2"], "y2": d["y2"],
            "cx": d["cx"], "cy": d["cy"],
        })

    # Windows — skip if overlapping a door
    win_n = 0
    for w in windows:
        dup = False
        for o in openings:
            if abs(o["cx"] - w["cx"]) < 20 and abs(o["cy"] - w["cy"]) < 20:
                dup = True
                break
        if dup:
            continue
        win_n += 1
        openings.append({
            "opening_id": f"W{win_n}",
            "type": "window",
            "width_mm": w["width_mm"],
            "associated_wall_id": w["wall_id"],
            "wall_thickness_mm": w["wall_thickness_mm"],
            "x1": w["x1"], "y1": w["y1"],
            "x2": w["x2"], "y2": w["y2"],
            "cx": w["cx"], "cy": w["cy"],
        })

    logger.info(f"FINAL: {len(doors)} doors + {win_n} windows "
                f"= {len(openings)} openings")
    return openings


def annotate_openings(bgr, openings):
    """Annotate with full opening ID (D1, D2, W1, W2...) in class colour — LARGE font."""
    vis = bgr.copy()
    for o in openings:
        if o["type"] == "door":
            colour = (0, 0, 255)
        else:
            colour = (255, 0, 0)
        label = o["opening_id"]
        pos = (o["cx"] - 20, o["cy"] + 10)
        # LARGE font: 1.4, black outline, coloured fill
        cv2.putText(vis, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                    (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(vis, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                    colour, 3, cv2.LINE_AA)
    return vis


def write_csv(openings, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["opening_id", "type", "width_mm",
                         "associated_wall_id", "wall_thickness_mm"])
        for o in openings:
            writer.writerow([o["opening_id"], o["type"], o["width_mm"],
                             o["associated_wall_id"], o["wall_thickness_mm"]])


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
        walls_csv = f"outputs/{name}_walls.csv"
        if bgr is None or not os.path.exists(walls_csv):
            print(f"Missing {name} files")
            continue
        walls_df = pd.read_csv(walls_csv)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        scale = load_scale(name, cfg)

        openings = build_openings(walls_df, bgr, hsv, scale, cfg)

        doors = [o for o in openings if o["type"] == "door"]
        wins = [o for o in openings if o["type"] == "window"]
        print(f"\n=== {name}: {len(openings)} openings "
              f"({len(doors)} doors, {len(wins)} windows) ===")
        for o in openings[:10]:
            print(f"  {o['opening_id']:>4} {o['type']:>7} "
                  f"width={o['width_mm']:>6.0f}mm  "
                  f"wall={o['associated_wall_id']:>4}  "
                  f"thick={o['wall_thickness_mm']}mm")
        print(f"  ... ({max(0, len(openings)-10)} more)")

        write_csv(openings, f"outputs/{name}_openings.csv")
        cv2.imwrite(f"outputs/{name}_openings_annotated.png",
                    annotate_openings(bgr, openings))
        print(f"  Saved outputs/{name}_openings.csv")
        print(f"  Saved outputs/{name}_openings_annotated.png")
