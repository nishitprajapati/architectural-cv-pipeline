"""
modules/calibrate.py
--------------------
Load verified mm-per-pixel scales from config, and provide grid line detection.

Status:
    Scales are MANUAL VERIFICATION inputs (documented in config.yaml and README).
    Auto-derivation via OCR failed on these drawings (sub-15px rotated text,
    fragmented dimension chains). See config.yaml comments for the derivation
    method and cross-check.

    Approach 2 (Vision-LLM) will replace this manual load with an OCR step
    in modules/calibrate_vlm.py — the rest of the pipeline stays identical.
"""

import cv2
import numpy as np
from scipy.signal import find_peaks
from loguru import logger


def load_scale(plan_name: str, cfg: dict) -> float:
    """Return the verified mm/px scale for this plan from config."""
    scales = cfg["calibration"]["scales_mm_per_px"]
    if plan_name not in scales:
        raise KeyError(f"No scale configured for {plan_name}. Available: {list(scales)}")
    scale = float(scales[plan_name])
    logger.info(f"{plan_name}: loaded scale = {scale:.3f} mm/px (from config)")
    return scale


def detect_grid_peaks(bgr: np.ndarray, cfg: dict):
    """
    Detect grid line positions (x for vertical, y for horizontal) via
    cyan colour mask + projection peaks.

    Returns (vx, hy) — lists of pixel positions.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hmin, hmax, smin, smax, vmin, vmax = cfg["calibration"]["hsv_range"]
    mask = cv2.inRange(hsv, np.array([hmin, smin, vmin]),
                             np.array([hmax, smax, vmax]))
    h, w = bgr.shape[:2]

    min_h = int(cfg["calibration"].get("min_peak_height_frac", 0.30) * h)
    min_w = int(cfg["calibration"].get("min_peak_height_frac", 0.30) * w)
    dist = int(cfg["calibration"].get("min_peak_distance_px", 100))

    x_proj = (mask > 0).sum(axis=0)
    y_proj = (mask > 0).sum(axis=1)
    x_peaks, _ = find_peaks(x_proj, height=min_h, distance=dist)
    y_peaks, _ = find_peaks(y_proj, height=min_w, distance=dist)

    vx = list(map(int, x_peaks))
    hy = list(map(int, y_peaks))
    logger.info(f"Grid peaks: V={len(vx)}, H={len(hy)}")
    return vx, hy


if __name__ == "__main__":
    import yaml
    from loguru import logger as _l
    _l.remove()
    _l.add(lambda m: print(m, end=""), level="INFO")

    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    for name in ["FloorPlan1", "FloorPlan2"]:
        scale = load_scale(name, cfg)
        bgr = cv2.imread(f"outputs/{name}.png")
        if bgr is not None:
            vx, hy = detect_grid_peaks(bgr, cfg)
            print(f"=== {name}: scale = {scale:.3f} mm/px ===")
            print(f"   Vertical grid peaks (x):   {vx}")
            print(f"   Horizontal grid peaks (y): {hy}")
            print()
