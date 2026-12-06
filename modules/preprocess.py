"""
modules/preprocess.py
---------------------
Step 2 of the pipeline: clean the rendered PNG and convert to HSV.
"""

import cv2
import numpy as np
from loguru import logger


def normalize_contrast(bgr: np.ndarray) -> np.ndarray:
    """Per-channel min-max stretch to 0-255. Reduces drift between PDFs."""
    out = np.zeros_like(bgr)
    for i in range(3):
        ch = bgr[:, :, i].astype(np.float32)
        lo, hi = float(ch.min()), float(ch.max())
        if hi - lo < 1e-6:
            out[:, :, i] = bgr[:, :, i]
        else:
            out[:, :, i] = np.clip((ch - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return out


def preprocess_image(bgr: np.ndarray, cfg: dict) -> dict:
    if bgr is None or bgr.size == 0:
        raise ValueError("Empty input image")

    work = bgr.copy()

    if cfg.get("normalize_contrast", True):
        work = normalize_contrast(work)
        logger.debug("Contrast normalised (per-channel min-max)")

    bf = cfg.get("bilateral_filter", {})
    if bf.get("enabled", True):
        work = cv2.bilateralFilter(
            work,
            d=int(bf.get("d", 5)),
            sigmaColor=float(bf.get("sigma_color", 50)),
            sigmaSpace=float(bf.get("sigma_space", 50)),
        )
        logger.debug("Bilateral filter applied")

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    logger.info(f"Preprocessing done — image shape {bgr.shape[1]}x{bgr.shape[0]}")
    return {"hsv": hsv, "bgr_norm": work}


if __name__ == "__main__":
    import sys
    from pathlib import Path
    import yaml
    from loguru import logger as _l

    _l.remove()
    _l.add(lambda m: print(m, end=""), level="INFO")

    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    img_path = "outputs/test_FloorPlan1.png"
    if not Path(img_path).exists():
        print(f"Missing {img_path}. Run `python -m modules.render` first.")
        sys.exit(1)

    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    result = preprocess_image(bgr, cfg["preprocess"])

    hsv_vis = cv2.cvtColor(result["hsv"], cv2.COLOR_HSV2BGR)
    cv2.imwrite("outputs/preprocess_hsv_view.png", hsv_vis)
    cv2.imwrite("outputs/preprocess_bgr_norm.png", result["bgr_norm"])

    h, w = bgr.shape[:2]
    scale = 900.0 / w
    nw, nh = int(w * scale), int(h * scale)
    orig_small = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    norm_small = cv2.resize(result["bgr_norm"], (nw, nh), interpolation=cv2.INTER_AREA)
    side = np.hstack([orig_small, norm_small])
    cv2.putText(side, "ORIGINAL", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(side, "NORMALISED", (nw + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.imwrite("outputs/preprocess_side_by_side.png", side)

    print("\nSaved:")
    print("  outputs/preprocess_hsv_view.png")
    print("  outputs/preprocess_bgr_norm.png")
    print("  outputs/preprocess_side_by_side.png")
