"""
main.py — Driver script for the full pipeline.

Usage:
    python main.py

Runs the entire pipeline end-to-end:
    1. PDF -> PNG (render)
    2. Preprocess (HSV cleaning)
    3. Wall detection + measurement (Task 1)
    4. Grid-wise sums (Task 2)
    5. Door/window detection (Task 3 + 4)

All outputs are written to the outputs/ directory.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from loguru import logger

# Configure loguru once
logger.remove()
logger.add(sys.stdout, level="INFO",
           format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}")
logger.add("outputs/pipeline.log", level="DEBUG", rotation="10 MB")


def header(text):
    print()
    print("=" * 70)
    print(f"  {text}")
    print("=" * 70)


def main():
    start_time = time.time()
    Path("outputs").mkdir(parents=True, exist_ok=True)

    # Load config once
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    plans = [Path(p).stem for p in cfg["paths"]["pdfs"]]
    logger.info(f"Pipeline will process: {plans}")

    # =========================================================
    # STEP 1: PDF -> PNG
    # =========================================================
    header("STEP 1 / 5 — PDF to PNG (render)")
    from modules.render import render_pdf_to_png

    input_dir = Path(cfg["paths"]["input_dir"])
    output_dir = Path(cfg["paths"]["output_dir"])
    dpi = int(cfg["render"]["dpi"])

    for pdf_name in cfg["paths"]["pdfs"]:
        pdf_path = input_dir / pdf_name
        out_png = output_dir / f"{Path(pdf_name).stem}.png"
        if out_png.exists() and out_png.stat().st_size > 0:
            logger.info(f"  {out_png.name} exists, skipping render")
        else:
            render_pdf_to_png(str(pdf_path), str(out_png), dpi=dpi)

    # =========================================================
    # STEP 2: Preprocess
    # =========================================================
    header("STEP 2 / 5 — Preprocess (HSV cleaning)")
    from modules.preprocess import preprocess_image

    for name in plans:
        bgr = cv2.imread(f"outputs/{name}.png")
        if bgr is None:
            logger.error(f"  Missing outputs/{name}.png — skipping")
            continue
        preprocess_image(bgr, cfg["preprocess"])
        logger.info(f"  {name}: preprocessed")

    # =========================================================
    # STEP 3: Walls + Measurement (Task 1)
    # =========================================================
    header("STEP 3 / 5 — Wall Detection + Measurement (Task 1)")
    from modules.walls import detect_walls
    from modules.calibrate import load_scale
    from modules.wall_measure import measure_walls, annotate_walls, write_walls_csv

    task1_summary = {}
    for name in plans:
        logger.info(f"  {name}: detecting walls...")
        bgr = cv2.imread(f"outputs/{name}.png")
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        scale = load_scale(name, cfg)
        walls = measure_walls(hsv, scale, cfg, bgr.shape[1])

        # Save CSV
        write_walls_csv(walls, f"outputs/{name}_walls.csv")
        # Save annotated image
        vis = annotate_walls(bgr, walls)
        cv2.imwrite(f"outputs/{name}_walls_annotated.png", vis)

        task1_summary[name] = len(walls)
        logger.info(f"  {name}: {len(walls)} walls measured and annotated")

    # =========================================================
    # STEP 4: Grid Sums (Task 2)
    # =========================================================
    header("STEP 4 / 5 — Grid-wise Wall Sums (Task 2)")
    from modules.grid_sums import run_for_plan

    task2_summary = {}
    for name in plans:
        logger.info(f"  {name}: computing grid sums...")
        run_for_plan(name, cfg)
        # Read the summary back
        df = pd.read_csv(f"outputs/{name}_grid_sums.csv")
        task2_summary[name] = len(df)
        logger.info(f"  {name}: {len(df)} grid lines summed")

    # =========================================================
    # STEP 5: Openings (Task 3 + 4)
    # =========================================================
    header("STEP 5 / 5 — Door & Window Detection (Task 3 + Task 4)")
    from modules.doors import detect_doors
    from modules.windows import detect_windows
    from modules.openings import build_openings, annotate_openings, write_csv

    task3_summary = {}
    for name in plans:
        logger.info(f"  {name}: detecting doors and windows...")
        bgr = cv2.imread(f"outputs/{name}.png")
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        walls_df = pd.read_csv(f"outputs/{name}_walls.csv")
        scale = load_scale(name, cfg)

        openings = build_openings(walls_df, bgr, hsv, scale, cfg)
        write_csv(openings, f"outputs/{name}_openings.csv")

        vis = annotate_openings(bgr, openings)
        cv2.imwrite(f"outputs/{name}_openings_annotated.png", vis)

        doors = sum(1 for o in openings if o["type"] == "door")
        wins = sum(1 for o in openings if o["type"] == "window")
        task3_summary[name] = (doors, wins)
        logger.info(f"  {name}: {doors} doors, {wins} windows")

    # =========================================================
    # FINAL SUMMARY
    # =========================================================
    header("PIPELINE COMPLETE — FINAL SUMMARY")
    elapsed = time.time() - start_time

    print()
    print(f"  Total run time: {elapsed:.1f} seconds")
    print()
    print(f"  {'Plan':<14} {'Walls':<10} {'GridLines':<12} {'Doors':<10} {'Windows':<10}")
    print(f"  {'-'*14} {'-'*10} {'-'*12} {'-'*10} {'-'*10}")
    for name in plans:
        walls_n = task1_summary.get(name, 0)
        grid_n = task2_summary.get(name, 0)
        d, w = task3_summary.get(name, (0, 0))
        print(f"  {name:<14} {walls_n:<10} {grid_n:<12} {d:<10} {w:<10}")

    print()
    print("  Output files (outputs/):")
    required = [
        "FloorPlan1_walls.csv", "FloorPlan1_grid_sums.csv",
        "FloorPlan1_walls_to_grid.csv", "FloorPlan1_openings.csv",
        "FloorPlan1_walls_annotated.png", "FloorPlan1_openings_annotated.png",
        "FloorPlan2_walls.csv", "FloorPlan2_grid_sums.csv",
        "FloorPlan2_walls_to_grid.csv", "FloorPlan2_openings.csv",
        "FloorPlan2_walls_annotated.png", "FloorPlan2_openings_annotated.png",
    ]
    missing = [f for f in required if not Path(f"outputs/{f}").exists()]
    if not missing:
        print(f"  ✅ All {len(required)} deliverable files generated")
    else:
        print(f"  ❌ Missing files: {missing}")

    print()
    print("  Run `python -m modules.<module>` for individual task outputs.")
    print()


if __name__ == "__main__":
    main()
