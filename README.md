# Architectural Floor Plan Analysis — CV & Hybrid VLM Pipeline

Automated extraction, measurement, and structural association of walls, grid lines, doors, and windows from architectural floor plans (`FloorPlan1` and `FloorPlan2`), calibrated in **millimetres (`mm`)**.

This repository is organized into two specialized solution branches representing progressive engineering approaches to the assignment tasks:

| Branch | Approach | Scope | Key Strength | 
| ----- | ----- | ----- | ----- | 
| **`main`** | Repository Overview & Navigation | Documentation & index | High-level comparison, architecture summary, and branch guide | 
| **`approach-1-classical`** *(or default classical branch)* | Pure Classical Computer Vision | All 4 Tasks (Walls, Grid Sums, Doors, Windows, Associations) | Fully offline, deterministic, zero external API/GPU dependencies (\~21s runtime) | 
| **`approach-2-hybrid`** | Hybrid VLM + OpenCV Geometry | Task 3 & Task 4 (Door-Specific Detection, Measurement & Wall Association) | Solves low-DPI thin door-arc detection bottleneck on `FloorPlan2` via VLM localization + OpenCV edge-span measurement | 

## Overall Problem & Solution Architecture

Architectural CAD drawings exported to raster images present two core challenges:

1. **Semantic Ambiguity:** Wall thickness is encoded by colour (`Red` = `230 mm` structural, `Cyan` = `125 mm` partition), while door swing arcs in dense plans (`FloorPlan2`) can degrade to 1–2 px strokes indistinguishable from text glyphs.

2. **Physical Calibration:** Pixel coordinates must be mapped reliably to real-world millimetres (`12.50 mm/px` for `FloorPlan1`, `7.62 mm/px` for `FloorPlan2`).

To address these challenges cleanly, the project separates deterministic geometric measurement from semantic feature extraction:

```
                         ┌───────────────────────────┐
                         │   Architectural PDFs /    │
                         │   Floor Plan Drawings     │
                         └─────────────┬─────────────┘
                                       │
              ┌────────────────────────┴────────────────────────┐
              ▼                                                 ▼
┌───────────────────────────┐                     ┌───────────────────────────┐
│   Approach 1: Classical   │                     │   Approach 2: Hybrid      │
│   ─────────────────────   │                     │   ─────────────────────   │
│ • HSV Masks & Skeletons   │                     │ • VLM Door Markers (HSV)  │
│ • Hough Merge & Grid Sums │                     │ • Resolution Scaling      │
│ • Gap-Walking Openings    │                     │ • Orthogonal Wall Snap    │
│ • Full Tasks 1–4 Output   │                     │ • Bounded Canny Span (mm) │
└───────────────────────────┘                     └───────────────────────────┘

```

## What to Find Where

### 1. Approach 1 — Pure Classical CV

Switch to the classical CV branch (`git checkout main` / `git checkout approach-1-classical`) to inspect the end-to-end offline pipeline:

* **Driver & Config:** `main.py`, `config.yaml`

* **Core Modules (`modules/`):**

  * `render.py` & `preprocess.py` — 300 DPI PDF rendering and HSV bilateral filtering

  * `walls.py`, `merge.py`, `wall_measure.py` — Colour-classified wall extraction and collinear fragment merging (**Task 1**)

  * `calibrate.py` & `grid_sums.py` — Grid peak detection and wall-to-grid length aggregation (**Task 2**)

  * `doors.py`, `windows.py`, `openings.py` — Wall-gap opening detection and wall-thickness association (**Tasks 3 & 4**)

* **Deliverables (`outputs/`):**

  * `FloorPlan{1,2}_walls.csv` — Wall IDs, orientations, lengths (`px` & `mm`), thickness classes

  * `FloorPlan{1,2}_grid_sums.csv` & `FloorPlan{1,2}_walls_to_grid.csv` — Grid-wise length totals (`A-J` / `1-N`)

  * `FloorPlan{1,2}_openings.csv` — Door/window widths and associated wall IDs

  * `FloorPlan{1,2}_walls_annotated.png` & `FloorPlan{1,2}_openings_annotated.png` — Visual overlays

### 2. Approach 2 — Hybrid VLM + Classical CV (`approach-2-hybrid`)

Switch to `approach-2-hybrid` (`git checkout approach-2-hybrid`) to inspect the door-focused hybrid workflow:

* **Standalone Pipeline & Config:** `hybrid_openings_pipeline.py`, `config.yaml`

* **Inputs:**

  * `input/doors_plan{1,2}.png` — VLM-annotated door marker overlays

  * `outputs/FloorPlan{1,2}.png` & `outputs/FloorPlan{1,2}_walls.csv` — Full-scale floor plans and wall geometry

* **Deliverables (`outputs_hybrid/`):**

  * `floor_plan_{1,2}_openings_report.csv` — Door IDs (`D1`, `D2`, ...), scaled centroids, nearest wall IDs, wall thickness (`mm`), distance to wall (`px`), measured opening width (`mm`), and audit source

  * `floor_plan_{1,2}_openings_report.json` — Structured JSON audit trail

  * `floor_plan_{1,2}_final_outcome.png` — Full-resolution floor plans annotated with high-contrast 2x-scaled `D#` badges

## Quick Navigation Commands

```
# View all branches
git branch -a

# Inspect the Hybrid VLM + OpenCV door pipeline
git checkout approach-2-hybrid

# Return to main overview branch
git checkout main

```

## Core Engineering Conventions

* **Units:** All physical lengths, wall thicknesses, and opening widths are reported in **millimetres (`mm`)**.

* **Wall Thickness Classes:** `230 mm` (thick structural walls), `150 mm` (standard class), and `125 mm` (thin partition walls).

* **Architectural Door Bounds:** Validated within `600 mm` to `3500 mm` (`1200 mm` single-leaf fallback).