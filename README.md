# Approach 2 — Hybrid VLM + Classical CV (`approach-2-hybrid`)

The hybrid submission combining Vision-Language Model (VLM) semantic detection with OpenCV geometric wall projection and measurement.

Focused specifically on **Task 3 (Door Detection) & Task 4 (Opening-Wall Association & Measurement)**, resolving the thin-arc resolution bottleneck encountered in pure classical CV on `FloorPlan2` while preserving deterministic, calibrated millimetre measurements.

## One-Command Reproduction

    python -m venv venv
    .\venv\Scripts\activate
    pip install opencv-python numpy pandas pyyaml
    python hybrid_openings_pipeline.py

Runs the hybrid door detection, wall association, width measurement, and 2x-scaled ID badge annotation pipeline for both plans and writes all deliverable reports and outcome images to `outputs_hybrid/`.

## Pipeline Stages

1. **Config & Scale Loading** — Loads verified `scales_mm_per_px` (`12.50` mm/px for `floor_plan_1`, `7.62` mm/px for `floor_plan_2`) and opening width bounds (`600`–`3500` mm, fallback `1200` mm) from `config.yaml`.
2. **VLM Marker Centroid Extraction** — Extracts HSV colour masks (`[140, 100, 100]` to `[170, 255, 255]`) from VLM-annotated door marker inputs (`input/doors_plan1.png`, `input/doors_plan2.png`), applies morphological open/close filtering, and computes contour centroids.
3. **Resolution-Aware Coordinate Scaling** — Maps raw marker centroids from the annotated VLM image resolution to the full-scale rendered floor plan dimensions (`outputs/FloorPlan1.png`, `outputs/FloorPlan2.png`).
4. **Geometric Wall Association (Task 4)** — Projects each door centroid onto the nearest wall segment from `outputs/FloorPlan{1,2}_walls.csv` using point-to-segment orthogonal distance, inheriting `Associated Wall ID` and `Wall Thickness (mm)`.
5. **OpenCV Axis-Span Width Measurement** — Walks outward along the associated wall's unit vector across a Canny edge map (`threshold1=50, threshold2=150`) to measure opening span in pixels, converts to millimetres via `mm_per_px`, and validates against configurable architectural bounds.
6. **Outcome Visualization & Reporting** — Exports structured CSV and JSON reports alongside full-resolution floor plans annotated with high-contrast 2x-scaled `D#` badges at each door centroid.

## Verified Configuration & Scales

### FloorPlan1 (`floor_plan_1`)
| Parameter | Value |
|---|---|
| Scale | `12.50 mm/px` |
| Door Marker Input | `input/doors_plan1.png` |
| Base Floor Plan | `outputs/FloorPlan1.png` |
| Wall Segments Input | `outputs/FloorPlan1_walls.csv` |
| Width Bounds | `600 mm` – `3500 mm` (fallback `1200 mm`) |

### FloorPlan2 (`floor_plan_2`)
| Parameter | Value |
|---|---|
| Scale | `7.62 mm/px` |
| Door Marker Input | `input/doors_plan2.png` |
| Base Floor Plan | `outputs/FloorPlan2.png` |
| Wall Segments Input | `outputs/FloorPlan2_walls.csv` |
| Width Bounds | `600 mm` – `3500 mm` (fallback `1200 mm`) |

## Deliverables

| File | Contents |
|---|---|
| `outputs_hybrid/floor_plan_1_openings_report.csv` | `Plan`, `Opening ID`, `Type`, `Centroid X/Y (px)`, `Raw X/Y (px)`, `Associated Wall ID`, `Wall Thickness (mm)`, `Distance to Wall (px)`, `Opening Width (mm)`, `mm_per_px`, `Width Source` |
| `outputs_hybrid/floor_plan_2_openings_report.csv` | Same schema as above for `floor_plan_2` |
| `outputs_hybrid/floor_plan_1_openings_report.json` | JSON audit trail of all detected doors and measurements for `floor_plan_1` |
| `outputs_hybrid/floor_plan_2_openings_report.json` | JSON audit trail of all detected doors and measurements for `floor_plan_2` |
| `outputs_hybrid/floor_plan_1_final_outcome.png` | Full-scale floor plan with high-contrast 2x `D#` badges at detected door centroids |
| `outputs_hybrid/floor_plan_2_final_outcome.png` | Full-scale floor plan with high-contrast 2x `D#` badges at detected door centroids |

All physical measurements are reported in **millimetres** as required by the assignment.

## Key Design Decisions

### Semantic VLM Localization + Deterministic Geometry
Pure classical CV struggles on `FloorPlan2` because door swing arcs are rendered as 1–2 px black lines indistinguishable from text glyphs. Offloading semantic recognition to VLM markers while keeping wall projection and width measurement strictly geometric combines high recall with exact, reproducible millimetre metrics.

### Resolution-Independent Coordinate Mapping
VLM-annotated images may differ in resolution from the full-scale 300 DPI floor plans. Centroids are normalized by `(clean_width / src_width, clean_height / src_height)` prior to wall projection so coordinates align accurately on any image dimension.

### Bounded OpenCV Edge-Span Measurement
Rather than trusting raw pixel gaps blindly, measured spans are validated against architectural door bounds (`600 mm` to `3500 mm`) and tagged with a `Width Source` audit flag (`opencv_axis_span`, `clamped_within_bounds`, `manual_override_mm`, or `fallback_width_mm`).

### Clean ID-Only Visualization (`D#`)
Final outcome images render crisp, 2x-scaled magenta badges (`font_scale = 0.9`, white border and text) labeled `D1`, `D2`, etc., directly at each door centroid without cluttering surrounding wall geometry.

## Known Limitations & Scope

- **Door-Specific Showcase:** This branch isolates the hybrid door detection and wall-association workflow (`Task 3` & `Task 4`). Upstream wall extraction (`outputs/FloorPlan{1,2}_walls.csv`) and scale calibration (`config.yaml`) are consumed as pre-verified inputs.
- **Marker Dependency:** Requires VLM-annotated door marker images (`input/doors_plan{1,2}.png`) with magenta highlights in the `[140, 100, 100]`–`[170, 255, 255]` HSV range.
- **Axis-Aligned Wall Assumption:** Orthogonal wall projection and Canny edge-walking assume straight wall segments defined by `(x1, y1)` and `(x2, y2)` endpoints.

## File Structure

    .
    ├── hybrid_openings_pipeline.py                  # Standalone hybrid door pipeline
    ├── config.yaml                                  # Calibrated mm/px scales & width bounds
    ├── README.md                                    # This file
    ├── input/
    │   ├── doors_plan1.png                          # VLM door markers for FloorPlan1
    │   └── doors_plan2.png                          # VLM door markers for FloorPlan2
    ├── outputs/
    │   ├── FloorPlan1.png                           # Full-scale clean FloorPlan1
    │   ├── FloorPlan2.png                           # Full-scale clean FloorPlan2
    │   ├── FloorPlan1_walls.csv                     # Wall segments & thickness classes
    │   └── FloorPlan2_walls.csv                     # Wall segments & thickness classes
    └── outputs_hybrid/
        ├── floor_plan_1_openings_report.csv
        ├── floor_plan_2_openings_report.csv
        ├── floor_plan_1_openings_report.json
        ├── floor_plan_2_openings_report.json
        ├── floor_plan_1_final_outcome.png
        └── floor_plan_2_final_outcome.png

## Assumptions

1. Drawings are to scale; all output dimensions are in millimetres (`mm`).
2. VLM door markers accurately highlight true door locations in magenta HSV space.
3. Wall thickness classes (`125` / `150` / `230` mm) are inherited from the nearest matched wall segment in `FloorPlan{1,2}_walls.csv`.
4. Single-leaf and double-leaf door openings fall within `600 mm` to `3500 mm`.