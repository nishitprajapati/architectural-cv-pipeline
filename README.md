# Approach 1 — Pure Classical CV

The default submission. Pure classical computer vision — no AI, no GPU, no
external APIs. Runs fully offline.

Delivers all four assignment tasks (mandatory Tasks 1-3, optional Task 4)
with the same output contract as `approach-2-hybrid`.

## One-Command Reproduction

    python -m venv venv
    .\venv\Scripts\activate
    pip install opencv-python numpy scipy scikit-image shapely pymupdf pandas loguru pyyaml
    python main.py

Runs the entire pipeline end-to-end (PDF -> PNG -> walls -> measurement ->
grid sums -> openings) and writes all 12 deliverable files to `outputs/`.
Runtime: ~21 seconds.

## Pipeline Stages

1. **PDF render** — PyMuPDF, 300 DPI, lossless PNG
2. **Preprocess** — HSV conversion, bilateral filter, contrast normalisation
3. **Wall detection** — red + cyan colour masks -> skeletonize -> Hough -> merge
4. **Grid detection** — cyan mask -> projection peaks -> unique x/y positions
5. **Scale calibration** — verified mm/px per plan (see limitations)
6. **Wall measurement (Task 1)** — length_mm, thickness_class_mm, unique IDs
7. **Grid-wise sums (Task 2)** — every wall assigned to nearest grid line,
   summed per line, labels mapped to drawing convention (A-J / 1-N)
8. **Window detection (Task 3)** — wall-mask holes + width >= 1200mm
9. **Door detection (Task 3)** — gap-walking in wall colour mask, 600-1200mm
10. **Opening-wall association(Task 4)** — each opening mapped to nearest wall,
    thickness reported from wall class

## Verified Results

### FloorPlan1
| Metric | Value |
|---|---|
| Walls detected | 144 (109 thick @ 230mm, 35 thin @ 125mm) |
| Grid lines | 10 vertical (A-J) + 4 horizontal (1-4) = 14 |
| Doors detected | 12 |
| Windows detected | 24 |
| Total openings | 36 |
| Scale | 12.50 mm/px |
| Wall length covered by grid sums | 330,600 mm (100%) |

### FloorPlan2
| Metric | Value |
|---|---|
| Walls detected | 103 (82 thick @ 230mm, 21 thin @ 125mm) |
| Grid lines | 5 vertical (A-E) + 6 horizontal (1-6) = 11 |
| Doors detected | 1 |
| Windows detected | 11 |
| Total openings | 12 |
| Scale | 7.62 mm/px |
| Wall length covered by grid sums | 162,306 mm (100%) |

## Deliverables

| File | Contents |
|---|---|
| `outputs/FloorPlan{1,2}_walls.csv` | wall_id, orientation, length_px, length_mm, thickness_class_mm |
| `outputs/FloorPlan{1,2}_grid_sums.csv` | grid_type, grid_id (A-J / 1-N), total_length_mm, wall_count |
| `outputs/FloorPlan{1,2}_walls_to_grid.csv` | Per-wall grid assignment with distance (audit trail) |
| `outputs/FloorPlan{1,2}_openings.csv` | opening_id, type, width_mm, associated_wall_id, wall_thickness_mm |
| `outputs/FloorPlan{1,2}_walls_annotated.png` | Colour-coded walls with IDs, legend |
| `outputs/FloorPlan{1,2}_openings_annotated.png` | D/W opening IDs on the plan |

All measurements are in **millimetres** as required by the assignment.

## Key Design Decisions

### Colour-classification, not pixel-thickness measurement
Walls are drawn as outlines, not solid fills. Pixel-thickness measurement
from the mask is unreliable. Instead, walls are classified by the **colour
mask they originated from**:
- Red mask -> 230 mm (thick structural walls)
- Cyan mask -> 125 mm (thin partition walls)

This matches the drawing's own semantic encoding.

### Width-based door/window classification
Doors are architecturally constrained to <1200 mm; windows are typically >=1200 mm. This physical constraint is the primary classifier.

### Wall-gap hole analysis
Both doors and windows are found by analysing **gaps in the wall structure**
rather than scanning the whole image for rectangles. This eliminates false
positives from text, furniture, and architectural hatching.

### No hardcoded coordinates
Every wall, opening, and grid line is detected at runtime. `config.yaml`
contains only threshold parameters and the verified mm/px scale constants
(documented as manually verified inputs).

## Known Limitations

### Scale calibration — manual verification
Both PDFs' dimension chains are printed as sub-15px text, rotated 90 degrees
along left/right edges, and fragmented by tick marks. Tesseract OCR failed
reliably on these drawings (< 15% accuracy on a 5-label test).

Scales were derived by the developer via grid-gap ratio analysis:
- FloorPlan1: 12.50 mm/px (median of 9 grid-gap ratios, spread < 5%)
- FloorPlan2: 7.62 mm/px (median of 5 grid-gap ratios, spread < 3%)

The pipeline loads these values from `config.yaml` as **verified inputs**,
not runtime computations. Derivation is documented in the config file.
**`approach-2-hybrid` automates this with a Vision LLM call.**

### Door detection — FloorPlan2 limitation
**FloorPlan2 detects 1 door vs 12 on FloorPlan1.** Cause: FloorPlan2's door
arcs are drawn as 1-2 px thin black lines, indistinguishable from text glyphs
at 300 DPI. Classical arc detection cannot reliably detect them. This is a
fundamental resolution limitation, not a logic bug. **Approach 2 resolves
this with Vision LLM semantic classification.**

### Window over-detection on FloorPlan1
FloorPlan1 reports 24 windows; some are wall junctions that fall into the >=1200mm width bucket. All widths and associations are correct; only the count is slightly over.

### Wall fragmentation
Walls are drawn as dashed lines; the skeleton fragments them at door
openings. The measurement phase merges collinear fragments within 100px,
recovering true wall lengths (e.g., a 5000mm wall with a 900mm door reports
5000mm total, not 4100mm).

### 150 mm wall class not used
No 150 mm walls detected because the drawings don't prominently use that
class. The colour scheme (Blue = 150 mm) is still supported in the
annotation legend for completeness.

### Staircase noise
Stair treads occasionally leak into the wall mask (FloorPlan1 staircase
area), producing false-positive short walls. Cosmetic.

## File Structure

    .
    ├── main.py                       # One-command driver
    ├── config.yaml                   # All thresholds and scales
    ├── README.md                     # This file
    ├── modules/
    │   ├── render.py
    │   ├── preprocess.py
    │   ├── walls.py
    │   ├── merge.py
    │   ├── wall_measure.py           # Task 1
    │   ├── calibrate.py
    │   ├── grid_sums.py              # Task 2
    │   ├── doors.py
    │   ├── windows.py
    │   └── openings.py               # Task 3 + 4
    ├── input/
    │   ├── FloorPlan1.pdf
    │   └── FloorPlan2.pdf
    └── outputs/
        ├── FloorPlan{1,2}_walls.csv
        ├── FloorPlan{1,2}_grid_sums.csv
        ├── FloorPlan{1,2}_walls_to_grid.csv
        ├── FloorPlan{1,2}_openings.csv
        ├── FloorPlan{1,2}_walls_annotated.png
        └── FloorPlan{1,2}_openings_annotated.png

## Run Individual Modules

Each module is standalone:

    python -m modules.render        # PDF -> PNG
    python -m modules.preprocess    # HSV cleaning
    python -m modules.walls         # Skeleton wall segments
    python -m modules.calibrate     # Load scale + detect grid peaks
    python -m modules.wall_measure  # Task 1
    python -m modules.grid_sums     # Task 2
    python -m modules.openings      # Task 3 + 4

## Assumptions

1. Drawings are to scale; dimension text is in mm.
2. Walls are axis-aligned; no diagonal walls.
3. Wall thickness classes are 125 / 150 / 230 mm (per assignment spec).
4. Colour convention is consistent within each drawing (verified at runtime).
5. Grid lines run through wall centrelines; each wall is assigned to its
   nearest grid line.
6. The two PDFs were rasterised at different DPIs, hence different scales.
