import glob
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:
    yaml = None


def resolve_file_path(file_path: str, search_roots: Optional[List[str]] = None) -> str:
    if os.path.isfile(file_path):
        return file_path

    base_name = os.path.basename(file_path)
    stem, ext = os.path.splitext(base_name)
    candidate_exts = [ext] if ext else [".png", ".jpg", ".jpeg", ".webp", ".yaml", ".yml", ".csv"]
    roots = search_roots or ["input", "inputs", "outputs", "."]

    for root in roots:
        if not os.path.isdir(root):
            continue
        for current_root, _, files in os.walk(root):
            if base_name in files:
                return os.path.join(current_root, base_name)
            for c_ext in candidate_exts:
                candidate = f"{stem}{c_ext}"
                if candidate in files:
                    return os.path.join(current_root, candidate)
            matched = glob.glob(os.path.join(current_root, f"{stem}.*"))
            if matched:
                return matched[0]

    return file_path


def load_yaml_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    resolved = resolve_file_path(config_path)
    if not os.path.isfile(resolved):
        return {}
    if yaml is None:
        raise ImportError("PyYAML is required to read config.yaml. Install with: pip install pyyaml")
    with open(resolved, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}


def get_mm_per_px_for_plan(
    config_data: Dict[str, Any],
    plan_key: str,
    default_mm_per_px: float = 12.5,
) -> float:
    calibration = config_data.get("calibration")
    if isinstance(calibration, dict):
        scales = calibration.get("scales_mm_per_px")
        if isinstance(scales, dict):
            candidates = [
                plan_key,
                plan_key.replace("floor_plan_", "FloorPlan"),
                plan_key.replace("floor_plan_", "floorplan"),
                plan_key.replace("_", ""),
            ]
            lower_map = {str(k).lower(): v for k, v in scales.items()}
            for cand in candidates:
                if cand in scales and scales[cand] is not None:
                    return float(scales[cand])
                if cand.lower() in lower_map and lower_map[cand.lower()] is not None:
                    return float(lower_map[cand.lower()])

    return default_mm_per_px


def load_wall_segments_from_csv(
    csv_path: str,
    fallback_segments: List[Dict],
) -> List[Dict]:
    resolved_csv = resolve_file_path(csv_path)
    if not os.path.isfile(resolved_csv):
        return fallback_segments

    walls_df = pd.read_csv(resolved_csv)
    if walls_df.empty:
        return fallback_segments

    columns_lower = {col.lower().strip(): col for col in walls_df.columns}
    has_endpoints = all(
        key in columns_lower for key in ("x1", "y1", "x2", "y2")
    )
    if not has_endpoints:
        return fallback_segments

    id_col = next(
        (columns_lower[k] for k in ("wall_id", "id", "segment_id") if k in columns_lower),
        None,
    )
    thick_col = next(
        (
            columns_lower[k]
            for k in ("thickness_mm", "thickness", "wall_thickness_mm", "wall_thickness")
            if k in columns_lower
        ),
        None,
    )

    loaded_segments: List[Dict] = []
    for index, row in walls_df.iterrows():
        wall_id = str(row[id_col]) if id_col else f"WALL_{index + 1}"
        thickness_val = float(row[thick_col]) if thick_col and pd.notna(row[thick_col]) else 150.0
        loaded_segments.append(
            {
                "wall_id": wall_id,
                "thickness_mm": thickness_val,
                "start": (float(row[columns_lower["x1"]]), float(row[columns_lower["y1"]])),
                "end": (float(row[columns_lower["x2"]]), float(row[columns_lower["y2"]])),
            }
        )

    return loaded_segments if loaded_segments else fallback_segments


def extract_color_centroids(
    annotated_image_path: str,
    lower_hsv: np.ndarray,
    upper_hsv: np.ndarray,
    minimum_area: float = 8.0,
) -> Tuple[List[Tuple[int, int]], Tuple[int, int]]:
    resolved_path = resolve_file_path(annotated_image_path)
    annotated_image = cv2.imread(resolved_path)
    if annotated_image is None:
        raise FileNotFoundError(f"Could not load annotated image: {resolved_path}")

    annotated_height, annotated_width = annotated_image.shape[:2]
    hsv_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2HSV)
    color_mask = cv2.inRange(hsv_image, lower_hsv, upper_hsv)

    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, morph_kernel)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, morph_kernel)

    contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centroids: List[Tuple[int, int]] = []

    for contour in contours:
        contour_area = cv2.contourArea(contour)
        if contour_area < minimum_area:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] != 0:
            center_x = int(round(moments["m10"] / moments["m00"]))
            center_y = int(round(moments["m01"] / moments["m00"]))
            centroids.append((center_x, center_y))

    return centroids, (annotated_width, annotated_height)


def point_to_segment_distance_and_projection(
    point_x: float,
    point_y: float,
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
) -> Tuple[float, Tuple[float, float]]:
    delta_x = end_x - start_x
    delta_y = end_y - start_y
    segment_length_sq = delta_x * delta_x + delta_y * delta_y

    if segment_length_sq == 0:
        distance = math.hypot(point_x - start_x, point_y - start_y)
        return distance, (start_x, start_y)

    projection_ratio = (
        (point_x - start_x) * delta_x + (point_y - start_y) * delta_y
    ) / segment_length_sq
    clamped_ratio = max(0.0, min(1.0, projection_ratio))

    projected_x = start_x + clamped_ratio * delta_x
    projected_y = start_y + clamped_ratio * delta_y
    distance = math.hypot(point_x - projected_x, point_y - projected_y)

    return distance, (projected_x, projected_y)


def find_nearest_wall(
    marker_point: Tuple[int, int],
    wall_segments: List[Dict],
) -> Tuple[Optional[Dict], float, Tuple[float, float]]:
    marker_x, marker_y = marker_point
    nearest_wall: Optional[Dict] = None
    minimum_distance = float("inf")
    best_projection: Tuple[float, float] = (float(marker_x), float(marker_y))

    for wall in wall_segments:
        start_x, start_y = wall["start"]
        end_x, end_y = wall["end"]
        distance, projected_point = point_to_segment_distance_and_projection(
            marker_x, marker_y, start_x, start_y, end_x, end_y
        )
        if distance < minimum_distance:
            minimum_distance = distance
            nearest_wall = wall
            best_projection = projected_point

    return nearest_wall, minimum_distance, best_projection


def measure_opening_width_mm(
    clean_floor_plan: np.ndarray,
    anchor_point: Tuple[float, float],
    wall_segment: Dict,
    millimeters_per_pixel: float,
    min_width_mm: float = 600.0,
    max_width_mm: float = 3500.0,
    fallback_door_max_width_mm: float = 1200.0,
    max_search_pixels: int = 120,
) -> Tuple[float, str]:
    start_x, start_y = wall_segment["start"]
    end_x, end_y = wall_segment["end"]
    axis_dx = end_x - start_x
    axis_dy = end_y - start_y
    axis_length = math.hypot(axis_dx, axis_dy)

    if axis_length == 0:
        return round(fallback_door_max_width_mm, 1), "fallback_width_mm"

    unit_x = axis_dx / axis_length
    unit_y = axis_dy / axis_length

    gray_image = cv2.cvtColor(clean_floor_plan, cv2.COLOR_BGR2GRAY)
    edge_map = cv2.Canny(gray_image, threshold1=50, threshold2=150)

    height, width = edge_map.shape
    anchor_x, anchor_y = anchor_point

    positive_span_px = 0
    for step in range(1, max_search_pixels + 1):
        sample_x = int(round(anchor_x + unit_x * step))
        sample_y = int(round(anchor_y + unit_y * step))
        if not (0 <= sample_x < width and 0 <= sample_y < height):
            break
        perp_x, perp_y = -unit_y, unit_x
        hit_edge = False
        for offset in (-1, 0, 1):
            nx = int(round(sample_x + perp_x * offset))
            ny = int(round(sample_y + perp_y * offset))
            if 0 <= nx < width and 0 <= ny < height and edge_map[ny, nx] > 0:
                hit_edge = True
                break
        positive_span_px = step
        if hit_edge and step > 8:
            break

    negative_span_px = 0
    for step in range(1, max_search_pixels + 1):
        sample_x = int(round(anchor_x - unit_x * step))
        sample_y = int(round(anchor_y - unit_y * step))
        if not (0 <= sample_x < width and 0 <= sample_y < height):
            break
        perp_x, perp_y = -unit_y, unit_x
        hit_edge = False
        for offset in (-1, 0, 1):
            nx = int(round(sample_x + perp_x * offset))
            ny = int(round(sample_y + perp_y * offset))
            if 0 <= nx < width and 0 <= ny < height and edge_map[ny, nx] > 0:
                hit_edge = True
                break
        negative_span_px = step
        if hit_edge and step > 8:
            break

    total_width_px = positive_span_px + negative_span_px
    raw_width_mm = total_width_px * millimeters_per_pixel

    if min_width_mm <= raw_width_mm <= max_width_mm:
        return round(raw_width_mm, 1), "opencv_axis_span"

    clamped_width_mm = max(min_width_mm, min(fallback_door_max_width_mm, raw_width_mm))
    return round(clamped_width_mm, 1), "clamped_within_bounds"


def draw_outcomes_from_csv(
    clean_image: np.ndarray,
    csv_path: str,
    wall_segments: List[Dict],
    millimeters_per_pixel: float,
    output_image_path: str,
) -> np.ndarray:
    """Read opening rows from CSV and draw 2x-sized D1/D2/W1 tags at each opening location."""
    outcome_image = clean_image.copy()
    if not os.path.isfile(csv_path):
        cv2.imwrite(output_image_path, outcome_image)
        return outcome_image

    df = pd.read_csv(csv_path)
    img_h, img_w = outcome_image.shape[:2]

    for _, row in df.iterrows():
        opening_id = str(row.get("Opening ID", "")).strip()
        opening_type = str(row.get("Type", "Door")).strip()
        cx = int(row["Centroid X (px)"])
        cy = int(row["Centroid Y (px)"])

        badge_bg = (180, 0, 180) if opening_type == "Door" else (210, 110, 0)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.9
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(opening_id, font, font_scale, thickness)

        pad_x = 8
        pad_y = 4
        box_w = tw + pad_x * 2
        box_h = th + baseline + pad_y * 2

        x1 = max(2, min(img_w - box_w - 2, cx - box_w // 2))
        y1 = max(2, min(img_h - box_h - 2, cy - box_h // 2))
        x2 = x1 + box_w
        y2 = y1 + box_h

        cv2.rectangle(outcome_image, (x1, y1), (x2, y2), badge_bg, -1)
        cv2.rectangle(outcome_image, (x1, y1), (x2, y2), (255, 255, 255), 2)
        cv2.putText(
            outcome_image,
            opening_id,
            (x1 + pad_x, y2 - pad_y - baseline // 2),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    cv2.imwrite(output_image_path, outcome_image)
    return outcome_image


def run_hybrid_openings_pipeline(
    plan_name: str,
    clean_image_path: str,
    door_annotated_image_path: str,
    wall_segments: List[Dict],
    millimeters_per_pixel: float,
    output_dir: str = "outputs_hybrid",
    window_annotated_image_path: Optional[str] = None,
    manual_width_overrides_mm: Optional[Dict[str, float]] = None,
    min_width_mm: float = 600.0,
    max_width_mm: float = 3500.0,
    fallback_door_max_width_mm: float = 1200.0,
) -> Tuple[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    resolved_clean_path = resolve_file_path(clean_image_path)
    clean_image = cv2.imread(resolved_clean_path)
    if clean_image is None:
        raise FileNotFoundError(f"Could not load clean floor plan: {resolved_clean_path}")

    clean_height, clean_width = clean_image.shape[:2]
    overrides = manual_width_overrides_mm or {}

    lower_magenta = np.array([140, 100, 100])
    upper_magenta = np.array([170, 255, 255])

    raw_door_centroids, (door_src_w, door_src_h) = extract_color_centroids(
        door_annotated_image_path, lower_magenta, upper_magenta
    )
    door_scale_x = clean_width / max(1, door_src_w)
    door_scale_y = clean_height / max(1, door_src_h)

    scaled_door_centroids = [
        (
            int(round(raw_x * door_scale_x)),
            int(round(raw_y * door_scale_y)),
            raw_x,
            raw_y,
        )
        for (raw_x, raw_y) in raw_door_centroids
    ]

    scaled_window_centroids: List[Tuple[int, int, int, int]] = []
    if window_annotated_image_path:
        lower_cyan = np.array([85, 100, 100])
        upper_cyan = np.array([105, 255, 255])
        raw_win_centroids, (win_src_w, win_src_h) = extract_color_centroids(
            window_annotated_image_path, lower_cyan, upper_cyan
        )
        win_scale_x = clean_width / max(1, win_src_w)
        win_scale_y = clean_height / max(1, win_src_h)
        scaled_window_centroids = [
            (
                int(round(raw_x * win_scale_x)),
                int(round(raw_y * win_scale_y)),
                raw_x,
                raw_y,
            )
            for (raw_x, raw_y) in raw_win_centroids
        ]

    openings_to_process: List[Tuple[str, int, int, int, int]] = []
    for index, (sx, sy, rx, ry) in enumerate(scaled_door_centroids, start=1):
        openings_to_process.append((f"D{index}", sx, sy, rx, ry))
    for index, (sx, sy, rx, ry) in enumerate(scaled_window_centroids, start=1):
        openings_to_process.append((f"W{index}", sx, sy, rx, ry))

    records: List[Dict] = []

    for opening_id, cx, cy, raw_x, raw_y in openings_to_process:
        opening_type = "Door" if opening_id.startswith("D") else "Window"
        nearest_wall, distance_px, projected_point = find_nearest_wall((cx, cy), wall_segments)

        if opening_id in overrides:
            opening_width_mm = float(overrides[opening_id])
            width_source = "manual_override_mm"
        elif nearest_wall is not None:
            opening_width_mm, width_source = measure_opening_width_mm(
                clean_floor_plan=clean_image,
                anchor_point=projected_point,
                wall_segment=nearest_wall,
                millimeters_per_pixel=millimeters_per_pixel,
                min_width_mm=min_width_mm,
                max_width_mm=max_width_mm,
                fallback_door_max_width_mm=fallback_door_max_width_mm,
            )
        else:
            opening_width_mm = float(fallback_door_max_width_mm)
            width_source = "fallback_width_mm"

        associated_wall_id = nearest_wall["wall_id"] if nearest_wall else "UNMATCHED"
        wall_thickness_mm = nearest_wall["thickness_mm"] if nearest_wall else None

        records.append(
            {
                "Plan": plan_name,
                "Opening ID": opening_id,
                "Type": opening_type,
                "Centroid X (px)": cx,
                "Centroid Y (px)": cy,
                "Raw X (px)": raw_x,
                "Raw Y (px)": raw_y,
                "Associated Wall ID": associated_wall_id,
                "Wall Thickness (mm)": wall_thickness_mm,
                "Distance to Wall (px)": round(distance_px, 2),
                "Opening Width (mm)": opening_width_mm,
                "mm_per_px": millimeters_per_pixel,
                "Width Source": width_source,
            }
        )

    csv_path = os.path.join(output_dir, f"{plan_name}_openings_report.csv")
    json_path = os.path.join(output_dir, f"{plan_name}_openings_report.json")
    final_img_path = os.path.join(output_dir, f"{plan_name}_final_outcome.png")

    results_df = pd.DataFrame(records)
    results_df.to_csv(csv_path, index=False)

    with open(json_path, "w", encoding="utf-8") as json_file:
        json.dump(records, json_file, indent=2)

    draw_outcomes_from_csv(
        clean_image=clean_image,
        csv_path=csv_path,
        wall_segments=wall_segments,
        millimeters_per_pixel=millimeters_per_pixel,
        output_image_path=final_img_path,
    )

    return csv_path, final_img_path


if __name__ == "__main__":
    config_data = load_yaml_config("config.yaml")
    openings_cfg = config_data.get("openings", {}) if isinstance(config_data.get("openings"), dict) else {}

    min_w_mm = float(openings_cfg.get("min_width_mm", 600.0))
    max_w_mm = float(openings_cfg.get("max_width_mm", 3500.0))
    fallback_w_mm = float(openings_cfg.get("fallback_door_max_width_mm", 1200.0))

    example_wall_segments = [
        {"wall_id": "W_SEG_1", "thickness_mm": 230.0, "start": (100, 150), "end": (900, 150)},
        {"wall_id": "W_SEG_2", "thickness_mm": 125.0, "start": (400, 150), "end": (400, 650)},
    ]

    plans_config = [
        {
            "plan_name": "floor_plan_1",
            "clean_image": "outputs/FloorPlan1.png",
            "door_annotated": "input/doors_plan1",
            "walls_csv": "outputs/FloorPlan1_walls.csv",
        },
        {
            "plan_name": "floor_plan_2",
            "clean_image": "outputs/FloorPlan2.png",
            "door_annotated": "input/doors_plan2",
            "walls_csv": "outputs/FloorPlan2_walls.csv",
        },
    ]

    for plan in plans_config:
        plan_mm_per_px = get_mm_per_px_for_plan(config_data, plan["plan_name"], default_mm_per_px=12.5)
        wall_segs = load_wall_segments_from_csv(plan["walls_csv"], example_wall_segments)
        saved_csv, saved_img = run_hybrid_openings_pipeline(
            plan_name=plan["plan_name"],
            clean_image_path=plan["clean_image"],
            door_annotated_image_path=plan["door_annotated"],
            wall_segments=wall_segs,
            millimeters_per_pixel=plan_mm_per_px,
            min_width_mm=min_w_mm,
            max_width_mm=max_w_mm,
            fallback_door_max_width_mm=fallback_w_mm,
        )
        print(f"[{plan['plan_name']}] mm_per_px={plan_mm_per_px} | CSV: {saved_csv} | Final Image: {saved_img}")
