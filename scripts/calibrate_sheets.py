#!/usr/bin/env python3
"""
Neatline-aware affine calibration, uniform grid propagation, and pin verification for kzt-finder.

Conventions:
  - Input coordinates: WGS84 (EPSG:4326) -> jurisdiction projected CRS (e.g., EPSG:26904)
  - Normalized PDF coordinates: u in [0, 1] left->right, v in [0, 1] top->bottom
  - Affine transform: u = a*E + b*N + tx, v = c*E + d*N + ty
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = REPO_ROOT / "data" / "index.json"


def fit_affine_utm_to_norm(
    projected_points: Sequence[Tuple[float, float]],
    norm_points: Sequence[Tuple[float, float]],
) -> Tuple[Dict[str, float], float, List[float]]:
    """
    Fit least-squares 6-parameter 2D affine transform from projected (E, N) -> normalized (u, v).

    Returns:
        (affine_dict, rms_error_m, per_point_errors_m)
    """
    if len(projected_points) < 3 or len(projected_points) != len(norm_points):
        raise ValueError("Need at least 3 matched (E, N) <-> (u, v) ground control points.")

    en = np.asarray(projected_points, dtype=float)
    uv = np.asarray(norm_points, dtype=float)

    design = np.column_stack([en[:, 0], en[:, 1], np.ones(len(en))])
    u_params, _, _, _ = np.linalg.lstsq(design, uv[:, 0], rcond=None)
    v_params, _, _, _ = np.linalg.lstsq(design, uv[:, 1], rcond=None)

    affine = {
        "a": float(u_params[0]),
        "b": float(u_params[1]),
        "tx": float(u_params[2]),
        "c": float(v_params[0]),
        "d": float(v_params[1]),
        "ty": float(v_params[2]),
    }

    # Measure residuals in projected map units (meters for UTM) by inverting predicted (u, v) back to (E, N)
    errors_m: List[float] = []
    for (e_true, n_true), (u_obs, v_obs) in zip(projected_points, norm_points):
        e_est, n_est = invert_affine(affine, u_obs, v_obs)
        err = math.hypot(e_est - e_true, n_est - n_true)
        errors_m.append(err)

    rms_m = math.sqrt(sum(e * e for e in errors_m) / len(errors_m))
    return affine, rms_m, errors_m


def apply_affine(affine: Dict[str, float], easting: float, northing: float) -> Tuple[float, float]:
    """Map projected (E, N) -> normalized page coordinates (u, v)."""
    u = affine["a"] * easting + affine["b"] * northing + affine["tx"]
    v = affine["c"] * easting + affine["d"] * northing + affine["ty"]
    return (u, v)


def invert_affine(affine: Dict[str, float], u: float, v: float) -> Tuple[float, float]:
    """Map normalized page coordinates (u, v) -> projected (E, N)."""
    mat = np.array([[affine["a"], affine["b"]], [affine["c"], affine["d"]]], dtype=float)
    det = float(np.linalg.det(mat))
    if abs(det) < 1e-18:
        raise ValueError("Affine matrix is singular and cannot be inverted.")
    rhs = np.array([u - affine["tx"], v - affine["ty"]], dtype=float)
    easting, northing = np.linalg.solve(mat, rhs)
    return (float(easting), float(northing))


def compute_neatline_bounds_wgs84(
    affine: Dict[str, float],
    neatline: Dict[str, float],
    crs_code: str,
) -> List[List[float]]:
    """
    Compute closed WGS84 polygon [lon, lat] corresponding strictly to the 4 map neatline corners
    (excluding legend and title-block margins).
    """
    from pyproj import Transformer

    to_wgs84 = Transformer.from_crs(crs_code, "EPSG:4326", always_xy=True)
    corners_uv = [
        (neatline["u_min"], neatline["v_max"]),  # SW
        (neatline["u_max"], neatline["v_max"]),  # SE
        (neatline["u_max"], neatline["v_min"]),  # NE
        (neatline["u_min"], neatline["v_min"]),  # NW
    ]
    ring: List[List[float]] = []
    for u, v in corners_uv:
        e, n = invert_affine(affine, u, v)
        lon, lat = to_wgs84.transform(e, n)
        ring.append([round(float(lon), 6), round(float(lat), 6)])
    ring.append(list(ring[0]))
    return ring


def point_in_polygon(lon: float, lat: float, ring: Sequence[Sequence[float]]) -> bool:
    """Ray-casting point-in-polygon check for closed [lon, lat] ring."""
    inside = False
    n = len(ring)
    for i in range(n - 1):
        x1, y1 = ring[i]
        x2, y2 = ring[i + 1]
        if (y1 > lat) != (y2 > lat):
            x_intersect = (x2 - x1) * (lat - y1) / (y2 - y1) + x1
            if lon < x_intersect:
                inside = not inside
    return inside


def parse_grid_sheet_id(sheet_id: str) -> Optional[Tuple[int, int]]:
    """Parse ArcGIS letter-row / digit-col grid IDs such as 'A2', 'E4' -> (row_idx, col_idx)."""
    match = re.fullmatch(r"([A-Z])(\d+)", sheet_id.strip().upper())
    if not match:
        return None
    row_idx = ord(match.group(1)) - ord("A")
    col_idx = int(match.group(2))
    return (row_idx, col_idx)


def propagate_uniform_grid(sheets_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Propagate affine calibration across all sheets on a uniform ArcGIS letter-row/digit-col grid
    (e.g., A2..E5) using at least 2 calibrated anchor sheets spanning different rows and columns.
    """
    crs_code = sheets_data["crs"]
    anchors: List[Tuple[int, int, Dict[str, Any]]] = []
    for sheet in sheets_data["sheets"]:
        if sheet.get("calibrated"):
            rc = parse_grid_sheet_id(sheet["sheet_id"])
            if rc is not None:
                anchors.append((rc[0], rc[1], sheet))

    if len(anchors) < 2:
        raise ValueError("Need at least 2 calibrated anchor sheets to propagate a uniform grid.")

    rows = {r for r, _, _ in anchors}
    cols = {c for _, c, _ in anchors}
    if len(rows) < 2 or len(cols) < 2:
        raise ValueError(
            "Anchor sheets must span at least 2 distinct rows AND 2 distinct columns (e.g., B2 and E4)."
        )

    # Average linear scale/rotation (a, b, c, d) across calibrated anchors
    a_avg = sum(s["utm_to_norm_affine"]["a"] for _, _, s in anchors) / len(anchors)
    b_avg = sum(s["utm_to_norm_affine"]["b"] for _, _, s in anchors) / len(anchors)
    c_avg = sum(s["utm_to_norm_affine"]["c"] for _, _, s in anchors) / len(anchors)
    d_avg = sum(s["utm_to_norm_affine"]["d"] for _, _, s in anchors) / len(anchors)

    # Fit tile-center projected coordinates (E_center, N_center) as a function of (row, col).
    # With 2 anchors (north-up grid), decouple E(col) and N(row) so 2 equations uniquely solve 2 unknowns.
    # With 3+ non-collinear anchors, fit the full 2D plane [r, c, 1] to also capture any grid rotation.
    rows_arr = []
    cols_arr = []
    centers_e = []
    centers_n = []
    for r, c, sheet in anchors:
        nl = sheet["neatline_norm"]
        u_mid = 0.5 * (nl["u_min"] + nl["u_max"])
        v_mid = 0.5 * (nl["v_min"] + nl["v_max"])
        e_mid, n_mid = invert_affine(sheet["utm_to_norm_affine"], u_mid, v_mid)
        rows_arr.append(r)
        cols_arr.append(c)
        centers_e.append(e_mid)
        centers_n.append(n_mid)

    mat_rc = np.column_stack([rows_arr, cols_arr, np.ones(len(anchors))])
    use_full_plane = len(anchors) >= 3 and int(np.linalg.matrix_rank(mat_rc)) >= 3
    if use_full_plane:
        e_coeffs, _, _, _ = np.linalg.lstsq(mat_rc, np.asarray(centers_e, dtype=float), rcond=None)
        n_coeffs, _, _, _ = np.linalg.lstsq(mat_rc, np.asarray(centers_n, dtype=float), rcond=None)
    else:
        col_mat = np.column_stack([cols_arr, np.ones(len(anchors))])
        row_mat = np.column_stack([rows_arr, np.ones(len(anchors))])
        e_c, e_0 = np.linalg.lstsq(col_mat, np.asarray(centers_e, dtype=float), rcond=None)[0]
        n_r, n_0 = np.linalg.lstsq(row_mat, np.asarray(centers_n, dtype=float), rcond=None)[0]
        e_coeffs = np.array([0.0, float(e_c), float(e_0)])
        n_coeffs = np.array([float(n_r), 0.0, float(n_0)])

    updated_count = 0
    for sheet in sheets_data["sheets"]:
        if sheet.get("calibrated"):
            continue
        rc = parse_grid_sheet_id(sheet["sheet_id"])
        if rc is None:
            continue
        r, c = rc
        e_mid = float(e_coeffs[0] * r + e_coeffs[1] * c + e_coeffs[2])
        n_mid = float(n_coeffs[0] * r + n_coeffs[1] * c + n_coeffs[2])
        nl = sheet["neatline_norm"]
        u_mid = 0.5 * (nl["u_min"] + nl["u_max"])
        v_mid = 0.5 * (nl["v_min"] + nl["v_max"])

        tx = u_mid - (a_avg * e_mid + b_avg * n_mid)
        ty = v_mid - (c_avg * e_mid + d_avg * n_mid)
        affine = {"a": a_avg, "b": b_avg, "c": c_avg, "d": d_avg, "tx": tx, "ty": ty}

        sheet["utm_to_norm_affine"] = affine
        sheet["bounds_wgs84"] = compute_neatline_bounds_wgs84(affine, nl, crs_code)
        sheet["calibrated"] = True
        sheet["calibration_method"] = "grid_propagated"
        updated_count += 1

    return {"anchors": len(anchors), "propagated": updated_count}


def refresh_index_bbox(jurisdiction_id: str, sheets_data: Dict[str, Any]) -> None:
    if not INDEX_PATH.exists():
        return
    lons: List[float] = []
    lats: List[float] = []
    for sheet in sheets_data.get("sheets", []):
        ring = sheet.get("bounds_wgs84")
        if ring:
            for lon, lat in ring:
                lons.append(lon)
                lats.append(lat)
    if not lons:
        return

    index_data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    for entry in index_data.get("jurisdictions", []):
        if entry.get("id") == jurisdiction_id:
            entry["bbox_wgs84"] = [
                round(min(lons), 5),
                round(min(lats), 5),
                round(max(lons), 5),
                round(max(lats), 5),
            ]
            break
    INDEX_PATH.write_text(json.dumps(index_data, indent=2) + "\n", encoding="utf-8")


def _load_sheets(jurisdiction_id: str) -> Tuple[Path, Dict[str, Any]]:
    norm_id = jurisdiction_id.strip("/")
    sheets_path = REPO_ROOT / "data" / norm_id / "sheets.json"
    if not sheets_path.exists():
        raise FileNotFoundError(f"sheets.json not found at {sheets_path}. Run split_tiles.py first.")
    return sheets_path, json.loads(sheets_path.read_text(encoding="utf-8"))


def _interactive_pick_gcps(tile_pdf: Path, neatline: Dict[str, float], pick_neatline: bool) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    import fitz
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    doc = fitz.open(tile_pdf)
    page = doc[0]
    pix = page.get_pixmap(dpi=150)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    doc.close()

    h, w = img.shape[0], img.shape[1]
    updated_neatline = dict(neatline)

    if pick_neatline:
        fig, ax = plt.subplots(figsize=(12, 9))
        ax.imshow(img)
        ax.set_title("Click TOP-LEFT then BOTTOM-RIGHT corners of the map neatline frame")
        pts = plt.ginput(2, timeout=0)
        plt.close(fig)
        if len(pts) == 2:
            x0, y0 = pts[0]
            x1, y1 = pts[1]
            updated_neatline = {
                "u_min": round(min(x0, x1) / w, 5),
                "u_max": round(max(x0, x1) / w, 5),
                "v_min": round(min(y0, y1) / h, 5),
                "v_max": round(max(y0, y1) / h, 5),
            }

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(img)
    rect = Rectangle(
        (updated_neatline["u_min"] * w, updated_neatline["v_min"] * h),
        (updated_neatline["u_max"] - updated_neatline["u_min"]) * w,
        (updated_neatline["v_max"] - updated_neatline["v_min"]) * h,
        linewidth=1.5,
        edgecolor="#16A34A",
        facecolor="none",
        linestyle="--",
    )
    ax.add_patch(rect)
    ax.set_title("Click 4+ landmarks/intersections (press Enter when done)")
    clicked = plt.ginput(n=-1, timeout=0)
    plt.close(fig)

    if len(clicked) < 3:
        raise ValueError("At least 3 ground control points are required (4+ recommended).")

    gcps: List[Dict[str, float]] = []
    for idx, (px, py) in enumerate(clicked, start=1):
        u = float(px) / w
        v = float(py) / h
        raw = input(f"  GCP #{idx} at (u={u:.4f}, v={v:.4f}) — enter 'lat, lon': ").strip()
        lat_s, lon_s = raw.split(",")
        gcps.append({"u": u, "v": v, "lat": float(lat_s.strip()), "lon": float(lon_s.strip())})

    return updated_neatline, gcps


def cmd_calibrate(args: argparse.Namespace) -> None:
    from pyproj import Transformer

    sheets_path, sheets_data = _load_sheets(args.jurisdiction)
    sheet = next((s for s in sheets_data["sheets"] if s["sheet_id"] == args.sheet), None)
    if sheet is None:
        raise ValueError(f"Sheet '{args.sheet}' not found in {sheets_path}.")

    tile_pdf = sheets_path.parent / "tiles" / sheet["tile_file"]
    neatline = sheet["neatline_norm"]

    if args.gcps_file:
        gcps = json.loads(Path(args.gcps_file).read_text(encoding="utf-8"))
    else:
        neatline, gcps = _interactive_pick_gcps(tile_pdf, neatline, pick_neatline=args.pick_neatline)

    crs_code = sheets_data["crs"]
    to_proj = Transformer.from_crs("EPSG:4326", crs_code, always_xy=True)

    proj_pts: List[Tuple[float, float]] = []
    norm_pts: List[Tuple[float, float]] = []
    for gcp in gcps:
        e, n = to_proj.transform(float(gcp["lon"]), float(gcp["lat"]))
        proj_pts.append((float(e), float(n)))
        norm_pts.append((float(gcp["u"]), float(gcp["v"])))

    affine, rms_m, per_pt = fit_affine_utm_to_norm(proj_pts, norm_pts)
    bounds_wgs84 = compute_neatline_bounds_wgs84(affine, neatline, crs_code)

    sheet["neatline_norm"] = neatline
    sheet["utm_to_norm_affine"] = affine
    sheet["bounds_wgs84"] = bounds_wgs84
    sheet["rms_error_m"] = round(rms_m, 2)
    sheet["calibrated"] = True
    sheet["calibration_method"] = "gcp_least_squares"

    sheets_path.write_text(json.dumps(sheets_data, indent=2) + "\n", encoding="utf-8")
    refresh_index_bbox(args.jurisdiction.strip("/"), sheets_data)

    print(f"\nCalibrated {args.jurisdiction} sheet {args.sheet}:")
    for idx, err in enumerate(per_pt, start=1):
        print(f"  GCP #{idx} residual: {err:.2f} m")
    print(f"  RMS residual error: {rms_m:.2f} m")
    if rms_m > 25.0:
        print("  WARNING: RMS error exceeds 25 m — double-check clicked landmarks and lat/lon coordinates.")


def cmd_propagate_grid(args: argparse.Namespace) -> None:
    sheets_path, sheets_data = _load_sheets(args.jurisdiction)
    summary = propagate_uniform_grid(sheets_data)
    sheets_path.write_text(json.dumps(sheets_data, indent=2) + "\n", encoding="utf-8")
    refresh_index_bbox(args.jurisdiction.strip("/"), sheets_data)
    print(
        f"Propagated grid for {args.jurisdiction}: "
        f"{summary['propagated']} sheet(s) calibrated from {summary['anchors']} anchor(s)."
    )


def cmd_verify(args: argparse.Namespace) -> None:
    from pyproj import Transformer

    sheets_path, sheets_data = _load_sheets(args.jurisdiction)
    crs_code = sheets_data["crs"]
    to_proj = Transformer.from_crs("EPSG:4326", crs_code, always_xy=True)
    e, n = to_proj.transform(args.lon, args.lat)

    matches = []
    for sheet in sheets_data["sheets"]:
        if not sheet.get("calibrated") or not sheet.get("bounds_wgs84"):
            continue
        if point_in_polygon(args.lon, args.lat, sheet["bounds_wgs84"]):
            u, v = apply_affine(sheet["utm_to_norm_affine"], e, n)
            matches.append((sheet, u, v))

    if not matches:
        print(f"No calibrated sheets in {args.jurisdiction} match ({args.lat}, {args.lon}).")
        return

    for sheet, u, v in matches:
        print(f"Match: {sheet['sheet_id']} (p.{sheet['source_page']}) -> u={u:.5f}, v={v:.5f}")

    if args.out_png:
        import fitz

        sheet, u, v = matches[0]
        tile_pdf = sheets_path.parent / "tiles" / sheet["tile_file"]
        doc = fitz.open(tile_pdf)
        page = doc[0]
        px = u * page.rect.width
        py = v * page.rect.height
        shape = page.new_shape()
        shape.draw_circle(fitz.Point(px, py), 14)
        shape.draw_line(fitz.Point(px - 22, py), fitz.Point(px + 22, py))
        shape.draw_line(fitz.Point(px, py - 22), fitz.Point(px, py + 22))
        shape.finish(color=(0.863, 0.149, 0.149), width=1.75)
        shape.commit()
        pix = page.get_pixmap(dpi=180)
        pix.save(args.out_png)
        doc.close()
        print(f"Saved verification image -> {args.out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate and verify kzt-finder county map sheets.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    cal = subparsers.add_parser("calibrate", help="Calibrate a single sheet using GCPs")
    cal.add_argument("--jurisdiction", required=True, help="Jurisdiction ID (e.g., us/hi/honolulu)")
    cal.add_argument("--sheet", required=True, help="Sheet ID (e.g., E4)")
    cal.add_argument("--gcps-file", help="Optional JSON file of [{u, v, lat, lon}, ...] GCPs (non-interactive)")
    cal.add_argument("--pick-neatline", action="store_true", help="Interactively click neatline frame corners first")
    cal.set_defaults(func=cmd_calibrate)

    prop = subparsers.add_parser("propagate-grid", help="Propagate uniform ArcGIS grid calibration from 2+ anchors")
    prop.add_argument("--jurisdiction", required=True, help="Jurisdiction ID (e.g., us/hi/honolulu)")
    prop.set_defaults(func=cmd_propagate_grid)

    ver = subparsers.add_parser("verify", help="Verify a (lat, lon) coordinate against calibrated sheets")
    ver.add_argument("--jurisdiction", required=True, help="Jurisdiction ID (e.g., us/hi/honolulu)")
    ver.add_argument("--lat", required=True, type=float, help="Latitude (WGS84)")
    ver.add_argument("--lon", required=True, type=float, help="Longitude (WGS84)")
    ver.add_argument("--out-png", help="Optional path to save a pinned verification PNG")
    ver.set_defaults(func=cmd_verify)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
