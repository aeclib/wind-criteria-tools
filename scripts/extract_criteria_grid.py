#!/usr/bin/env python3
"""
Offline raster criteria grid extractor and deterministic query tool for Wind Criteria Helper.

Extracts calibrated, lossless 8-bit PNG lookup grids from published county PDF maps:
  - `build`: Unified declarative pipeline runner using `data/<jurisdiction>/pipeline.json`.
      Rebuilds all criteria grids for a jurisdiction (e.g., both Kzt and Exposure) in one
      idempotent command, or a subset via `--only <id>`.
  - `extract-contours`: Isoline/contour maps (e.g., Honolulu County Kzt 0.9–1.6)
      1. Extracts native lossless inline RGB strips from each calibrated tile PDF
         (avoiding vector text/grid overlays and PDF resampling).
      2. Separates exact color-coded contour classes and splits thin/thick stroke pairs
         using morphological street-cut healing + disk erosion.
      3. Projects all tiles onto a single jurisdiction-wide projected CRS grid (default 25 m/px),
         safely bridges dash gaps per contour level, and solves Laplace's equation (∇²u = 0)
         via coarse-to-fine Red-Black SOR to obtain a monotonic, overshoot-free surface.
      4. Masks ocean/nodata via scanline border flood-fill, writes an 8-bit grayscale PNG
         (pixel = round(value / scale)), saves QA overlays, and updates `sheets.json`.
  - `extract-zones`: Filled polygon/shaded zone maps on tiled PDFs
      Classifies pixels by legend RGB, closes overlaid street/label gaps, and writes a
      categorical 8-bit PNG grid (lookup uses nearest-neighbor, never interpolation).
  - `extract-geopdf-boundaries`: Single-page GeoPDF vector boundary maps (e.g., Honolulu Exposure)
      Reads embedded ISO 32000 GeoPDF `/VP` + `/Measure` georeferencing, isolates named OCG
      vector boundary layers, segments land zones, seeds classes from PDF text labels +
      boundary topology, and writes a categorical 8-bit PNG grid + QA overlays.
  - `query`: Deterministic coordinate lookup matching `app.js` bit-for-bit (reusable by `aeckit`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import time
import zlib
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import fitz
import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer

from calibrate_sheets import REPO_ROOT, invert_affine


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")

# Built-in presets for published county PDFs
CONTOUR_PRESETS: Dict[str, Dict[str, Any]] = {
    "honolulu-kzt": {
        "id": "kzt",
        "label": "Topographic Factor (Kzt)",
        "unit": "",
        "scale": 0.01,
        "nodata": 0,
        "contour_step": 0.1,
        "min_value": 0.9,
        "max_value": 1.6,
        "ocean_rgb": [255, 255, 255],
        "close_r": 2,
        "erode_r": 4,
        "dilate_r": 8,
        "guard_r": 3,
        "dash_bridge_r": 2,
        "pairs": [
            {"rgb": [115, 76, 0], "thin_value": 0.9, "thick_value": 1.0, "dashed": True},
            {"rgb": [230, 0, 0], "thin_value": 1.1, "thick_value": 1.2, "dashed": True},
            {"rgb": [0, 92, 230], "thin_value": 1.3, "thick_value": 1.4, "dashed": True},
            {"rgb": [0, 0, 0], "thin_value": 1.5, "thick_value": 1.6, "dashed": False},
        ],
    }
}

INLINE_STRIP_RE = re.compile(
    rb"([\d.\-]+\s+[\d.\-]+\s+[\d.\-]+\s+[\d.\-]+\s+[\d.\-]+\s+[\d.\-]+)\s+cm\s+BI\s+([^I]+?)\s+ID\s"
)


# ---------------- Pure-NumPy Morphology & Raster Helpers ----------------


def disk_offsets(r: int) -> List[Tuple[int, int]]:
    return [
        (dy, dx)
        for dy in range(-r, r + 1)
        for dx in range(-r, r + 1)
        if dx * dx + dy * dy <= r * r + 0.5
    ]


def disk_erode(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask.copy()
    h, w = mask.shape
    padded = np.pad(mask, r, mode="constant", constant_values=False)
    out = np.ones((h, w), dtype=bool)
    for dy, dx in disk_offsets(r):
        out &= padded[r + dy : r + dy + h, r + dx : r + dx + w]
    return out


def disk_dilate(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask.copy()
    h, w = mask.shape
    padded = np.pad(mask, r, mode="constant", constant_values=False)
    out = np.zeros((h, w), dtype=bool)
    for dy, dx in disk_offsets(r):
        out |= padded[r + dy : r + dy + h, r + dx : r + dx + w]
    return out


def split_thin_thick(
    mask: np.ndarray,
    close_r: int = 2,
    erode_r: int = 4,
    dilate_r: int = 8,
    guard_r: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Separate thin vs. thick strokes sharing the same RGB color.
    1. Close small street cuts (`close_r`) so crossed thick dots/dashes stay intact.
    2. Erode by `erode_r` to eliminate thin strokes and isolate thick stroke cores.
    3. Dilate cores by `dilate_r` inside `mask` to recover complete thick strokes.
    4. Exclude a narrow `guard_r` band around thick strokes from `thin` to prevent stray slivers.
    """
    if not mask.any():
        empty = np.zeros_like(mask, dtype=bool)
        return empty, empty
    healed = disk_erode(disk_dilate(mask, close_r), close_r)
    core = disk_erode(healed, erode_r)
    thick = disk_dilate(core, dilate_r) & mask
    if thick.any():
        thin = mask & (~disk_dilate(thick, guard_r))
    else:
        thin = mask.copy()
    return thin, thick


def scanline_border_flood_fill(ocean_candidate: np.ndarray) -> np.ndarray:
    """
    Fast scanline flood-fill of `ocean_candidate` pixels reachable from the image border.
    Interior white specular hillshade patches enclosed by land are NOT marked as ocean.
    """
    h, w = ocean_candidate.shape
    visited = np.zeros((h, w), dtype=bool)
    q: deque[Tuple[int, int]] = deque()

    def seed_row(y: int) -> None:
        row = ocean_candidate[y]
        xs = np.flatnonzero(row)
        if xs.size == 0:
            return
        # Push start of each contiguous horizontal run
        breaks = np.where(np.diff(xs) > 1)[0] + 1
        starts = np.concatenate(([0], breaks))
        for s in starts:
            x = int(xs[s])
            if not visited[y, x]:
                q.append((y, x))

    # Seed top, bottom, left, right borders
    seed_row(0)
    seed_row(h - 1)
    for y in range(1, h - 1):
        if ocean_candidate[y, 0] and not visited[y, 0]:
            q.append((y, 0))
        if ocean_candidate[y, w - 1] and not visited[y, w - 1]:
            q.append((y, w - 1))

    while q:
        y, x = q.popleft()
        if visited[y, x] or not ocean_candidate[y, x]:
            continue
        row = ocean_candidate[y]
        vis_row = visited[y]
        x0 = x
        while x0 > 0 and row[x0 - 1] and not vis_row[x0 - 1]:
            x0 -= 1
        x1 = x
        while x1 + 1 < w and row[x1 + 1] and not vis_row[x1 + 1]:
            x1 += 1
        vis_row[x0 : x1 + 1] = True

        for ny in (y - 1, y + 1):
            if 0 <= ny < h:
                nrow = ocean_candidate[ny]
                nvis = visited[ny]
                nx = x0
                while nx <= x1:
                    while nx <= x1 and (not nrow[nx] or nvis[nx]):
                        nx += 1
                    if nx <= x1:
                        q.append((ny, nx))
                        while nx <= x1 and nrow[nx] and not nvis[nx]:
                            nx += 1
    return visited


# ---------------- Native PDF Inline Strip Extractor ----------------


def extract_tile_raster(
    pdf_path: Path,
    neatline_norm: Dict[str, float],
    fallback_dpi: int = 400,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Extract native lossless ArcGIS inline RGB raster strips from a tile PDF.
    Falls back to PyMuPDF rendering clipped to `neatline_norm` if no inline strips exist.

    Returns:
        (rgb_array [H, W, 3] top-down, raster_bounds_norm {u_min, u_max, v_min, v_max})
    """
    doc = fitz.open(pdf_path)
    try:
        page = doc[0]
        pw, ph = float(page.rect.width), float(page.rect.height)
        stream = page.read_contents()
        strips: List[Tuple[List[float], np.ndarray]] = []
        pos = 0
        while True:
            m = INLINE_STRIP_RE.search(stream, pos)
            if not m:
                break
            cm = [float(val) for val in m.group(1).split()]
            hdr = m.group(2).decode("latin1")
            w_m = re.search(r"/W\s+(\d+)", hdr)
            h_m = re.search(r"/H\s+(\d+)", hdr)
            if not w_m or not h_m:
                pos = m.end()
                continue
            sw, sh = int(w_m.group(1)), int(h_m.group(1))
            dobj = zlib.decompressobj()
            raw = dobj.decompress(stream[m.end() :])
            consumed = len(stream[m.end() :]) - len(dobj.unused_data)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(sh, sw, 3)
            # Negative vertical scale in PDF CTM means row 0 is bottom of strip -> flip top-down
            if cm[3] < 0:
                arr = arr[::-1]
            strips.append((cm, arr))
            pos = m.end() + consumed

        if strips and all(s[1].shape[1] == strips[0][1].shape[1] for s in strips):
            # Sort top-to-bottom by PDF top Y (highest y_pdf first)
            strips.sort(key=lambda s: -max(s[0][5], s[0][5] + s[0][3]))
            parts: List[np.ndarray] = []
            for idx, (cm, arr) in enumerate(strips):
                if idx + 1 < len(strips):
                    # Detect 1px vertical overlap between consecutive ArcGIS strips
                    next_cm = strips[idx + 1][0]
                    this_bottom = min(cm[5], cm[5] + cm[3])
                    next_top = max(next_cm[5], next_cm[5] + next_cm[3])
                    pt_per_px = abs(cm[3]) / arr.shape[0]
                    overlap_px = int(round((next_top - this_bottom) / pt_per_px))
                    if 0 < overlap_px < arr.shape[0]:
                        parts.append(arr[:-overlap_px])
                    else:
                        parts.append(arr)
                else:
                    parts.append(arr)
            full = np.vstack(parts)
            x0_pdf = min(min(s[0][4], s[0][4] + s[0][0]) for s in strips)
            x1_pdf = max(max(s[0][4], s[0][4] + s[0][0]) for s in strips)
            y_top_pdf = max(max(s[0][5], s[0][5] + s[0][3]) for s in strips)
            y_bot_pdf = min(min(s[0][5], s[0][5] + s[0][3]) for s in strips)
            bounds_norm = {
                "u_min": x0_pdf / pw,
                "u_max": x1_pdf / pw,
                "v_min": (ph - y_top_pdf) / ph,
                "v_max": (ph - y_bot_pdf) / ph,
            }
            return full, bounds_norm

        # Fallback: rasterize neatline directly via PyMuPDF
        clip = fitz.Rect(
            neatline_norm["u_min"] * pw,
            neatline_norm["v_min"] * ph,
            neatline_norm["u_max"] * pw,
            neatline_norm["v_max"] * ph,
        )
        pix = page.get_pixmap(dpi=fallback_dpi, clip=clip, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
        return arr, dict(neatline_norm)
    finally:
        doc.close()


# ---------------- Coarse-to-Fine Multigrid Laplace Solver ----------------


def _rb_sor_inplace(
    u: np.ndarray,
    fixed: np.ndarray,
    fixed_vals: np.ndarray,
    omega: float,
    iters: int,
    tol: float = 0.0,
) -> float:
    """
    In-place vectorized Red-Black SOR for ∇²u = 0 with zero-flux Neumann outer boundaries
    and Dirichlet fixed contour pixels.
    """
    h, w = u.shape
    # Pad by 1 pixel on all sides for branchless Neumann mirror BCs
    p = np.pad(u, 1, mode="edge")
    free = ~fixed

    # Precompute red/black checker masks on interior
    yy, xx = np.indices((h, w))
    red = ((yy + xx) % 2 == 0) & free
    black = ((yy + xx) % 2 == 1) & free

    max_diff = 0.0
    for it in range(iters):
        # Enforce Neumann edges
        p[0, 1:-1] = p[1, 1:-1]
        p[-1, 1:-1] = p[-2, 1:-1]
        p[1:-1, 0] = p[1:-1, 1]
        p[1:-1, -1] = p[1:-1, -2]

        # Red update
        avg_r = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        cur = p[1:-1, 1:-1]
        upd_r = cur + omega * (avg_r - cur)
        cur[red] = upd_r[red]

        # Update Neumann edges before black pass
        p[0, 1:-1] = p[1, 1:-1]
        p[-1, 1:-1] = p[-2, 1:-1]
        p[1:-1, 0] = p[1:-1, 1]
        p[1:-1, -1] = p[1:-1, -2]

        # Black update
        avg_b = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        upd_b = cur + omega * (avg_b - cur)
        if tol > 0.0 and (it + 1) % 25 == 0:
            diff_r = float(np.max(np.abs(upd_r[red] - cur[red]))) if red.any() else 0.0
            diff_b = float(np.max(np.abs(upd_b[black] - cur[black]))) if black.any() else 0.0
            max_diff = max(diff_r, diff_b)
        cur[black] = upd_b[black]
        cur[fixed] = fixed_vals[fixed]

        if tol > 0.0 and (it + 1) % 25 == 0 and max_diff < tol:
            break

    u[:, :] = p[1:-1, 1:-1]
    return max_diff


def _downsample_dirichlet(fixed: np.ndarray, vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """2x downsample Dirichlet constraints by averaging fixed pixels in each 2x2 block."""
    h, w = fixed.shape
    h2, w2 = (h + 1) // 2, (w + 1) // 2
    pad_h = h2 * 2 - h
    pad_w = w2 * 2 - w
    f_pad = np.pad(fixed, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
    v_pad = np.pad(vals, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
    f_blk = f_pad.reshape(h2, 2, w2, 2)
    v_blk = v_pad.reshape(h2, 2, w2, 2) * f_blk
    cnt = f_blk.sum(axis=(1, 3))
    out_fixed = cnt > 0
    out_vals = np.zeros((h2, w2), dtype=np.float32)
    out_vals[out_fixed] = (v_blk.sum(axis=(1, 3))[out_fixed] / cnt[out_fixed]).astype(np.float32)
    return out_fixed, out_vals


def _upsample_bilinear(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    img = Image.fromarray(arr.astype(np.float32))
    up = img.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
    return np.array(up, dtype=np.float32, copy=True)


def solve_laplace_multigrid(
    fixed: np.ndarray,
    fixed_vals: np.ndarray,
    default_init: float = 1.0,
    levels: int = 5,
    fine_iters: int = 300,
    tol: float = 5e-4,
) -> np.ndarray:
    """
    Solve ∇²u = 0 on the full grid with fixed contour pixels using a coarse-to-fine pyramid.
    Guaranteed to satisfy the discrete maximum principle (no overshoot/undershoot between contours).
    """
    pyramid: List[Tuple[np.ndarray, np.ndarray]] = [(fixed, fixed_vals.astype(np.float32))]
    cur_f, cur_v = fixed, fixed_vals.astype(np.float32)
    for _ in range(levels - 1):
        if min(cur_f.shape) < 80:
            break
        cur_f, cur_v = _downsample_dirichlet(cur_f, cur_v)
        pyramid.append((cur_f, cur_v))

    # Start at coarsest level
    coarsest_f, coarsest_v = pyramid[-1]
    u = np.full(coarsest_f.shape, float(default_init), dtype=np.float32)
    u[coarsest_f] = coarsest_v[coarsest_f]
    _rb_sor_inplace(u, coarsest_f, coarsest_v, omega=1.82, iters=600, tol=1e-5)

    # Refine down to finest level
    for lvl in range(len(pyramid) - 2, -1, -1):
        f_lvl, v_lvl = pyramid[lvl]
        u = _upsample_bilinear(u, f_lvl.shape[0], f_lvl.shape[1])
        u[f_lvl] = v_lvl[f_lvl]
        iters = fine_iters if lvl == 0 else 220
        omega = 1.85 if lvl == 0 else 1.82
        max_diff = _rb_sor_inplace(u, f_lvl, v_lvl, omega=omega, iters=iters, tol=tol if lvl == 0 else 2e-4)
        print(f"    Laplace level {lvl} ({f_lvl.shape[1]}x{f_lvl.shape[0]}): max_delta={max_diff:.5f}")

    return u


# ---------------- Jurisdiction Grid Bounds & Coordinate Helpers ----------------


def compute_jurisdiction_utm_bounds(
    sheets_data: Dict[str, Any],
    resolution_m: float,
) -> Tuple[List[float], int, int]:
    """
    Compute snapped [minE, minN, maxE, maxN] covering all calibrated sheets at `resolution_m`.
    """
    es: List[float] = []
    ns: List[float] = []
    for sheet in sheets_data["sheets"]:
        if not sheet.get("calibrated") or not sheet.get("utm_to_norm_affine"):
            continue
        nl = sheet["neatline_norm"]
        aff = sheet["utm_to_norm_affine"]
        for u in (nl["u_min"], nl["u_max"]):
            for v in (nl["v_min"], nl["v_max"]):
                e, n = invert_affine(aff, u, v)
                es.append(e)
                ns.append(n)
    if not es:
        raise ValueError("No calibrated sheets found in sheets.json.")

    min_e = math.floor(min(es) / resolution_m) * resolution_m
    max_e = math.ceil(max(es) / resolution_m) * resolution_m
    min_n = math.floor(min(ns) / resolution_m) * resolution_m
    max_n = math.ceil(max(ns) / resolution_m) * resolution_m
    nx = int(round((max_e - min_e) / resolution_m))
    ny = int(round((max_n - min_n) / resolution_m))
    return [float(min_e), float(min_n), float(max_e), float(max_n)], nx, ny


def splat_native_mask_to_grid(
    native_mask: np.ndarray,
    bounds_norm: Dict[str, float],
    affine: Dict[str, float],
    utm_bounds: Sequence[float],
    resolution_m: float,
    nx: int,
    ny: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Map every True pixel in a native tile mask -> (u, v) -> (E, N) -> target grid indices (gy, gx).
    Vectorized inverse affine avoids missing thin lines during downsampling.
    """
    ys, xs = np.nonzero(native_mask)
    if ys.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    th, tw = native_mask.shape
    u = bounds_norm["u_min"] + ((xs.astype(np.float64) + 0.5) / tw) * (
        bounds_norm["u_max"] - bounds_norm["u_min"]
    )
    v = bounds_norm["v_min"] + ((ys.astype(np.float64) + 0.5) / th) * (
        bounds_norm["v_max"] - bounds_norm["v_min"]
    )

    mat = np.array([[affine["a"], affine["b"]], [affine["c"], affine["d"]]], dtype=np.float64)
    inv = np.linalg.inv(mat)
    du = u - affine["tx"]
    dv = v - affine["ty"]
    easting = inv[0, 0] * du + inv[0, 1] * dv
    northing = inv[1, 0] * du + inv[1, 1] * dv

    min_e, _, _, max_n = utm_bounds
    gx = np.floor((easting - min_e) / resolution_m).astype(np.int32)
    gy = np.floor((max_n - northing) / resolution_m).astype(np.int32)
    valid = (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny)
    return gy[valid], gx[valid]


def save_lossless_gray_png(grid_u8: np.ndarray, out_path: Path) -> None:
    """Save raw 8-bit grayscale PNG with no ICC/gamma chunks so browsers decode exact integers."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(grid_u8.astype(np.uint8))
    img.save(out_path, format="PNG", optimize=True, compress_level=9)


# ---------------- Subcommand: extract-contours ----------------


def upsert_criteria_grid_entry(sheets_data: Dict[str, Any], entry: Dict[str, Any]) -> None:
    grids = sheets_data.setdefault("criteria_grids", [])
    for idx, existing in enumerate(grids):
        if existing.get("id") == entry["id"]:
            grids[idx] = entry
            return
    grids.append(entry)


def upsert_map_layer_entry(sheets_data: Dict[str, Any], layer_entry: Dict[str, Any]) -> None:
    layers = sheets_data.setdefault("map_layers", [])
    for idx, existing in enumerate(layers):
        if existing.get("id") == layer_entry["id"]:
            layers[idx] = layer_entry
            return
    layers.append(layer_entry)


def publish_geopdf_map_layer(
    doc: fitz.Document,
    page: fitz.Page,
    src_pdf_path: Path,
    target_crs: str,
    publish_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Copy a single-page GeoPDF into the repo and build a calibrated `map_layers` entry
    using its embedded ISO 32000 `/VP` + `/Measure` georeferencing.
    """
    pw, ph = float(page.rect.width), float(page.rect.height)
    page_xref = doc.xref_object(page.xref)
    bbox_m = re.search(r"/BBox\s*\[\s*([^\]]+)\]", page_xref)
    meas_m = re.search(r"/Measure\s+(\d+)\s+0\s+R", page_xref)
    if not bbox_m or not meas_m:
        raise ValueError("GeoPDF page is missing /VP /BBox or /Measure metadata.")

    vp_bbox = [float(v) for v in bbox_m.group(1).split()]
    meas_obj = doc.xref_object(int(meas_m.group(1)))
    gpts = [float(v) for v in re.search(r"/GPTS\s*\[\s*([^\]]+)\]", meas_obj).group(1).split()]
    lpts = [float(v) for v in re.search(r"/LPTS\s*\[\s*([^\]]+)\]", meas_obj).group(1).split()]
    n_pts = min(len(gpts), len(lpts)) // 2

    x_min, x_max = min(vp_bbox[0], vp_bbox[2]), max(vp_bbox[0], vp_bbox[2])
    y_bot, y_top = min(vp_bbox[1], vp_bbox[3]), max(vp_bbox[1], vp_bbox[3])
    neatline_norm = {
        "u_min": round(x_min / pw, 5),
        "u_max": round(x_max / pw, 5),
        "v_min": round((ph - y_top) / ph, 5),
        "v_max": round((ph - y_bot) / ph, 5),
    }

    to_proj = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    to_wgs84 = Transformer.from_crs(target_crs, "EPSG:4326", always_xy=True)

    proj_pts: List[List[float]] = []
    uv_pts: List[List[float]] = []
    for i in range(n_pts):
        lat, lon = gpts[2 * i], gpts[2 * i + 1]
        lx, ly = lpts[2 * i], lpts[2 * i + 1]
        u = (x_min + lx * (x_max - x_min)) / pw
        v = ((ph - y_top) + ly * (y_top - y_bot)) / ph
        e, n = to_proj.transform(lon, lat)
        proj_pts.append([float(e), float(n), 1.0])
        uv_pts.append([float(u), float(v)])

    mat_p = np.asarray(proj_pts, dtype=np.float64)
    mat_uv = np.asarray(uv_pts, dtype=np.float64)
    u_coef = np.linalg.lstsq(mat_p, mat_uv[:, 0], rcond=None)[0]
    v_coef = np.linalg.lstsq(mat_p, mat_uv[:, 1], rcond=None)[0]
    affine = {
        "a": float(u_coef[0]),
        "b": float(u_coef[1]),
        "c": float(v_coef[0]),
        "d": float(v_coef[1]),
        "tx": float(u_coef[2]),
        "ty": float(v_coef[2]),
    }

    # Compute RMS error in projected meters via inverse affine
    errs = []
    for (e_true, n_true, _), (u_val, v_val) in zip(proj_pts, uv_pts):
        e_est, n_est = invert_affine(affine, u_val, v_val)
        errs.append((e_est - e_true) ** 2 + (n_est - n_true) ** 2)
    rms_m = round(float(math.sqrt(sum(errs) / len(errs))), 2)

    # Closed WGS84 corner ring matching sheets.json convention
    corners_uv = [
        (neatline_norm["u_min"], neatline_norm["v_max"]),
        (neatline_norm["u_max"], neatline_norm["v_max"]),
        (neatline_norm["u_max"], neatline_norm["v_min"]),
        (neatline_norm["u_min"], neatline_norm["v_min"]),
        (neatline_norm["u_min"], neatline_norm["v_max"]),
    ]
    bounds_wgs84 = []
    for cu, cv in corners_uv:
        ce, cn = invert_affine(affine, cu, cv)
        lon, lat = to_wgs84.transform(ce, cn)
        bounds_wgs84.append([round(float(lon), 6), round(float(lat), 6)])

    tile_base_url = str(publish_cfg["tile_base_url"])
    if not tile_base_url.endswith("/"):
        tile_base_url += "/"
    tile_file = str(publish_cfg["tile_file"])
    dest_pdf = REPO_ROOT / tile_base_url / tile_file
    dest_pdf.parent.mkdir(parents=True, exist_ok=True)
    if src_pdf_path.resolve() != dest_pdf.resolve():
        shutil.copy2(src_pdf_path, dest_pdf)
    size_kb = dest_pdf.stat().st_size / 1024.0
    print(f"  Published GeoPDF map layer -> {dest_pdf} ({size_kb:.1f} KB, RMS={rms_m:.2f} m)")

    sheet_id = str(publish_cfg.get("sheet_id", publish_cfg["id"].upper()))
    sheet_entry = {
        "sheet_id": sheet_id,
        "source_page": int(publish_cfg.get("source_page", 1)),
        "label": str(publish_cfg.get("sheet_label", publish_cfg["label"])),
        "tile_file": tile_file,
        "page_size_pt": {"width": round(pw, 2), "height": round(ph, 2)},
        "neatline_norm": neatline_norm,
        "bounds_wgs84": bounds_wgs84,
        "utm_to_norm_affine": affine,
        "rms_error_m": rms_m,
        "calibrated": True,
        "calibration_method": "geopdf_vp_measure",
    }
    return {
        "id": str(publish_cfg["id"]),
        "label": str(publish_cfg["label"]),
        "tile_base_url": tile_base_url,
        "sheets": [sheet_entry],
    }


def render_contour_qa_images(
    qa_dir: Path,
    grid_u8: np.ndarray,
    land_mask: np.ndarray,
    class_masks: Dict[float, np.ndarray],
    spec: Dict[str, Any],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    qa_dir.mkdir(parents=True, exist_ok=True)
    scale = float(spec["scale"])
    nodata = int(spec["nodata"])
    vals = grid_u8.astype(np.float32) * scale
    vals[grid_u8 == nodata] = np.nan

    # 1. Full island interpolated Kzt heatmap + extracted contours overlay
    fig, ax = plt.subplots(figsize=(12, 9.5), dpi=160)
    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("#0f172a")
    im = ax.imshow(vals, cmap=cmap, vmin=spec["min_value"], vmax=spec["max_value"], interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(spec["label"])
    ax.set_title(f"{spec['label']} — Extracted Continuous Grid ({grid_u8.shape[1]}x{grid_u8.shape[0]})")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(qa_dir / f"{spec['id']}_heatmap_qa.png", dpi=160)
    plt.close(fig)

    # 2. Bridged contour skeleton on land mask
    h, w = grid_u8.shape
    vis = np.full((h, w, 3), 240, dtype=np.uint8)
    vis[~land_mask] = [18, 28, 45]
    palette = {
        0.9: (170, 120, 45),
        1.0: (100, 55, 0),
        1.1: (255, 130, 130),
        1.2: (210, 0, 0),
        1.3: (90, 185, 255),
        1.4: (0, 70, 220),
        1.5: (155, 40, 230),
        1.6: (15, 15, 15),
    }
    if "styles" in spec:
        for st in spec["styles"]:
            palette[float(st["value"])] = tuple(int(c) for c in st["rgb"])
    for k_val, mask in sorted(class_masks.items()):
        color = palette.get(k_val, (255, 0, 255))
        vis[mask] = color
    Image.fromarray(vis).save(qa_dir / f"{spec['id']}_contours_qa.png")


def run_tiled_contours_extractor(
    jurisdiction: str,
    spec: Dict[str, Any],
    resolution_m: float = 25.0,
    sor_iters: int = 300,
    out_rel: Optional[str] = None,
    qa_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    sheets_path = REPO_ROOT / "data" / jurisdiction / "sheets.json"
    sheets_data = load_json(sheets_path)

    res_m = float(resolution_m)
    utm_bounds, nx, ny = compute_jurisdiction_utm_bounds(sheets_data, res_m)
    print(f"[{spec['id']}] Jurisdiction: {sheets_data['name']} ({sheets_data['crs']})")
    print(f"[{spec['id']}] Target grid:  {nx} x {ny} px @ {res_m:.1f} m/px  bounds={utm_bounds}")

    all_values: List[float] = []
    for p in spec["pairs"]:
        all_values.append(float(p["thin_value"]))
        all_values.append(float(p["thick_value"]))
    class_hits: Dict[float, np.ndarray] = {v: np.zeros((ny, nx), dtype=np.uint16) for v in all_values}
    land_hits = np.zeros((ny, nx), dtype=np.uint16)
    ocean_rgb = tuple(int(c) for c in spec.get("ocean_rgb", [255, 255, 255]))

    tiles_dir = REPO_ROOT / sheets_data["tile_base_url"]
    calibrated_sheets = [s for s in sheets_data["sheets"] if s.get("calibrated")]
    print(f"Extracting contours from {len(calibrated_sheets)} calibrated tile PDFs...")

    for sheet in calibrated_sheets:
        pdf_path = tiles_dir / sheet["tile_file"]
        full, bounds_norm = extract_tile_raster(pdf_path, sheet["neatline_norm"])
        aff = sheet["utm_to_norm_affine"]

        # Track non-ocean pixels onto 25m grid (stride 2 on 3m native raster -> ~6m sample, super fast & complete)
        non_white = ~(
            (full[::2, ::2, 0] == ocean_rgb[0])
            & (full[::2, ::2, 1] == ocean_rgb[1])
            & (full[::2, ::2, 2] == ocean_rgb[2])
        )
        # Map strided coordinates accurately via same neatline bounds
        lgy, lgx = splat_native_mask_to_grid(non_white, bounds_norm, aff, utm_bounds, res_m, nx, ny)
        np.add.at(land_hits, (lgy, lgx), 1)

        counts_str: List[str] = []
        for pair in spec["pairs"]:
            r, g, b = (int(c) for c in pair["rgb"])
            mask = (full[:, :, 0] == r) & (full[:, :, 1] == g) & (full[:, :, 2] == b)
            thin, thick = split_thin_thick(
                mask,
                close_r=int(spec.get("close_r", 2)),
                erode_r=int(spec.get("erode_r", 4)),
                dilate_r=int(spec.get("dilate_r", 8)),
                guard_r=int(spec.get("guard_r", 3)),
            )
            for val, sub_mask in ((float(pair["thin_value"]), thin), (float(pair["thick_value"]), thick)):
                if sub_mask.any():
                    gy, gx = splat_native_mask_to_grid(
                        sub_mask, bounds_norm, aff, utm_bounds, res_m, nx, ny
                    )
                    np.add.at(class_hits[val], (gy, gx), 1)
                    counts_str.append(f"{val:.1f}:{gy.size}")
        print(f"  {sheet['sheet_id']:3s}: " + (", ".join(counts_str) if counts_str else "no contours"))

    # Require >= 8 native pixels in a cell to suppress tiny edge/intersection slivers
    min_cell_hits = int(spec.get("min_cell_hits", 8))
    class_masks: Dict[float, np.ndarray] = {v: (h >= min_cell_hits) for v, h in class_hits.items()}

    # Build clean land mask: flood-fill ocean from outer border so specular white hillshade on land stays land
    print("Building land/ocean mask via border scanline flood-fill...")
    raw_land = land_hits > 0
    # Close tiny 1px seam gaps between adjacent tiles before flood-fill
    raw_land = disk_erode(disk_dilate(raw_land, 1), 1)
    ocean_mask = scanline_border_flood_fill(~raw_land)
    land_mask = ~ocean_mask
    print(f"  Land pixels: {int(land_mask.sum()):,} ({100.0 * land_mask.mean():.1f}% of bbox)")

    # Safely bridge dash gaps per dashed contour class without crossing any other contour class
    bridge_r = int(spec.get("dash_bridge_r", 2))
    if bridge_r > 0:
        print(f"Bridging dash gaps (radius={bridge_r} px = {bridge_r * res_m:.0f} m)...")
        dashed_vals = set()
        for p in spec["pairs"]:
            if p.get("dashed", False):
                dashed_vals.add(float(p["thin_value"]))
                dashed_vals.add(float(p["thick_value"]))
        any_orig = np.zeros((ny, nx), dtype=bool)
        for m in class_masks.values():
            any_orig |= m
        for val in sorted(dashed_vals):
            m = class_masks[val]
            if not m.any():
                continue
            other = any_orig & (~m)
            # Don't let bridges overwrite or touch another contour class
            other_guard = disk_dilate(other, 1)
            closed = disk_erode(disk_dilate(m, bridge_r), bridge_r)
            added = closed & (~m) & (~other_guard)
            class_masks[val] = m | added
            print(f"  Kzt {val:.1f}: +{int(added.sum()):,} bridged cells")

    # Assemble combined Dirichlet mask (average if two adjacent contours share a single 25m cliff cell)
    val_sum = np.zeros((ny, nx), dtype=np.float32)
    val_cnt = np.zeros((ny, nx), dtype=np.uint8)
    for val, m in class_masks.items():
        val_sum[m] += float(val)
        val_cnt[m] += 1
    fixed_mask = val_cnt > 0
    fixed_vals = np.zeros((ny, nx), dtype=np.float32)
    fixed_vals[fixed_mask] = val_sum[fixed_mask] / val_cnt[fixed_mask]
    print(f"Total fixed contour grid cells: {int(fixed_mask.sum()):,}")

    # Solve Laplace ∇²u = 0 on the full grid, then mask ocean to nodata
    print("Solving multigrid Laplace interpolation (∇²u = 0)...")
    surface = solve_laplace_multigrid(
        fixed_mask,
        fixed_vals,
        default_init=1.0,
        levels=5,
        fine_iters=int(sor_iters),
        tol=5e-4,
    )
    surface = np.clip(surface, float(spec["min_value"]), float(spec["max_value"]))

    scale = float(spec["scale"])
    nodata = int(spec["nodata"])
    grid_u8 = np.rint(surface / scale).astype(np.uint8)
    grid_u8[~land_mask] = nodata

    target_rel = out_rel or f"data/{jurisdiction}/{spec['id']}_grid.png"
    out_path = REPO_ROOT / target_rel
    save_lossless_gray_png(grid_u8, out_path)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Saved {out_path} ({nx}x{ny}, {size_kb:.1f} KB) in {time.time() - t0:.1f}s")

    # Register generic criteria_grids entry in sheets.json
    entry: Dict[str, Any] = {
        "id": spec["id"],
        "label": spec["label"],
        "mode": "continuous",
        "path": target_rel,
        "crs": sheets_data["crs"],
        "bounds_projected": utm_bounds,
        "resolution_m": res_m,
        "width": nx,
        "height": ny,
        "scale": scale,
        "nodata": nodata,
        "contour_step": float(spec.get("contour_step", 0.1)),
        "min_value": float(spec["min_value"]),
        "max_value": float(spec["max_value"]),
        "source_method": "pdf_raster_contour_laplace_v1",
    }
    upsert_criteria_grid_entry(sheets_data, entry)
    save_json(sheets_path, sheets_data)
    print(f"Updated {sheets_path} with criteria_grids[{spec['id']!r}].")

    if qa_dir:
        render_contour_qa_images(qa_dir, grid_u8, land_mask, class_masks, spec)
        print(f"Saved QA overlays to {qa_dir}")
    return entry


def cmd_extract_contours(args: argparse.Namespace) -> None:
    if args.spec_json:
        spec = load_json(Path(args.spec_json))
    else:
        if args.preset not in CONTOUR_PRESETS:
            raise ValueError(f"Unknown preset '{args.preset}'. Available: {list(CONTOUR_PRESETS)}")
        spec = dict(CONTOUR_PRESETS[args.preset])
    run_tiled_contours_extractor(
        jurisdiction=args.jurisdiction,
        spec=spec,
        resolution_m=float(args.resolution_m),
        sor_iters=int(args.sor_iters),
        out_rel=args.out,
        qa_dir=Path(args.qa_dir) if args.qa_dir else None,
    )


# ---------------- Subcommand: extract-zones (Tiled Filled-Color Categorical Maps) ----------------


def run_tiled_zones_extractor(
    jurisdiction: str,
    spec: Dict[str, Any],
    resolution_m: float = 25.0,
    out_rel: Optional[str] = None,
    qa_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Generic filled-color zone extractor for categorical tiled PDF maps.
    Requires a JSON spec defining `id`, `label`, `ocean_rgb`, `rgb_tolerance`, `close_r`,
    and `classes`: [{"code": 1, "name": "Exposure B", "rgb": [r, g, b]}, ...].
    """
    t0 = time.time()
    sheets_path = REPO_ROOT / "data" / jurisdiction / "sheets.json"
    sheets_data = load_json(sheets_path)

    res_m = float(resolution_m)
    utm_bounds, nx, ny = compute_jurisdiction_utm_bounds(sheets_data, res_m)
    tol = int(spec.get("rgb_tolerance", 18))
    close_r = int(spec.get("close_r", 3))
    ocean_rgb = tuple(int(c) for c in spec.get("ocean_rgb", [255, 255, 255]))

    classes = spec["classes"]
    votes = {int(c["code"]): np.zeros((ny, nx), dtype=np.uint16) for c in classes}
    land_hits = np.zeros((ny, nx), dtype=np.uint16)

    tiles_dir = REPO_ROOT / sheets_data["tile_base_url"]
    calibrated_sheets = [s for s in sheets_data["sheets"] if s.get("calibrated")]
    for sheet in calibrated_sheets:
        pdf_path = tiles_dir / sheet["tile_file"]
        full, bounds_norm = extract_tile_raster(pdf_path, sheet["neatline_norm"])
        aff = sheet["utm_to_norm_affine"]
        sub = full[::2, ::2]

        non_white = ~(
            (sub[:, :, 0] == ocean_rgb[0])
            & (sub[:, :, 1] == ocean_rgb[1])
            & (sub[:, :, 2] == ocean_rgb[2])
        )
        lgy, lgx = splat_native_mask_to_grid(non_white, bounds_norm, aff, utm_bounds, res_m, nx, ny)
        np.add.at(land_hits, (lgy, lgx), 1)

        sub_i = sub.astype(np.int16)
        for cls in classes:
            r, g, b = (int(v) for v in cls["rgb"])
            m = (
                (np.abs(sub_i[:, :, 0] - r) <= tol)
                & (np.abs(sub_i[:, :, 1] - g) <= tol)
                & (np.abs(sub_i[:, :, 2] - b) <= tol)
            )
            if m.any():
                gy, gx = splat_native_mask_to_grid(m, bounds_norm, aff, utm_bounds, res_m, nx, ny)
                np.add.at(votes[int(cls["code"])], (gy, gx), 1)

    codes = [int(c["code"]) for c in classes]
    vote_stack = np.stack([votes[c] for c in codes], axis=0)
    best_idx = np.argmax(vote_stack, axis=0)
    max_votes = np.max(vote_stack, axis=0)

    nodata = int(spec.get("nodata", 0))
    grid_u8 = np.full((ny, nx), nodata, dtype=np.uint8)
    for i, code in enumerate(codes):
        grid_u8[(best_idx == i) & (max_votes > 0)] = code

    # Fill street/text label gaps inside land via iterative nearest-neighbor dilation
    raw_land = disk_erode(disk_dilate(land_hits > 0, 1), 1)
    land_mask = ~scanline_border_flood_fill(~raw_land)
    for _ in range(close_r):
        missing = land_mask & (grid_u8 == nodata)
        if not missing.any():
            break
        padded = np.pad(grid_u8, 1, mode="edge")
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nbr = padded[1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx]
            fill = missing & (nbr != nodata)
            grid_u8[fill] = nbr[fill]
            missing &= ~fill
    grid_u8[~land_mask] = nodata

    target_rel = out_rel or f"data/{jurisdiction}/{spec['id']}_grid.png"
    out_path = REPO_ROOT / target_rel
    save_lossless_gray_png(grid_u8, out_path)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Saved {out_path} ({nx}x{ny}, {size_kb:.1f} KB) in {time.time() - t0:.1f}s")

    entry = {
        "id": spec["id"],
        "label": spec["label"],
        "mode": "categorical",
        "path": target_rel,
        "crs": sheets_data["crs"],
        "bounds_projected": utm_bounds,
        "resolution_m": res_m,
        "width": nx,
        "height": ny,
        "nodata": nodata,
        "classes": {str(c["code"]): c["name"] for c in classes},
        "source_method": "pdf_raster_zone_majority_v1",
    }
    upsert_criteria_grid_entry(sheets_data, entry)
    save_json(sheets_path, sheets_data)
    print(f"Updated {sheets_path} with criteria_grids[{spec['id']!r}].")

    if qa_dir:
        render_categorical_qa_images(qa_dir, grid_u8, spec)
        print(f"Saved QA overlays to {qa_dir}")
    return entry


def cmd_extract_zones(args: argparse.Namespace) -> None:
    spec = load_json(Path(args.spec_json))
    run_tiled_zones_extractor(
        jurisdiction=args.jurisdiction,
        spec=spec,
        resolution_m=float(args.resolution_m),
        out_rel=args.out,
        qa_dir=Path(args.qa_dir) if args.qa_dir else None,
    )


# ---------------- Subcommand: extract-geopdf-boundaries (GeoPDF Vector Zone Maps) ----------------


def resolve_source_pdf(pdf_spec: str, pdf_root: Optional[Path] = None) -> Path:
    """Resolve a source PDF path against --pdf-root, $WIND_PDF_ROOT, ../pdf-resources, or repo root."""
    p = Path(pdf_spec)
    if p.is_absolute():
        if p.exists():
            return p
        raise FileNotFoundError(f"Source PDF not found: {p}")

    candidates: List[Path] = []
    if pdf_root is not None:
        candidates.append(pdf_root / p)
    env_root = os.environ.get("WIND_PDF_ROOT")
    if env_root:
        candidates.append(Path(env_root) / p)
    candidates.append(REPO_ROOT.parent / "pdf-resources" / p)
    candidates.append(REPO_ROOT / p)

    for cand in candidates:
        if cand.exists():
            return cand
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Source PDF '{pdf_spec}' not found. Pass --pdf-root or set WIND_PDF_ROOT. Tried: {tried}"
    )


def parse_geopdf_affine_to_crs(
    doc: fitz.Document,
    page: fitz.Page,
    target_crs: str,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Parse ISO 32000 GeoPDF `/VP` + `/Measure` (/GPTS, /LPTS) and fit an affine mapping
    from PyMuPDF top-down page coordinates (fx, fy) to `target_crs` (Easting, Northing).
    """
    ph = float(page.rect.height)
    page_xref = doc.xref_object(page.xref)
    bbox_m = re.search(r"/BBox\s*\[\s*([^\]]+)\]", page_xref)
    meas_m = re.search(r"/Measure\s+(\d+)\s+0\s+R", page_xref)
    if not bbox_m or not meas_m:
        raise ValueError("PDF page does not contain ISO 32000 GeoPDF /VP /Measure metadata.")

    vp_bbox = [float(v) for v in bbox_m.group(1).split()]
    meas_obj = doc.xref_object(int(meas_m.group(1)))
    gpts_m = re.search(r"/GPTS\s*\[\s*([^\]]+)\]", meas_obj)
    lpts_m = re.search(r"/LPTS\s*\[\s*([^\]]+)\]", meas_obj)
    if not gpts_m or not lpts_m:
        raise ValueError("GeoPDF /Measure dictionary is missing /GPTS or /LPTS.")

    gpts = [float(v) for v in gpts_m.group(1).split()]
    lpts = [float(v) for v in lpts_m.group(1).split()]
    n_pts = min(len(gpts), len(lpts)) // 2

    x_min, x_max = min(vp_bbox[0], vp_bbox[2]), max(vp_bbox[0], vp_bbox[2])
    y_bot, y_top = min(vp_bbox[1], vp_bbox[3]), max(vp_bbox[1], vp_bbox[3])
    to_proj = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)

    src_pts: List[List[float]] = []
    dst_pts: List[List[float]] = []
    for i in range(n_pts):
        lat, lon = gpts[2 * i], gpts[2 * i + 1]
        lx, ly = lpts[2 * i], lpts[2 * i + 1]
        fx = x_min + lx * (x_max - x_min)
        fy = (ph - y_top) + ly * (y_top - y_bot)
        e, n = to_proj.transform(lon, lat)
        src_pts.append([fx, fy, 1.0])
        dst_pts.append([float(e), float(n)])

    mat_a = np.asarray(src_pts, dtype=np.float64)
    mat_b = np.asarray(dst_pts, dtype=np.float64)
    e_coef = np.linalg.lstsq(mat_a, mat_b[:, 0], rcond=None)[0]
    n_coef = np.linalg.lstsq(mat_a, mat_b[:, 1], rcond=None)[0]
    rms = float(np.sqrt(np.mean((mat_a @ e_coef - mat_b[:, 0]) ** 2 + (mat_a @ n_coef - mat_b[:, 1]) ** 2)))
    return e_coef, n_coef, rms


def _clean_ocg_name(raw_name: str) -> str:
    """Strip surrogate/null bytes left by ArcMap UTF-16BE OCG names."""
    return "".join(ch for ch in raw_name if 32 <= ord(ch) < 127).strip()


def resolve_ocg_tags(doc: fitz.Document, page: fitz.Page) -> Dict[str, str]:
    """Map cleaned OCG layer names (e.g. 'Exposure B/C Boundary') -> PDF content-stream tag ('OC3')."""
    xref_to_name = {xref: _clean_ocg_name(info.get("name", "")) for xref, info in doc.get_ocgs().items()}
    page_xref = doc.xref_object(page.xref)
    res_m = re.search(r"/Resources\s+(\d+)\s+0\s+R", page_xref)
    res_obj = doc.xref_object(int(res_m.group(1))) if res_m else page_xref
    props_m = re.search(r"/Properties\s*<<(.*?)>>", res_obj, flags=re.S)
    if not props_m:
        return {}
    name_to_tag: Dict[str, str] = {}
    for tag, xref_str in re.findall(r"/(OC\w+)\s+(\d+)\s+0\s+R", props_m.group(1)):
        layer_name = xref_to_name.get(int(xref_str))
        if layer_name:
            name_to_tag[layer_name] = tag
    return name_to_tag


def extract_ocg_polylines(stream: str, oc_tag: str, page_height: float) -> List[List[Tuple[float, float]]]:
    """Extract stroked vector polylines inside `/OC /<oc_tag> BDC ... EMC` in PyMuPDF top-down coords."""
    polylines: List[List[Tuple[float, float]]] = []
    for block in re.findall(rf"/OC\s+/{re.escape(oc_tag)}\s+BDC(.*?)EMC", stream, flags=re.S):
        tokens = re.findall(r"[-+]?\d*\.?\d+|[A-Za-z\*]+", block)
        cur: List[Tuple[float, float]] = []
        stack: List[float] = []
        for tok in tokens:
            if re.match(r"^[-+]?\d", tok):
                stack.append(float(tok))
                continue
            if tok == "m" and len(stack) >= 2:
                if len(cur) >= 2:
                    polylines.append(cur)
                cur = [(stack[-2], page_height - stack[-1])]
            elif tok == "l" and len(stack) >= 2:
                cur.append((stack[-2], page_height - stack[-1]))
            elif tok == "c" and len(stack) >= 6:
                cur.append((stack[-2], page_height - stack[-1]))
            elif tok == "h":
                if len(cur) >= 2:
                    cur.append(cur[0])
            elif tok in ("S", "s", "B", "B*", "b", "b*"):
                if tok in ("s", "b", "b*") and len(cur) >= 2:
                    cur.append(cur[0])
                if len(cur) >= 2:
                    polylines.append(cur)
                cur = []
            elif tok == "n":
                # Clip path operator — discard without emitting
                cur = []
            stack.clear()
        if len(cur) >= 2:
            polylines.append(cur)
    return polylines


def _label_connected_components(mask: np.ndarray) -> Tuple[np.ndarray, Dict[int, int]]:
    """Fast 4-connected scanline labeling of True pixels in `mask`."""
    ny, nx = mask.shape
    comp_id = np.zeros((ny, nx), dtype=np.int32)
    comp_sizes: Dict[int, int] = {}
    cur_id = 0
    ys_all, xs_all = np.nonzero(mask)
    for y0, x0 in zip(ys_all, xs_all):
        if comp_id[y0, x0] != 0:
            continue
        cur_id += 1
        q: deque[Tuple[int, int]] = deque([(int(y0), int(x0))])
        size = 0
        while q:
            y, x = q.popleft()
            if comp_id[y, x] != 0 or not mask[y, x]:
                continue
            x_l = x
            while x_l > 0 and mask[y, x_l - 1] and comp_id[y, x_l - 1] == 0:
                x_l -= 1
            x_r = x
            while x_r + 1 < nx and mask[y, x_r + 1] and comp_id[y, x_r + 1] == 0:
                x_r += 1
            comp_id[y, x_l : x_r + 1] = cur_id
            size += x_r - x_l + 1
            for ny_ in (y - 1, y + 1):
                if 0 <= ny_ < ny:
                    xx = x_l
                    while xx <= x_r:
                        while xx <= x_r and (not mask[ny_, xx] or comp_id[ny_, xx] != 0):
                            xx += 1
                        if xx <= x_r:
                            q.append((ny_, xx))
                            while xx <= x_r and mask[ny_, xx] and comp_id[ny_, xx] == 0:
                                xx += 1
        comp_sizes[cur_id] = size
    return comp_id, comp_sizes


def extract_geopdf_land_mask(
    doc: fitz.Document,
    page: fitz.Page,
    stream: str,
    e_coef: np.ndarray,
    n_coef: np.ndarray,
    utm_bounds: Sequence[float],
    res_m: float,
    nx: int,
    ny: int,
    min_interior_water_px: int = 1000,
) -> np.ndarray:
    """
    Reconstruct the crisp land mask from embedded GeoPDF raster strips, accounting for
    per-strip vertical CTM flips and large interior pure-white bays/lochs (e.g., West Loch).
    """
    # Map image XObject name -> CTM d-sign (negative d means stored bottom-up -> flip vertically)
    name_flip: Dict[str, bool] = {}
    for m in re.finditer(
        r"([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s+"
        r"([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s+cm\s*/(\S+)\s+Do",
        stream,
    ):
        name_flip[m.group(7)] = float(m.group(4)) < 0.0

    # Map xref -> XObject name from page Resources
    page_xref = doc.xref_object(page.xref)
    resources_m = re.search(r"/Resources\s+(\d+)\s+0\s+R", page_xref)
    res_obj = doc.xref_object(int(resources_m.group(1))) if resources_m else page_xref
    xref_to_xobj = {
        int(xref_str): name for name, xref_str in re.findall(r"/(\S+)\s+(\d+)\s+0\s+R", res_obj)
    }

    img_infos = sorted(page.get_image_info(xrefs=True), key=lambda d: d["bbox"][1])
    strips: List[Tuple[Tuple[float, float, float, float], np.ndarray]] = []
    for info in img_infos:
        xref = int(info["xref"])
        pix = fitz.Pixmap(doc, xref)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
        xobj_name = xref_to_xobj.get(xref, "")
        if name_flip.get(xobj_name, False):
            arr = arr[::-1]
        strips.append((tuple(info["bbox"]), arr))

    if not strips:
        raise ValueError("GeoPDF page contains no embedded raster image strips for land masking.")

    x0_all = min(b[0] for b, _ in strips)
    x1_all = max(b[2] for b, _ in strips)
    y0_all = min(b[1] for b, _ in strips)
    y1_all = max(b[3] for b, _ in strips)
    parts: List[np.ndarray] = []
    for idx, (bbox, arr) in enumerate(strips):
        if idx + 1 < len(strips):
            next_y0 = strips[idx + 1][0][1]
            pt_per_px = (bbox[3] - bbox[1]) / arr.shape[0]
            overlap = int(round((bbox[3] - next_y0) / pt_per_px))
            parts.append(arr[:-overlap] if 0 < overlap < arr.shape[0] else arr)
        else:
            parts.append(arr)
    native_rgb = np.vstack(parts)
    nh, nw, _ = native_rgb.shape

    native_white = (
        (native_rgb[:, :, 0] >= 250) & (native_rgb[:, :, 1] >= 250) & (native_rgb[:, :, 2] >= 250)
    )
    native_water = scanline_border_flood_fill(native_white)

    # Also treat large enclosed pure-white bays/lochs (e.g., narrow-mouth West Loch) as water
    if min_interior_water_px > 0:
        pure_white_inner = (
            (native_rgb[:, :, 0] == 255)
            & (native_rgb[:, :, 1] == 255)
            & (native_rgb[:, :, 2] == 255)
            & (~native_water)
        )
        if pure_white_inner.any():
            inner_ids, inner_sizes = _label_connected_components(pure_white_inner)
            for cid, sz in inner_sizes.items():
                if sz >= min_interior_water_px:
                    native_water[inner_ids == cid] = True
                    print(f"  Marked enclosed pure-white bay/loch as water ({sz:,} native px)")

    native_land = ~native_water

    # Inverse-map target grid cell centers (E, N) -> fitz (fx, fy) -> native pixel (ix, iy)
    min_e, _, _, max_n = utm_bounds
    mat = np.array([[e_coef[0], e_coef[1]], [n_coef[0], n_coef[1]]], dtype=np.float64)
    inv = np.linalg.inv(mat)
    gx_1d = min_e + (np.arange(nx, dtype=np.float64) + 0.5) * res_m
    gy_1d = max_n - (np.arange(ny, dtype=np.float64) + 0.5) * res_m
    e_grid, n_grid = np.meshgrid(gx_1d, gy_1d)
    d_e = e_grid - e_coef[2]
    d_n = n_grid - n_coef[2]
    fx_grid = inv[0, 0] * d_e + inv[0, 1] * d_n
    fy_grid = inv[1, 0] * d_e + inv[1, 1] * d_n
    ix_grid = np.floor(((fx_grid - x0_all) / (x1_all - x0_all)) * nw).astype(np.int32)
    iy_grid = np.floor(((fy_grid - y0_all) / (y1_all - y0_all)) * nh).astype(np.int32)
    in_bounds = (ix_grid >= 0) & (ix_grid < nw) & (iy_grid >= 0) & (iy_grid < nh)

    land = np.zeros((ny, nx), dtype=bool)
    land[in_bounds] = native_land[iy_grid[in_bounds], ix_grid[in_bounds]]
    return land


def render_categorical_qa_images(
    qa_dir: Path,
    grid_u8: np.ndarray,
    spec: Dict[str, Any],
    bc_mask: Optional[np.ndarray] = None,
    cd_mask: Optional[np.ndarray] = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    qa_dir.mkdir(parents=True, exist_ok=True)
    h, w = grid_u8.shape
    nodata = int(spec.get("nodata", 0))
    vis = np.full((h, w, 3), [18, 28, 45], dtype=np.uint8)
    default_palette = [
        (70, 175, 95),
        (245, 135, 45),
        (245, 210, 65),
        (220, 50, 50),
        (90, 160, 240),
        (170, 95, 220),
    ]

    patches = []
    for idx, cls in enumerate(spec["classes"]):
        code = int(cls["code"])
        rgb = tuple(int(v) for v in cls.get("qa_rgb", default_palette[idx % len(default_palette)]))
        vis[grid_u8 == code] = rgb
        patches.append(mpatches.Patch(color=[c / 255.0 for c in rgb], label=f"{code}: {cls['name']}"))

    if bc_mask is not None:
        vis[bc_mask & (grid_u8 != nodata)] = (0, 0, 0)
    if cd_mask is not None:
        vis[cd_mask & (grid_u8 != nodata)] = (255, 255, 255)

    fig, ax = plt.subplots(figsize=(12, 9.5), dpi=160)
    ax.imshow(vis, interpolation="nearest")
    ax.legend(handles=patches, loc="upper right", framealpha=0.9)
    ax.set_title(f"{spec['label']} — Extracted Categorical Grid ({w}x{h})")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(qa_dir / f"{spec['id']}_zones_qa.png", dpi=160)
    plt.close(fig)


def run_geopdf_boundaries_extractor(
    jurisdiction: str,
    spec: Dict[str, Any],
    pdf_root: Optional[Path] = None,
    resolution_m: float = 25.0,
    out_rel: Optional[str] = None,
    qa_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Extract a categorical zone grid from a single-page GeoPDF with named OCG vector
    boundary layers (e.g., Exposure B/C Boundary and Exposure C/D Boundary) and PDF text labels.
    """
    t0 = time.time()
    sheets_path = REPO_ROOT / "data" / jurisdiction / "sheets.json"
    sheets_data = load_json(sheets_path)
    pdf_path = resolve_source_pdf(str(spec["pdf"]), pdf_root=pdf_root)

    res_m = float(resolution_m)
    utm_bounds, nx, ny = compute_jurisdiction_utm_bounds(sheets_data, res_m)
    min_e, _, _, max_n = utm_bounds
    print(f"[{spec['id']}] Source GeoPDF: {pdf_path}")
    print(f"[{spec['id']}] Target grid:   {nx} x {ny} px @ {res_m:.1f} m/px  bounds={utm_bounds}")

    doc = fitz.open(pdf_path)
    try:
        page = doc[int(spec.get("page_index", 0))]
        ph = float(page.rect.height)
        e_coef, n_coef, rms_m = parse_geopdf_affine_to_crs(doc, page, sheets_data["crs"])
        print(f"  GeoPDF -> {sheets_data['crs']} affine RMS: {rms_m:.2f} m")

        stream = page.read_contents().decode("latin1")
        name_to_tag = resolve_ocg_tags(doc, page)
        layer_cfg = spec["boundary_layers"]
        bc_layer_name = layer_cfg["bc"]
        cd_layer_name = layer_cfg["cd"]
        if bc_layer_name not in name_to_tag or cd_layer_name not in name_to_tag:
            raise ValueError(
                f"Expected OCG layers {bc_layer_name!r}, {cd_layer_name!r} not found. "
                f"Available: {list(name_to_tag)}"
            )

        bc_polys = extract_ocg_polylines(stream, name_to_tag[bc_layer_name], ph)
        cd_polys = extract_ocg_polylines(stream, name_to_tag[cd_layer_name], ph)
        print(f"  Extracted OCG polylines: {bc_layer_name}={len(bc_polys)}, {cd_layer_name}={len(cd_polys)}")

        land = extract_geopdf_land_mask(
            doc,
            page,
            stream,
            e_coef,
            n_coef,
            utm_bounds,
            res_m,
            nx,
            ny,
            min_interior_water_px=int(spec.get("min_interior_water_px", 1000)),
        )
        ocean = ~land
        print(f"  Land pixels: {int(land.sum()):,} ({100.0 * land.mean():.1f}% of bbox)")

        def fitz_to_grid(fx: float, fy: float) -> Tuple[float, float]:
            e = float(e_coef[0] * fx + e_coef[1] * fy + e_coef[2])
            n = float(n_coef[0] * fx + n_coef[1] * fy + n_coef[2])
            return (e - min_e) / res_m - 0.5, (max_n - n) / res_m - 0.5

        line_w = int(spec.get("boundary_line_width_px", 2))
        bc_canvas = Image.new("L", (nx, ny), 0)
        cd_canvas = Image.new("L", (nx, ny), 0)
        draw_bc = ImageDraw.Draw(bc_canvas)
        draw_cd = ImageDraw.Draw(cd_canvas)
        for poly in bc_polys:
            draw_bc.line([fitz_to_grid(x, y) for x, y in poly], fill=255, width=line_w)
        for poly in cd_polys:
            draw_cd.line([fitz_to_grid(x, y) for x, y in poly], fill=255, width=line_w)
        bc_mask = np.asarray(bc_canvas) > 0
        cd_mask = np.asarray(cd_canvas) > 0

        open_mask = land & (~bc_mask) & (~cd_mask)
        comp_id, comp_sizes = _label_connected_components(open_mask)
        n_comps = len(comp_sizes)

        # Pair PDF text labels (e.g., 'B', 'C' + 'Coastal'/'Inland', 'D') to class codes
        pairing = spec.get("label_pairing", {})
        base_tokens = set(pairing.get("base_tokens", ["B", "C", "D"]))
        qual_bases = set(pairing.get("qualified_base_tokens", ["C"]))
        qual_tokens = set(pairing.get("qualifier_tokens", ["Coastal", "Inland"]))
        max_pair_dist = float(pairing.get("max_pair_dist_pt", 35.0))
        all_tokens = base_tokens | qual_tokens

        raw_labels: List[Tuple[str, float, float]] = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    t = span["text"].strip()
                    if t in all_tokens:
                        x0, y0, x1, y1 = span["bbox"]
                        raw_labels.append((t, 0.5 * (x0 + x1), 0.5 * (y0 + y1)))

        sub_labels = [(t, x, y) for t, x, y in raw_labels if t in qual_tokens]
        paired_labels: List[Tuple[str, float, float]] = []
        for t, x, y in raw_labels:
            if t not in base_tokens:
                continue
            if t in qual_bases and sub_labels:
                best = min(sub_labels, key=lambda s: (s[1] - x) ** 2 + (s[2] - y) ** 2)
                dist = math.hypot(best[1] - x, best[2] - y)
                if dist <= max_pair_dist:
                    paired_labels.append((f"Exposure {t} ({best[0]})", x, y))
                    continue
            paired_labels.append((f"Exposure {t}", x, y))

        name_to_code = {str(c["name"]): int(c["code"]) for c in spec["classes"]}
        comp_votes: Dict[int, Counter[str]] = {}
        for lbl, fx, fy in paired_labels:
            if lbl not in name_to_code:
                continue
            gx, gy = fitz_to_grid(fx, fy)
            ix, iy = int(round(gx)), int(round(gy))
            if not (0 <= ix < nx and 0 <= iy < ny):
                continue
            cid = int(comp_id[iy, ix])
            if cid == 0:
                for r in range(1, 20):
                    found = 0
                    for dy in range(-r, r + 1):
                        for dx in range(-r, r + 1):
                            if 0 <= iy + dy < ny and 0 <= ix + dx < nx and comp_id[iy + dy, ix + dx] > 0:
                                found = int(comp_id[iy + dy, ix + dx])
                                break
                        if found:
                            break
                    if found:
                        cid = found
                        break
            if cid > 0:
                comp_votes.setdefault(cid, Counter())[lbl] += 1

        comp_code: Dict[int, int] = {}
        for cid, ctr in comp_votes.items():
            if len(ctr) > 1:
                raise RuntimeError(
                    f"Conflicting PDF zone labels in component #{cid} (size={comp_sizes[cid]}): {dict(ctr)}"
                )
            lbl = ctr.most_common(1)[0][0]
            comp_code[cid] = name_to_code[lbl]
            print(f"  Seeded comp #{cid:4d} ({comp_sizes[cid]:7,d} px) -> {lbl} ({ctr[lbl]} label(s))")

        # Classify unlabeled components (e.g., narrow 600-ft coastal D strips, coastal C bands, offshore islets)
        ocean_adj = disk_dilate(ocean, 1)
        bc_adj = disk_dilate(bc_mask, 1)
        cd_adj = disk_dilate(cd_mask, 1)

        code_b = name_to_code.get("Exposure B", 1)
        code_c_coastal = name_to_code.get("Exposure C (Coastal)", 2)
        code_d = name_to_code.get("Exposure D", 4)

        for cid in range(1, n_comps + 1):
            if cid in comp_code:
                continue
            m = comp_id == cid
            n_oc = int((m & ocean_adj).sum())
            n_cd = int((m & cd_adj).sum())
            n_bc = int((m & bc_adj).sum())
            if n_cd >= 3 and n_bc >= 3:
                comp_code[cid] = code_c_coastal
            elif n_oc > 0 and n_bc < 5:
                comp_code[cid] = code_d
            elif n_bc > 0 and n_oc == 0 and n_cd == 0:
                comp_code[cid] = code_b
            else:
                comp_code[cid] = code_d if n_oc >= n_bc else code_c_coastal

        nodata = int(spec.get("nodata", 0))
        grid_u8 = np.full((ny, nx), nodata, dtype=np.uint8)
        for cid, code in comp_code.items():
            grid_u8[comp_id == cid] = code

        # Fill the 2 px rasterized boundary line pixels inside land via nearest-neighbor dilation
        for _ in range(line_w + 3):
            missing = land & (grid_u8 == nodata)
            if not missing.any():
                break
            padded = np.pad(grid_u8, 1, mode="edge")
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nbr = padded[1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx]
                fill = missing & (nbr != nodata)
                grid_u8[fill] = nbr[fill]
                missing &= ~fill
        grid_u8[ocean] = nodata

        for cls in spec["classes"]:
            code = int(cls["code"])
            cnt = int((grid_u8 == code).sum())
            print(f"  Class {code} ({cls['name']:22s}): {cnt:8,d} px ({cnt * res_m * res_m / 1e6:6.2f} km^2)")

        target_rel = out_rel or f"data/{jurisdiction}/{spec['id']}_grid.png"
        out_path = REPO_ROOT / target_rel
        save_lossless_gray_png(grid_u8, out_path)
        size_kb = out_path.stat().st_size / 1024.0
        print(f"Saved {out_path} ({nx}x{ny}, {size_kb:.1f} KB) in {time.time() - t0:.1f}s")

        entry = {
            "id": spec["id"],
            "label": spec["label"],
            "mode": "categorical",
            "path": target_rel,
            "crs": sheets_data["crs"],
            "bounds_projected": utm_bounds,
            "resolution_m": res_m,
            "width": nx,
            "height": ny,
            "nodata": nodata,
            "classes": {str(c["code"]): c["name"] for c in spec["classes"]},
            "source_method": "geopdf_vector_boundaries_v1",
        }
        upsert_criteria_grid_entry(sheets_data, entry)
        if spec.get("publish_map"):
            layer_entry = publish_geopdf_map_layer(
                doc=doc,
                page=page,
                src_pdf_path=pdf_path,
                target_crs=sheets_data["crs"],
                publish_cfg=spec["publish_map"],
            )
            upsert_map_layer_entry(sheets_data, layer_entry)
        save_json(sheets_path, sheets_data)
        print(f"Updated {sheets_path} with criteria_grids[{spec['id']!r}].")

        if qa_dir:
            render_categorical_qa_images(qa_dir, grid_u8, spec, bc_mask=bc_mask, cd_mask=cd_mask)
            print(f"Saved QA overlays to {qa_dir}")
        return entry
    finally:
        doc.close()


def cmd_extract_geopdf_boundaries(args: argparse.Namespace) -> None:
    spec = load_json(Path(args.spec_json))
    if args.pdf:
        spec["pdf"] = args.pdf
    run_geopdf_boundaries_extractor(
        jurisdiction=args.jurisdiction,
        spec=spec,
        pdf_root=Path(args.pdf_root) if args.pdf_root else None,
        resolution_m=float(args.resolution_m),
        out_rel=args.out,
        qa_dir=Path(args.qa_dir) if args.qa_dir else None,
    )


# ---------------- Subcommand: extract-graticule-contours (Tiled Vector Contour PDFs) ----------------


DMS_TICK_RE = re.compile(r"^(\d+)°(\d+)'([NSEW])$")


def _parse_dms_token(token: str) -> Optional[Tuple[str, float]]:
    m = DMS_TICK_RE.match(token.strip())
    if not m:
        return None
    val = int(m.group(1)) + int(m.group(2)) / 60.0
    if m.group(3) in ("S", "W"):
        val = -val
    axis = "lat" if m.group(3) in ("N", "S") else "lon"
    return axis, val


def _clip_segment_to_rect(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Liang-Barsky line segment clipping to [rx0, rx1] x [ry0, ry1]."""
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - rx0),
        (dx, rx1 - x0),
        (-dy, y0 - ry0),
        (dy, ry1 - y0),
    ):
        if abs(p) < 1e-12:
            if q < 0:
                return None
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)


def _calibrate_graticule_page(
    page: fitz.Page,
    drawings: List[Dict[str, Any]],
    target_crs: str,
    sheet_id_re: re.Pattern[str],
    fallback_id: str,
) -> Tuple[str, fitz.Rect, Dict[str, float], Dict[str, float], List[List[float]], float]:
    """
    Auto-calibrate a detail map sheet from its neatline frame and edge lat/lon graticule ticks.
    Returns (sheet_id, frame_rect, neatline_norm, utm_to_norm_affine, bounds_wgs84, rms_m).
    """
    pw, ph = float(page.rect.width), float(page.rect.height)
    best_frame: Optional[fitz.Rect] = None
    best_area = 0.0
    red_boxes: List[fitz.Rect] = []

    for d in drawings:
        r = d["rect"]
        c = d.get("color")
        rgb = tuple(round(x * 255) for x in c) if c else None
        area = float(r.width * r.height)
        w = round(d.get("width") or 0.0, 2)
        if rgb == (0, 0, 0) and len(d["items"]) <= 5 and 0.8 <= w <= 1.6 and 0.40 <= area / (pw * ph) <= 0.85:
            if area > best_area:
                best_area = area
                best_frame = r
        if (
            rgb
            and rgb[0] > 200
            and rgb[1] < 50
            and rgb[2] < 50
            and r.x0 > pw * 0.72
            and r.y1 < ph * 0.35
            and r.width > 10
            and r.height > 10
        ):
            red_boxes.append(r)

    if best_frame is None:
        raise ValueError(f"Could not detect neatline frame on page {fallback_id}.")

    text_dict = page.get_text("dict")
    sheet_id = fallback_id
    if red_boxes:
        rb = red_boxes[0]
        for blk in text_dict["blocks"]:
            for ln in blk.get("lines", []):
                for sp in ln.get("spans", []):
                    t = sp["text"].strip()
                    if sheet_id_re.match(t):
                        sx = 0.5 * (sp["bbox"][0] + sp["bbox"][2])
                        sy = 0.5 * (sp["bbox"][1] + sp["bbox"][3])
                        if rb.x0 <= sx <= rb.x1 and rb.y0 <= sy <= rb.y1:
                            sheet_id = t

    fx0, fy0, fx1, fy1 = float(best_frame.x0), float(best_frame.y0), float(best_frame.x1), float(best_frame.y1)
    top_ticks: List[float] = []
    bot_ticks: List[float] = []
    left_ticks: List[float] = []
    right_ticks: List[float] = []
    for d in drawings:
        r = d["rect"]
        if r.width < 1.5 and 2.0 <= r.height <= 12.0 and fx0 <= r.x0 <= fx1:
            if abs(r.y1 - fy0) < 3.0 or abs(r.y0 - fy0) < 3.0:
                top_ticks.append(0.5 * (r.x0 + r.x1))
            elif abs(r.y0 - fy1) < 3.0 or abs(r.y1 - fy1) < 3.0:
                bot_ticks.append(0.5 * (r.x0 + r.x1))
        elif r.height < 1.5 and 2.0 <= r.width <= 12.0 and fy0 <= r.y0 <= fy1:
            if abs(r.x1 - fx0) < 3.0 or abs(r.x0 - fx0) < 3.0:
                left_ticks.append(0.5 * (r.y0 + r.y1))
            elif abs(r.x0 - fx1) < 3.0 or abs(r.x1 - fx1) < 3.0:
                right_ticks.append(0.5 * (r.y0 + r.y1))

    lon_lines: Dict[float, Dict[str, Tuple[float, float]]] = {}
    lat_lines: Dict[float, Dict[str, Tuple[float, float]]] = {}
    for blk in text_dict["blocks"]:
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                parsed = _parse_dms_token(sp["text"])
                if not parsed:
                    continue
                axis, val = parsed
                sx = 0.5 * (sp["bbox"][0] + sp["bbox"][2])
                sy = 0.5 * (sp["bbox"][1] + sp["bbox"][3])
                if axis == "lon":
                    if sy < fy0 and top_ticks:
                        tx = min(top_ticks, key=lambda x: abs(x - sx))
                        if abs(tx - sx) < 25.0:
                            lon_lines.setdefault(val, {})["top"] = (tx, fy0)
                    elif sy > fy1 and bot_ticks:
                        tx = min(bot_ticks, key=lambda x: abs(x - sx))
                        if abs(tx - sx) < 25.0:
                            lon_lines.setdefault(val, {})["bot"] = (tx, fy1)
                else:
                    if sx < fx0 and left_ticks:
                        ty = min(left_ticks, key=lambda y: abs(y - sy))
                        if abs(ty - sy) < 25.0:
                            lat_lines.setdefault(val, {})["left"] = (fx0, ty)
                    elif sx > fx1 and right_ticks:
                        ty = min(right_ticks, key=lambda y: abs(y - sy))
                        if abs(ty - sy) < 25.0:
                            lat_lines.setdefault(val, {})["right"] = (fx1, ty)

    to_proj = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    to_wgs84 = Transformer.from_crs(target_crs, "EPSG:4326", always_xy=True)

    gcps_proj: List[List[float]] = []
    gcps_uv: List[List[float]] = []
    for lon_val, ends_lon in lon_lines.items():
        if "top" not in ends_lon or "bot" not in ends_lon:
            continue
        x1, y1 = ends_lon["top"]
        x2, y2 = ends_lon["bot"]
        for lat_val, ends_lat in lat_lines.items():
            if "left" not in ends_lat or "right" not in ends_lat:
                continue
            x3, y3 = ends_lat["left"]
            x4, y4 = ends_lat["right"]
            denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(denom) < 1e-9:
                continue
            px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
            py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
            e, n = to_proj.transform(lon_val, lat_val)
            gcps_proj.append([float(e), float(n), 1.0])
            gcps_uv.append([px / pw, py / ph])

    if len(gcps_proj) < 4:
        raise ValueError(f"Insufficient graticule intersections ({len(gcps_proj)}) on sheet {sheet_id}.")

    mat_p = np.asarray(gcps_proj, dtype=np.float64)
    mat_uv = np.asarray(gcps_uv, dtype=np.float64)
    u_c = np.linalg.lstsq(mat_p, mat_uv[:, 0], rcond=None)[0]
    v_c = np.linalg.lstsq(mat_p, mat_uv[:, 1], rcond=None)[0]
    affine = {
        "a": float(u_c[0]),
        "b": float(u_c[1]),
        "c": float(v_c[0]),
        "d": float(v_c[1]),
        "tx": float(u_c[2]),
        "ty": float(v_c[2]),
    }

    errs = []
    for (e_t, n_t, _), (u_v, v_v) in zip(gcps_proj, gcps_uv):
        e_est, n_est = invert_affine(affine, u_v, v_v)
        errs.append((e_est - e_t) ** 2 + (n_est - n_t) ** 2)
    rms_m = round(float(math.sqrt(sum(errs) / len(errs))), 2)

    neatline_norm = {
        "u_min": round(fx0 / pw, 5),
        "u_max": round(fx1 / pw, 5),
        "v_min": round(fy0 / ph, 5),
        "v_max": round(fy1 / ph, 5),
    }
    corners_uv = [
        (neatline_norm["u_min"], neatline_norm["v_max"]),
        (neatline_norm["u_max"], neatline_norm["v_max"]),
        (neatline_norm["u_max"], neatline_norm["v_min"]),
        (neatline_norm["u_min"], neatline_norm["v_min"]),
        (neatline_norm["u_min"], neatline_norm["v_max"]),
    ]
    bounds_wgs84 = []
    for cu, cv in corners_uv:
        ce, cn = invert_affine(affine, cu, cv)
        lon, lat = to_wgs84.transform(ce, cn)
        bounds_wgs84.append([round(float(lon), 6), round(float(lat), 6)])

    return sheet_id, best_frame, neatline_norm, affine, bounds_wgs84, rms_m


def run_graticule_vector_contours_extractor(
    jurisdiction: str,
    spec: Dict[str, Any],
    pdf_root: Optional[Path] = None,
    resolution_m: float = 25.0,
    sor_iters: int = 300,
    out_rel: Optional[str] = None,
    qa_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Split, auto-calibrate (via edge lat/lon graticule ticks), and extract continuous scalar
    grids from multi-page PDFs with color/width-coded vector contour lines (e.g., Oahu
    Basic Wind Speed Risk Category II maps).
    """
    t0 = time.time()
    sheets_path = REPO_ROOT / "data" / jurisdiction / "sheets.json"
    sheets_data = load_json(sheets_path)
    pdf_path = resolve_source_pdf(str(spec["pdf"]), pdf_root=pdf_root)

    res_m = float(resolution_m)
    utm_bounds, nx, ny = compute_jurisdiction_utm_bounds(sheets_data, res_m)
    min_e, _, _, max_n = utm_bounds
    print(f"[{spec['id']}] Source PDF:  {pdf_path}")
    print(f"[{spec['id']}] Target grid: {nx} x {ny} px @ {res_m:.1f} m/px  bounds={utm_bounds}")

    styles = [
        (float(st["value"]), tuple(int(c) for c in st["rgb"]), float(st["width"]))
        for st in spec["styles"]
    ]
    rgb_tol = int(spec.get("rgb_tol", 8))
    width_tol = float(spec.get("width_tol", 0.18))
    sheet_id_re = re.compile(str(spec.get("sheet_id_regex", r"^[A-Z]\d+$")))
    start_page = int(spec.get("start_page", 2))

    canvases: Dict[float, Image.Image] = {val: Image.new("L", (nx, ny), 0) for val, _, _ in styles}
    draws: Dict[float, ImageDraw.ImageDraw] = {val: ImageDraw.Draw(img) for val, img in canvases.items()}

    publish_cfg = spec.get("publish_map")
    published_sheets: List[Dict[str, Any]] = []
    tiles_out_dir: Optional[Path] = None
    tile_base_url = ""
    if publish_cfg:
        tile_base_url = str(publish_cfg["tile_base_url"])
        if not tile_base_url.endswith("/"):
            tile_base_url += "/"
        tiles_out_dir = REPO_ROOT / tile_base_url
        tiles_out_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    try:
        end_page = int(spec.get("end_page", len(doc)))
        total_segments = {val: 0 for val, _, _ in styles}
        rms_list: List[float] = []

        for pno in range(start_page, end_page + 1):
            page = doc[pno - 1]
            pw, ph = float(page.rect.width), float(page.rect.height)
            drawings = page.get_drawings()
            sheet_id, frame, neatline_norm, affine, bounds_wgs84, rms_m = _calibrate_graticule_page(
                page, drawings, sheets_data["crs"], sheet_id_re, f"P{pno}"
            )
            rms_list.append(rms_m)
            fx0, fy0, fx1, fy1 = float(frame.x0), float(frame.y0), float(frame.x1), float(frame.y1)

            mat = np.array([[affine["a"], affine["b"]], [affine["c"], affine["d"]]], dtype=np.float64)
            inv = np.linalg.inv(mat)
            tx_a, ty_a = affine["tx"], affine["ty"]

            def pt_to_grid(x_pt: float, y_pt: float) -> Tuple[float, float]:
                du = x_pt / pw - tx_a
                dv = y_pt / ph - ty_a
                e = inv[0, 0] * du + inv[0, 1] * dv
                n = inv[1, 0] * du + inv[1, 1] * dv
                return (e - min_e) / res_m - 0.5, (max_n - n) / res_m - 0.5

            page_counts: Dict[float, int] = {}
            for d in drawings:
                c = d.get("color")
                if c is None:
                    continue
                r = d["rect"]
                if r.x1 < fx0 or r.x0 > fx1 or r.y1 < fy0 or r.y0 > fy1:
                    continue
                # Skip neatline border rectangle itself
                if (
                    len(d["items"]) <= 5
                    and abs(r.x0 - fx0) < 2.0
                    and abs(r.x1 - fx1) < 2.0
                    and abs(r.y0 - fy0) < 2.0
                    and abs(r.y1 - fy1) < 2.0
                ):
                    continue
                rgb = (round(c[0] * 255), round(c[1] * 255), round(c[2] * 255))
                w = float(d.get("width") or 0.0)
                matched_val: Optional[float] = None
                for val, s_rgb, s_w in styles:
                    if (
                        abs(rgb[0] - s_rgb[0]) <= rgb_tol
                        and abs(rgb[1] - s_rgb[1]) <= rgb_tol
                        and abs(rgb[2] - s_rgb[2]) <= rgb_tol
                        and abs(w - s_w) <= width_tol
                    ):
                        matched_val = val
                        break
                if matched_val is None:
                    continue

                dr = draws[matched_val]
                for item in d["items"]:
                    op = item[0]
                    if op == "l":
                        p1, p2 = item[1], item[2]
                        clipped = _clip_segment_to_rect(p1.x, p1.y, p2.x, p2.y, fx0, fy0, fx1, fy1)
                        if clipped is not None:
                            g1 = pt_to_grid(clipped[0], clipped[1])
                            g2 = pt_to_grid(clipped[2], clipped[3])
                            dr.line([g1, g2], fill=255, width=1)
                            page_counts[matched_val] = page_counts.get(matched_val, 0) + 1
                    elif op == "c":
                        p0, p1, p2, p3 = item[1], item[2], item[3], item[4]
                        prev = (p0.x, p0.y)
                        for k in range(1, 5):
                            t = k / 4.0
                            mt = 1.0 - t
                            bx = mt**3 * p0.x + 3 * mt**2 * t * p1.x + 3 * mt * t**2 * p2.x + t**3 * p3.x
                            by = mt**3 * p0.y + 3 * mt**2 * t * p1.y + 3 * mt * t**2 * p2.y + t**3 * p3.y
                            clipped = _clip_segment_to_rect(prev[0], prev[1], bx, by, fx0, fy0, fx1, fy1)
                            if clipped is not None:
                                g1 = pt_to_grid(clipped[0], clipped[1])
                                g2 = pt_to_grid(clipped[2], clipped[3])
                                dr.line([g1, g2], fill=255, width=1)
                                page_counts[matched_val] = page_counts.get(matched_val, 0) + 1
                            prev = (bx, by)

            for v, cnt in page_counts.items():
                total_segments[v] += cnt

            if publish_cfg and tiles_out_dir is not None:
                tile_file = f"{sheet_id}.pdf"
                tile_out = tiles_out_dir / tile_file
                single = fitz.open()
                single.insert_pdf(doc, from_page=pno - 1, to_page=pno - 1)
                single.save(tile_out, garbage=4, deflate=True)
                single.close()
                prefix = str(publish_cfg.get("sheet_label_prefix", publish_cfg["label"]))
                published_sheets.append(
                    {
                        "sheet_id": sheet_id,
                        "source_page": pno,
                        "label": f"{prefix} {sheet_id}",
                        "tile_file": tile_file,
                        "page_size_pt": {"width": round(pw, 2), "height": round(ph, 2)},
                        "neatline_norm": neatline_norm,
                        "bounds_wgs84": bounds_wgs84,
                        "utm_to_norm_affine": affine,
                        "rms_error_m": rms_m,
                        "calibrated": True,
                        "calibration_method": "graticule_ticks_auto",
                    }
                )

            summary = ", ".join(f"{v:.0f}:{c}" for v, c in sorted(page_counts.items())) or "no contours"
            print(f"  p.{pno:2d} {sheet_id:3s} (RMS={rms_m:.2f} m): {summary}")

        print(
            f"Calibrated {len(rms_list)} sheets (mean RMS={sum(rms_list)/len(rms_list):.2f} m, "
            f"max RMS={max(rms_list):.2f} m)"
        )

        # Land mask: reuse aligned jurisdiction grid if configured, else full bounding box
        land_mask_rel = spec.get("land_mask_from_grid")
        if land_mask_rel and (REPO_ROOT / land_mask_rel).exists():
            ref = np.asarray(Image.open(REPO_ROOT / land_mask_rel).convert("L"), dtype=np.uint8)
            if ref.shape == (ny, nx):
                land_mask = ref > 0
                print(f"Using aligned land mask from {land_mask_rel} ({int(land_mask.sum()):,} land px)")
            else:
                land_mask = np.ones((ny, nx), dtype=bool)
        else:
            land_mask = np.ones((ny, nx), dtype=bool)

        class_masks: Dict[float, np.ndarray] = {
            val: (np.asarray(img, dtype=np.uint8) > 0) for val, img in canvases.items()
        }
        val_sum = np.zeros((ny, nx), dtype=np.float32)
        val_cnt = np.zeros((ny, nx), dtype=np.uint8)
        for val, m in sorted(class_masks.items()):
            print(f"  Contour {val:5.1f}: {int(m.sum()):6,d} grid cells ({total_segments[val]:,d} vector segs)")
            val_sum[m] += float(val)
            val_cnt[m] += 1

        fixed_mask = val_cnt > 0
        fixed_vals = np.zeros((ny, nx), dtype=np.float32)
        fixed_vals[fixed_mask] = val_sum[fixed_mask] / val_cnt[fixed_mask]
        print(f"Total fixed contour grid cells: {int(fixed_mask.sum()):,}")

        print("Solving multigrid Laplace interpolation (∇²u = 0)...")
        surface = solve_laplace_multigrid(
            fixed_mask,
            fixed_vals,
            default_init=float(spec.get("default_init", spec["min_value"])),
            levels=5,
            fine_iters=int(sor_iters),
            tol=float(spec.get("laplace_tol", 5e-3)),
        )
        surface = np.clip(surface, float(spec["min_value"]), float(spec["max_value"]))

        scale = float(spec.get("scale", 1.0))
        nodata = int(spec.get("nodata", 0))
        grid_u8 = np.rint(surface / scale).astype(np.uint8)
        grid_u8[~land_mask] = nodata

        target_rel = out_rel or f"data/{jurisdiction}/{spec['id']}_grid.png"
        out_path = REPO_ROOT / target_rel
        save_lossless_gray_png(grid_u8, out_path)
        size_kb = out_path.stat().st_size / 1024.0
        print(f"Saved {out_path} ({nx}x{ny}, {size_kb:.1f} KB) in {time.time() - t0:.1f}s")

        entry: Dict[str, Any] = {
            "id": spec["id"],
            "label": spec["label"],
            "mode": "continuous",
            "path": target_rel,
            "crs": sheets_data["crs"],
            "bounds_projected": utm_bounds,
            "resolution_m": res_m,
            "width": nx,
            "height": ny,
            "scale": scale,
            "unit": str(spec.get("unit", "")),
            "decimals": int(spec.get("decimals", 2)),
            "nodata": nodata,
            "contour_step": float(spec.get("contour_step", 10.0)),
            "min_value": float(spec["min_value"]),
            "max_value": float(spec["max_value"]),
            "source_method": "pdf_graticule_vector_contour_laplace_v1",
        }
        if spec.get("short_label"):
            entry["short_label"] = str(spec["short_label"])
        if spec.get("contour_levels"):
            entry["contour_levels"] = [float(v) for v in spec["contour_levels"]]

        upsert_criteria_grid_entry(sheets_data, entry)
        if publish_cfg and published_sheets:
            layer_entry = {
                "id": str(publish_cfg["id"]),
                "label": str(publish_cfg["label"]),
                "tile_base_url": tile_base_url,
                "sheets": published_sheets,
            }
            upsert_map_layer_entry(sheets_data, layer_entry)
            print(f"Published {len(published_sheets)} tile PDFs -> {tiles_out_dir}")
        save_json(sheets_path, sheets_data)
        print(f"Updated {sheets_path} with criteria_grids[{spec['id']!r}].")

        if qa_dir:
            render_contour_qa_images(qa_dir, grid_u8, land_mask, class_masks, spec)
            print(f"Saved QA overlays to {qa_dir}")
        return entry
    finally:
        doc.close()


def cmd_extract_graticule_contours(args: argparse.Namespace) -> None:
    spec = load_json(Path(args.spec_json))
    if args.pdf:
        spec["pdf"] = args.pdf
    run_graticule_vector_contours_extractor(
        jurisdiction=args.jurisdiction,
        spec=spec,
        pdf_root=Path(args.pdf_root) if args.pdf_root else None,
        resolution_m=float(args.resolution_m),
        sor_iters=int(args.sor_iters),
        out_rel=args.out,
        qa_dir=Path(args.qa_dir) if args.qa_dir else None,
    )


# ---------------- Subcommand: build (Unified Declarative Pipeline Runner) ----------------


def cmd_build(args: argparse.Namespace) -> None:
    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else REPO_ROOT / "data" / args.jurisdiction / "pipeline.json"
    )
    manifest = load_json(manifest_path)
    jurisdiction = args.jurisdiction or manifest["jurisdiction"]
    default_res = float(args.resolution_m or manifest.get("resolution_m", 25.0))
    pdf_root = Path(args.pdf_root) if args.pdf_root else None
    qa_dir = Path(args.qa_dir) if args.qa_dir else None
    only_ids = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None

    criteria_list = manifest.get("criteria", [])
    selected = [c for c in criteria_list if only_ids is None or c["id"] in only_ids]
    if not selected:
        avail = [c["id"] for c in criteria_list]
        raise ValueError(f"No matching criteria in {manifest_path}. Requested={args.only!r}, available={avail}")

    print(f"Running build pipeline from {manifest_path} ({len(selected)} criterion/criteria)...")
    t_all = time.time()
    for item in selected:
        extractor = item["extractor"]
        res_m = float(args.resolution_m or item.get("resolution_m", default_res))
        out_rel = item.get("out")
        print(f"\n=== Building criterion '{item['id']}' ({extractor}) ===")
        if extractor == "tiled_contours":
            if "preset" in item:
                preset_name = item["preset"]
                if preset_name not in CONTOUR_PRESETS:
                    raise ValueError(f"Unknown contour preset '{preset_name}'")
                spec = dict(CONTOUR_PRESETS[preset_name])
                spec.update({k: v for k, v in item.items() if k in ("id", "label")})
            else:
                spec = dict(item)
            run_tiled_contours_extractor(
                jurisdiction=jurisdiction,
                spec=spec,
                resolution_m=res_m,
                sor_iters=int(item.get("sor_iters", 300)),
                out_rel=out_rel,
                qa_dir=qa_dir,
            )
        elif extractor == "tiled_zones":
            run_tiled_zones_extractor(
                jurisdiction=jurisdiction,
                spec=item,
                resolution_m=res_m,
                out_rel=out_rel,
                qa_dir=qa_dir,
            )
        elif extractor == "geopdf_boundaries":
            run_geopdf_boundaries_extractor(
                jurisdiction=jurisdiction,
                spec=item,
                pdf_root=pdf_root,
                resolution_m=res_m,
                out_rel=out_rel,
                qa_dir=qa_dir,
            )
        elif extractor == "graticule_vector_contours":
            run_graticule_vector_contours_extractor(
                jurisdiction=jurisdiction,
                spec=item,
                pdf_root=pdf_root,
                resolution_m=res_m,
                sor_iters=int(item.get("sor_iters", 300)),
                out_rel=out_rel,
                qa_dir=qa_dir,
            )
        else:
            raise ValueError(f"Unsupported extractor '{extractor}' for criterion '{item['id']}'")

    print(f"\nCompleted {len(selected)} build step(s) for {jurisdiction} in {time.time() - t_all:.1f}s.")


# ---------------- Deterministic Query Engine (Bit-for-Bit JS Parity) ----------------


def sample_criteria_grid(
    grid_meta: Dict[str, Any],
    grid_u8: np.ndarray,
    easting: float,
    northing: float,
) -> Optional[Dict[str, Any]]:
    """
    Sample a criteria grid at projected (easting, northing).
    Uses exact pixel-center convention matching `app.js`:
      px = (E - minE) / (maxE - minE) * width - 0.5
      py = (maxN - N) / (maxN - minN) * height - 0.5
    """
    min_e, min_n, max_e, max_n = grid_meta["bounds_projected"]
    h, w = grid_u8.shape
    if easting < min_e or easting > max_e or northing < min_n or northing > max_n:
        return None

    px = ((easting - min_e) / (max_e - min_e)) * w - 0.5
    py = ((max_n - northing) / (max_n - min_n)) * h - 0.5
    px = max(0.0, min(float(w - 1), px))
    py = max(0.0, min(float(h - 1), py))
    nodata = int(grid_meta.get("nodata", 0))

    if grid_meta["mode"] == "categorical":
        ix = int(round(px))
        iy = int(round(py))
        code = int(grid_u8[iy, ix])
        if code == nodata:
            return None
        label = grid_meta.get("classes", {}).get(str(code), str(code))
        return {
            "id": grid_meta["id"],
            "label": grid_meta["label"],
            "mode": "categorical",
            "code": code,
            "value": label,
            "display": label,
        }

    # Continuous bilinear interpolation ignoring nodata corners
    x0 = int(math.floor(px))
    y0 = int(math.floor(py))
    x1 = min(w - 1, x0 + 1)
    y1 = min(h - 1, y0 + 1)
    fx = px - x0
    fy = py - y0

    corners = [
        (int(grid_u8[y0, x0]), (1.0 - fx) * (1.0 - fy)),
        (int(grid_u8[y0, x1]), fx * (1.0 - fy)),
        (int(grid_u8[y1, x0]), (1.0 - fx) * fy),
        (int(grid_u8[y1, x1]), fx * fy),
    ]
    w_sum = 0.0
    v_sum = 0.0
    for val, wt in corners:
        if val != nodata and wt > 0.0:
            v_sum += val * wt
            w_sum += wt
    if w_sum <= 0.0:
        return None

    scale = float(grid_meta.get("scale", 0.01))
    interp = (v_sum / w_sum) * scale
    step = float(grid_meta.get("contour_step", 0.1))
    min_v = float(grid_meta.get("min_value", 0.0))
    max_v = float(grid_meta.get("max_value", 10.0))
    decimals = int(grid_meta.get("decimals", 2))
    unit = str(grid_meta.get("unit", "")).strip()
    unit_suffix = f" {unit}" if unit else ""
    band_dec = 0 if decimals == 0 else 1

    rounded = round(interp, decimals)
    if decimals == 0:
        rounded = int(rounded)

    levels = grid_meta.get("contour_levels")
    if isinstance(levels, list) and len(levels) >= 2:
        sorted_lvls = sorted(float(v) for v in levels)
        band_lo = sorted_lvls[0]
        band_hi = sorted_lvls[-1]
        for idx in range(len(sorted_lvls) - 1):
            if float(rounded) <= sorted_lvls[idx + 1] + 1e-6:
                band_lo = sorted_lvls[idx]
                band_hi = sorted_lvls[idx + 1]
                break
        if float(rounded) >= sorted_lvls[-1] - 1e-6:
            band_lo = sorted_lvls[-1]
            band_hi = sorted_lvls[-1]
    else:
        band_lo = max(min_v, math.floor((float(rounded) + 1e-9) / step) * step)
        band_hi = min(max_v, band_lo + step)

    if abs(float(rounded) - band_lo) < 1e-6:
        if float(rounded) < max_v - 1e-6:
            band_text = f"on {band_lo:.{band_dec}f}{unit_suffix} contour"
        else:
            band_text = f">= {max_v:.{band_dec}f}{unit_suffix}"
    elif abs(float(rounded) - band_hi) < 1e-6:
        if float(rounded) < max_v - 1e-6:
            band_text = f"on {band_hi:.{band_dec}f}{unit_suffix} contour"
        else:
            band_text = f">= {max_v:.{band_dec}f}{unit_suffix}"
    else:
        band_text = f"{band_lo:.{band_dec}f}–{band_hi:.{band_dec}f}{unit_suffix}"

    val_str = f"{rounded:.{decimals}f}{unit_suffix}"
    return {
        "id": grid_meta["id"],
        "label": grid_meta["label"],
        "mode": "continuous",
        "value": rounded,
        "unit": unit,
        "band_low": round(band_lo, 2),
        "band_high": round(band_hi, 2),
        "display": f"{val_str} ({band_text})",
    }


def query_jurisdiction_criteria(jurisdiction_id: str, lat: float, lon: float) -> Dict[str, Any]:
    sheets_path = REPO_ROOT / "data" / jurisdiction_id / "sheets.json"
    sheets_data = load_json(sheets_path)
    to_proj = Transformer.from_crs("EPSG:4326", sheets_data["crs"], always_xy=True)
    easting, northing = to_proj.transform(lon, lat)

    results: List[Dict[str, Any]] = []
    for grid_meta in sheets_data.get("criteria_grids", []):
        img_path = REPO_ROOT / grid_meta["path"]
        grid_u8 = np.asarray(Image.open(img_path).convert("L"), dtype=np.uint8)
        hit = sample_criteria_grid(grid_meta, grid_u8, float(easting), float(northing))
        if hit is not None:
            results.append(hit)

    return {
        "jurisdiction_id": jurisdiction_id,
        "lat": lat,
        "lon": lon,
        "crs": sheets_data["crs"],
        "easting": round(float(easting), 2),
        "northing": round(float(northing), 2),
        "criteria": results,
    }


def cmd_query(args: argparse.Namespace) -> None:
    out = query_jurisdiction_criteria(args.jurisdiction, float(args.lat), float(args.lon))
    print(json.dumps(out, indent=2))


# ---------------- CLI Entrypoint ----------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract deterministic criteria PNG grids from calibrated county PDF maps."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bld = sub.add_parser(
        "build",
        help="Run all criteria extractors declared in data/<jurisdiction>/pipeline.json (e.g., kzt + exposure).",
    )
    p_bld.add_argument("--jurisdiction", required=True, help="e.g., us/hi/honolulu")
    p_bld.add_argument("--manifest", default=None, help="Optional custom pipeline.json path")
    p_bld.add_argument(
        "--only",
        default=None,
        help="Comma-separated criteria IDs to rebuild (e.g., 'exposure' or 'kzt,exposure')",
    )
    p_bld.add_argument(
        "--pdf-root",
        default=None,
        help="Root directory for external source PDFs (defaults to $WIND_PDF_ROOT or ../pdf-resources)",
    )
    p_bld.add_argument("--resolution-m", type=float, default=None, help="Override target grid resolution (m/px)")
    p_bld.add_argument("--qa-dir", default=None, help="Optional directory to write QA verification PNGs")
    p_bld.set_defaults(func=cmd_build)

    p_cnt = sub.add_parser("extract-contours", help="Extract continuous scalar grid from contour PDF tiles.")
    p_cnt.add_argument("--jurisdiction", required=True, help="e.g., us/hi/honolulu")
    p_cnt.add_argument("--preset", default="honolulu-kzt", help="Built-in contour preset (default: honolulu-kzt)")
    p_cnt.add_argument("--spec-json", default=None, help="Optional custom contour spec JSON file")
    p_cnt.add_argument("--resolution-m", type=float, default=25.0, help="Grid cell size in meters (default: 25)")
    p_cnt.add_argument("--sor-iters", type=int, default=300, help="Finest-level Laplace SOR iterations (default: 300)")
    p_cnt.add_argument("--out", default=None, help="Optional output PNG path relative to repo root")
    p_cnt.add_argument("--qa-dir", default=None, help="Optional directory to write QA heatmap & contour overlays")
    p_cnt.set_defaults(func=cmd_extract_contours)

    p_zn = sub.add_parser("extract-zones", help="Extract categorical zone grid from filled-color PDF tiles.")
    p_zn.add_argument("--jurisdiction", required=True, help="e.g., us/hi/honolulu")
    p_zn.add_argument("--spec-json", required=True, help="Zone color/class spec JSON file")
    p_zn.add_argument("--resolution-m", type=float, default=25.0, help="Grid cell size in meters (default: 25)")
    p_zn.add_argument("--out", default=None, help="Optional output PNG path relative to repo root")
    p_zn.add_argument("--qa-dir", default=None, help="Optional directory to write QA zone overlays")
    p_zn.set_defaults(func=cmd_extract_zones)

    p_gb = sub.add_parser(
        "extract-geopdf-boundaries",
        help="Extract categorical zone grid from a GeoPDF with vector OCG boundary layers (e.g., Exposure).",
    )
    p_gb.add_argument("--jurisdiction", required=True, help="e.g., us/hi/honolulu")
    p_gb.add_argument("--spec-json", required=True, help="GeoPDF boundary spec JSON file")
    p_gb.add_argument("--pdf", default=None, help="Override source GeoPDF path")
    p_gb.add_argument("--pdf-root", default=None, help="Root directory for relative source PDF paths")
    p_gb.add_argument("--resolution-m", type=float, default=25.0, help="Grid cell size in meters (default: 25)")
    p_gb.add_argument("--out", default=None, help="Optional output PNG path relative to repo root")
    p_gb.add_argument("--qa-dir", default=None, help="Optional directory to write QA zone overlays")
    p_gb.set_defaults(func=cmd_extract_geopdf_boundaries)

    p_gv = sub.add_parser(
        "extract-graticule-contours",
        help="Split, graticule-calibrate, and extract vector contours from a multi-page wind speed PDF.",
    )
    p_gv.add_argument("--jurisdiction", required=True, help="e.g., us/hi/honolulu")
    p_gv.add_argument("--spec-json", required=True, help="Vector contour spec JSON file")
    p_gv.add_argument("--pdf", default=None, help="Override source PDF path")
    p_gv.add_argument("--pdf-root", default=None, help="Root directory for relative source PDF paths")
    p_gv.add_argument("--resolution-m", type=float, default=25.0, help="Grid cell size in meters (default: 25)")
    p_gv.add_argument("--sor-iters", type=int, default=300, help="Finest-level Laplace SOR iterations (default: 300)")
    p_gv.add_argument("--out", default=None, help="Optional output PNG path relative to repo root")
    p_gv.add_argument("--qa-dir", default=None, help="Optional directory to write QA overlays")
    p_gv.set_defaults(func=cmd_extract_graticule_contours)

    p_q = sub.add_parser("query", help="Query resolved criteria deterministically for a lat/lon coordinate.")
    p_q.add_argument("--jurisdiction", required=True, help="e.g., us/hi/honolulu")
    p_q.add_argument("--lat", type=float, required=True)
    p_q.add_argument("--lon", type=float, required=True)
    p_q.set_defaults(func=cmd_query)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
