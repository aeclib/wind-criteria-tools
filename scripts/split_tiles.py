#!/usr/bin/env python3
"""Losslessly split a multi-page county Kzt PDF into per-tile PDFs and register sheets.json."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = REPO_ROOT / "data" / "index.json"

DEFAULT_NEATLINE: Dict[str, float] = {
    "u_min": 0.036,
    "u_max": 0.852,
    "v_min": 0.056,
    "v_max": 0.896,
}

KNOWN_PROJ4: Dict[str, str] = {
    "EPSG:26904": "+proj=utm +zone=4 +ellps=GRS80 +datum=NAD83 +units=m +no_defs",
    "EPSG:26905": "+proj=utm +zone=5 +ellps=GRS80 +datum=NAD83 +units=m +no_defs",
    "EPSG:26910": "+proj=utm +zone=10 +ellps=GRS80 +datum=NAD83 +units=m +no_defs",
    "EPSG:2926": (
        "+proj=lcc +lat_0=47 +lon_0=-120.833333333333 +lat_1=48.7333333333333 "
        "+lat_2=47.5 +x_0=500000.0001016 +y_0=0 +ellps=GRS80 +units=us-ft +no_defs"
    ),
}


def resolve_proj4(crs: str, explicit_proj4: Optional[str] = None) -> str:
    """Resolve a proj4 definition string for the given EPSG code."""
    if explicit_proj4:
        return explicit_proj4
    code = crs.strip().upper()
    if code in KNOWN_PROJ4:
        return KNOWN_PROJ4[code]
    try:
        from pyproj import CRS

        return CRS.from_user_input(code).to_proj4()
    except Exception as exc:
        raise ValueError(
            f"Could not determine proj4 string for '{crs}'. Pass --crs-proj4 explicitly."
        ) from exc


def detect_neatline_norm(page: Any) -> Dict[str, float]:
    """
    Detect the primary map frame neatline rectangle from PDF vector drawings.

    Falls back to DEFAULT_NEATLINE if no clear bordered frame covering 40%-95% of page area is found.
    """
    page_rect = page.rect
    page_w = float(page_rect.width)
    page_h = float(page_rect.height)
    page_area = page_w * page_h
    if page_area <= 0:
        return dict(DEFAULT_NEATLINE)

    best_rect = None
    best_area = 0.0
    for drawing in page.get_drawings():
        rect = drawing.get("rect")
        if rect is None:
            continue
        area = float(rect.width) * float(rect.height)
        ratio = area / page_area
        if 0.40 <= ratio <= 0.95 and area > best_area:
            # Prefer stroked frame borders (not full-page background fills)
            if drawing.get("color") is not None or drawing.get("type") in {"s", "fs"}:
                best_area = area
                best_rect = rect

    if best_rect is None:
        return dict(DEFAULT_NEATLINE)

    return {
        "u_min": round(float(best_rect.x0) / page_w, 5),
        "u_max": round(float(best_rect.x1) / page_w, 5),
        "v_min": round(float(best_rect.y0) / page_h, 5),
        "v_max": round(float(best_rect.y1) / page_h, 5),
    }


def parse_neatline_arg(value: str) -> Dict[str, float]:
    parts = [float(p.strip()) for p in value.split(",")]
    if len(parts) != 4:
        raise ValueError("--neatline must have 4 comma-separated floats: u_min,u_max,v_min,v_max")
    u_min, u_max, v_min, v_max = parts
    if not (0.0 <= u_min < u_max <= 1.0 and 0.0 <= v_min < v_max <= 1.0):
        raise ValueError(f"Invalid neatline bounds: {parts}")
    return {"u_min": u_min, "u_max": u_max, "v_min": v_min, "v_max": v_max}


def parse_sheet_specs(
    doc: Any,
    sheets_arg: Optional[str],
    manifest_path: Optional[Path],
    start_page: int,
    end_page: Optional[int],
    auto_label_regex: Optional[str],
) -> List[Tuple[str, int, str]]:
    """Return list of (sheet_id, 1-based page_number, label) tuples to extract."""
    if manifest_path is not None:
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        return [
            (str(item["sheet_id"]), int(item["page"]), str(item.get("label", f"Sheet {item['sheet_id']}")))
            for item in entries
        ]

    if sheets_arg:
        specs: List[Tuple[str, int, str]] = []
        for token in sheets_arg.split(","):
            sheet_id, page_str = token.strip().split(":")
            specs.append((sheet_id.strip(), int(page_str.strip()), f"Tile {sheet_id.strip()}"))
        return specs

    last_page = end_page if end_page is not None else len(doc)
    pattern = re.compile(auto_label_regex) if auto_label_regex else None
    specs = []
    for page_num in range(start_page, last_page + 1):
        page = doc[page_num - 1]
        sheet_id = f"P{page_num}"
        if pattern is not None:
            raw_text = page.get_text("text")
            # Collapse whitespace/newlines because ArcGIS titles sometimes split glyphs per line
            compact = re.sub(r"\s+", "", raw_text)
            match = pattern.search(raw_text) or pattern.search(compact)
            if match:
                sheet_id = match.group(1)
        specs.append((sheet_id, page_num, f"Tile {sheet_id}"))
    return specs


def update_master_index(
    jurisdiction_id: str,
    name: str,
    state_name: str,
    sheets_rel_path: str,
    geocoder_bias: Optional[Dict[str, float]] = None,
    bbox_wgs84: Optional[List[float]] = None,
) -> None:
    parts = [p for p in jurisdiction_id.strip("/").split("/") if p]
    if len(parts) < 3:
        raise ValueError(
            f"jurisdiction must follow '<country>/<state>/<jurisdiction>' (e.g., 'us/hi/honolulu'), got '{jurisdiction_id}'."
        )
    country, state = parts[0], parts[1]

    if INDEX_PATH.exists():
        index_data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    else:
        index_data = {"schema_version": "1.0", "jurisdictions": []}

    jurisdictions: List[Dict[str, Any]] = index_data.setdefault("jurisdictions", [])
    existing = next((j for j in jurisdictions if j.get("id") == jurisdiction_id), None)

    entry: Dict[str, Any] = existing if existing is not None else {"id": jurisdiction_id}
    entry["country"] = country
    entry["state"] = state
    entry["state_name"] = state_name or entry.get("state_name", state.upper())
    entry["name"] = name
    entry["sheets_path"] = sheets_rel_path
    if geocoder_bias is not None:
        entry["geocoder_bias"] = geocoder_bias
    elif "geocoder_bias" not in entry:
        entry["geocoder_bias"] = None
    if bbox_wgs84 is not None:
        entry["bbox_wgs84"] = bbox_wgs84
    elif "bbox_wgs84" not in entry:
        entry["bbox_wgs84"] = None

    if existing is None:
        jurisdictions.append(entry)
    jurisdictions.sort(key=lambda item: item["id"])

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(index_data, indent=2) + "\n", encoding="utf-8")


def split_county_pdf(
    pdf_path: Path,
    jurisdiction_id: str,
    name: str,
    state_name: str,
    crs: str,
    crs_proj4: Optional[str] = None,
    tile_base_url: Optional[str] = None,
    kzt_legend: Optional[List[float]] = None,
    sheets_arg: Optional[str] = None,
    manifest_path: Optional[Path] = None,
    start_page: int = 1,
    end_page: Optional[int] = None,
    auto_label_regex: Optional[str] = None,
    explicit_neatline: Optional[Dict[str, float]] = None,
    geocoder_bias: Optional[Dict[str, float]] = None,
) -> Path:
    import fitz  # PyMuPDF

    norm_jurisdiction = jurisdiction_id.strip("/")
    jurisdiction_dir = REPO_ROOT / "data" / norm_jurisdiction
    tiles_dir = jurisdiction_dir / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    sheets_path = jurisdiction_dir / "sheets.json"

    existing_sheets_by_id: Dict[str, Dict[str, Any]] = {}
    if sheets_path.exists():
        prev = json.loads(sheets_path.read_text(encoding="utf-8"))
        for item in prev.get("sheets", []):
            existing_sheets_by_id[item["sheet_id"]] = item

    doc = fitz.open(pdf_path)
    try:
        specs = parse_sheet_specs(
            doc=doc,
            sheets_arg=sheets_arg,
            manifest_path=manifest_path,
            start_page=start_page,
            end_page=end_page,
            auto_label_regex=auto_label_regex,
        )

        sheet_records: List[Dict[str, Any]] = []
        for sheet_id, page_num, label in specs:
            out_tile = tiles_dir / f"{sheet_id}.pdf"
            single = fitz.open()
            single.insert_pdf(doc, from_page=page_num - 1, to_page=page_num - 1)
            single.save(out_tile, garbage=4, deflate=True, clean=True)
            single.close()

            page = doc[page_num - 1]
            neatline = dict(explicit_neatline) if explicit_neatline else detect_neatline_norm(page)

            prev_rec = existing_sheets_by_id.get(sheet_id, {})
            record: Dict[str, Any] = {
                "sheet_id": sheet_id,
                "label": prev_rec.get("label", f"{name} — {label}"),
                "source_page": page_num,
                "tile_file": f"{sheet_id}.pdf",
                "page_size_pt": {
                    "width": round(float(page.rect.width), 2),
                    "height": round(float(page.rect.height), 2),
                },
                "neatline_norm": prev_rec.get("neatline_norm", neatline),
                "bounds_wgs84": prev_rec.get("bounds_wgs84"),
                "utm_to_norm_affine": prev_rec.get(
                    "utm_to_norm_affine",
                    {"a": 0.0, "b": 0.0, "c": 0.0, "d": 0.0, "tx": 0.0, "ty": 0.0},
                ),
                "rms_error_m": prev_rec.get("rms_error_m"),
                "calibrated": bool(prev_rec.get("calibrated", False)),
            }
            sheet_records.append(record)
            size_mb = out_tile.stat().st_size / (1024 * 1024)
            print(f"  Extracted {sheet_id} (p.{page_num}) -> {out_tile.relative_to(REPO_ROOT)} ({size_mb:.2f} MB)")
    finally:
        doc.close()

    proj4_str = resolve_proj4(crs, crs_proj4)
    base_url = tile_base_url or f"data/{norm_jurisdiction}/tiles/"
    if not base_url.endswith("/"):
        base_url += "/"

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "jurisdiction_id": norm_jurisdiction,
        "name": name,
        "crs": crs.strip().upper(),
        "crs_proj4": proj4_str,
        "tile_base_url": base_url,
        "source_pdf_name": pdf_path.name,
        "kzt_legend": kzt_legend or [],
        "sheets": sheet_records,
    }
    sheets_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    update_master_index(
        jurisdiction_id=norm_jurisdiction,
        name=name,
        state_name=state_name,
        sheets_rel_path=f"data/{norm_jurisdiction}/sheets.json",
        geocoder_bias=geocoder_bias,
    )
    print(f"Updated {sheets_path.relative_to(REPO_ROOT)} and {INDEX_PATH.relative_to(REPO_ROOT)}")
    return sheets_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Split a multi-page county Kzt PDF into single-page tile PDFs.")
    parser.add_argument("--pdf", required=True, type=Path, help="Path to source multi-page county PDF")
    parser.add_argument(
        "--jurisdiction",
        required=True,
        help="Partitioned jurisdiction ID (e.g., us/hi/honolulu or us/wa/seattle)",
    )
    parser.add_argument("--name", required=True, help="Human-readable jurisdiction name")
    parser.add_argument("--state-name", default="", help="Human-readable state name (e.g., Hawaii, Washington)")
    parser.add_argument("--crs", default="EPSG:26904", help="Projected CRS EPSG code (default: EPSG:26904)")
    parser.add_argument("--crs-proj4", help="Explicit proj4 definition string (optional)")
    parser.add_argument("--tile-base-url", help="Override tile_base_url in sheets.json (e.g., external CDN/R2 URL)")
    parser.add_argument("--kzt-legend", help="Comma-separated Kzt contour values (e.g., 0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6)")
    parser.add_argument("--sheets", help="Explicit comma-separated sheet_id:page pairs (e.g., E4:20,E5:21)")
    parser.add_argument("--manifest", type=Path, help="JSON manifest file listing sheet_id, page, label")
    parser.add_argument("--start-page", type=int, default=1, help="First 1-based page to split (default: 1)")
    parser.add_argument("--end-page", type=int, help="Last 1-based page to split (inclusive)")
    parser.add_argument("--auto-label-regex", help=r"Regex with 1 capture group to extract sheet_id from page text")
    parser.add_argument("--neatline", help="Explicit map frame neatline: u_min,u_max,v_min,v_max")
    parser.add_argument("--bias-lat", type=float, help="Default geocoder bias latitude")
    parser.add_argument("--bias-lon", type=float, help="Default geocoder bias longitude")

    args = parser.parse_args()
    legend = [float(x.strip()) for x in args.kzt_legend.split(",")] if args.kzt_legend else None
    neatline = parse_neatline_arg(args.neatline) if args.neatline else None
    bias = (
        {"lat": args.bias_lat, "lon": args.bias_lon}
        if args.bias_lat is not None and args.bias_lon is not None
        else None
    )

    split_county_pdf(
        pdf_path=args.pdf,
        jurisdiction_id=args.jurisdiction,
        name=args.name,
        state_name=args.state_name,
        crs=args.crs,
        crs_proj4=args.crs_proj4,
        tile_base_url=args.tile_base_url,
        kzt_legend=legend,
        sheets_arg=args.sheets,
        manifest_path=args.manifest,
        start_page=args.start_page,
        end_page=args.end_page,
        auto_label_regex=args.auto_label_regex,
        explicit_neatline=neatline,
        geocoder_bias=bias,
    )


if __name__ == "__main__":
    main()
