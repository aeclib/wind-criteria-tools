# Development & Data Pipeline Guide

This document covers how `wind-criteria-tools` works under the hood, how to run it locally, how to rebuild the offline PDF criteria pipelines, how to onboard new jurisdictions, and how it is deployed to GitHub Pages.

---

## Architecture & Data Contract

`wind-criteria-tools` is a zero-backend static web application:

- **Partitioned data layout:** Jurisdiction data lives under `data/us/<state>/<jurisdiction>/` with per-jurisdiction CRS metadata so onboarding new states/counties requires zero web-app code changes.
- **Registry & exhibit config:**
  - `data/index.json` — lists available jurisdictions, bounding boxes, geocoder biases, and `sheets.json` paths.
  - `data/exhibit_spec.json` — shared styling spec for the crosshair and callout stamp used in vector PDF exports.
  - `data/us/<state>/<jurisdiction>/sheets.json` — registers calibrated map sheets (`sheets` and `map_layers`) and lookup grids (`criteria_grids`).
  - `data/us/<state>/<jurisdiction>/pipeline.json` — declarative build manifest describing how each criterion grid and map layer is extracted from official source PDFs.
- **Deterministic PNG lookup grids:** Each jurisdiction's criteria (e.g., `kzt_grid.png`, `exposure_grid.png`, `wind_speed_risk_ii_grid.png`) are stored as aligned lossless 8-bit grayscale PNGs on a shared projected CRS grid (`25 m/px`). Both the browser (`app.js`) and CLI (`scripts/extract_criteria_grid.py query`) sample the exact same PNGs using identical math (bilinear interpolation for continuous grids, nearest-neighbor for categorical grids).
- **On-demand vector PDF tiles:** Multi-page county PDFs are pre-split losslessly into single-page PDFs so the browser only fetches the tile covering the target coordinate, renders it with `PDF.js`, and burns vector crosshairs/callouts with `pdf-lib`.

---

## Local Preview

Because the app fetches local JSON, PNG grids, and tile PDFs via `fetch()`, serve the repository over HTTP (no build step required):

```bash
cd wind-criteria-tools
python3 -m http.server 8000
```

Then open:
- Landing page: `http://localhost:8000/`
- Direct tile preview: `http://localhost:8000/?jurisdiction=us/hi/honolulu&sheet=E4`
- Direct coordinate link (Kzt view): `http://localhost:8000/?lat=21.318500&lon=-157.855100`
- Direct coordinate link (Exposure view): `http://localhost:8000/?lat=21.318500&lon=-157.855100&layer=exposure`
- Direct coordinate link (Wind Speed Risk II view): `http://localhost:8000/?lat=21.318500&lon=-157.855100&layer=wind_speed_risk_ii`

---

## Python Environment Setup

Install the offline PDF processing dependencies once:

```bash
python3 -m venv .venv
.venv/bin/pip install -r scripts/requirements.txt
```

---

## Building Criteria Lookup Grids (`Kzt`, `Exposure`, & `Wind Speed`)

Each jurisdiction declares its offline criteria extractors in `data/<jurisdiction>/pipeline.json` (see [data/us/hi/honolulu/pipeline.json](data/us/hi/honolulu/pipeline.json)). Run the unified `build` command to regenerate grids and published map layers and update `sheets.json` idempotently:

```bash
# Rebuild all criteria grids and map layers for Honolulu (Kzt + Exposure + Wind Speed Risk II)
.venv/bin/python scripts/extract_criteria_grid.py build \
  --jurisdiction us/hi/honolulu

# Rebuild only one criterion (e.g., kzt, exposure, or wind_speed_risk_ii)
.venv/bin/python scripts/extract_criteria_grid.py build \
  --jurisdiction us/hi/honolulu --only wind_speed_risk_ii

# Specify an alternate source PDF root and emit QA verification overlays
.venv/bin/python scripts/extract_criteria_grid.py build \
  --jurisdiction us/hi/honolulu \
  --pdf-root ../pdf-resources \
  --qa-dir /tmp/honolulu-qa
```

By default, external source PDFs referenced in `pipeline.json` (such as `hawaii/oahu/exposure.pdf` and `hawaii/oahu/wind-speed-risk-II.pdf`) are resolved against `--pdf-root`, `$WIND_PDF_ROOT`, or `../pdf-resources`.

### Supported Extractors
- `tiled_contours` — extracts lossless inline RGB contour strips from calibrated tile PDFs, separates thin/thick strokes, bridges dash gaps, and solves multigrid Laplace interpolation ($\nabla^2 u = 0$) for continuous scalar surfaces (used for Honolulu $K_{zt}$).
- `geopdf_boundaries` — parses ISO 32000 GeoPDF `/VP` + `/Measure` georeferencing, isolates named OCG vector boundary layers, segments land zones via PDF text label seeding + boundary topology, and optionally publishes the auto-calibrated GeoPDF as a switchable map layer (used for Honolulu Exposure Category).
- `graticule_vector_contours` — auto-calibrates multi-page map PDFs directly from printed edge lat/lon graticule ticks, splits pages into per-tile PDFs, extracts color/width-coded vector contour polylines, and solves multigrid Laplace interpolation (used for Honolulu Basic Wind Speed Risk Category II).
- `tiled_zones` — extracts categorical zones from color-filled tiled PDFs via pixel majority voting.

### Deterministic CLI Query

Query all resolved criteria from the command line (matching `app.js` bit-for-bit):

```bash
.venv/bin/python scripts/extract_criteria_grid.py query \
  --jurisdiction us/hi/honolulu \
  --lat 21.3185 --lon -157.8551
```

---

## Calibrating Honolulu County (Oahu) Kzt Sheets

The 20 Oahu $K_{zt}$ tiles (`A2.pdf`–`E5.pdf`) are already split and calibrated under `data/us/hi/honolulu/`. To recalibrate coordinates manually:

1. **Calibrate 2 anchor tiles spanning different rows & columns** (e.g., `B2` North Shore/Wahiawa and `E4` Honolulu/Diamond Head):
   ```bash
   .venv/bin/python scripts/calibrate_sheets.py calibrate --jurisdiction us/hi/honolulu --sheet E4
   .venv/bin/python scripts/calibrate_sheets.py calibrate --jurisdiction us/hi/honolulu --sheet B2
   ```
   - Click 4+ recognizable highway interchanges or coastal landmarks in the `matplotlib` window, press **Enter**, and paste each point's `lat, lon` from Google Maps.
   - Verify the printed **RMS residual error** is `< 25 m`.

2. **Propagate across all 20 Oahu tiles** (uses the uniform 5×5 ArcGIS grid):
   ```bash
   .venv/bin/python scripts/calibrate_sheets.py propagate-grid --jurisdiction us/hi/honolulu
   ```

3. **Spot-check accuracy on another tile** (generates a pinned verification PNG):
   ```bash
   .venv/bin/python scripts/calibrate_sheets.py verify \
     --jurisdiction us/hi/honolulu \
     --lat 21.3069 --lon -157.8583 \
     --out-png /tmp/verify_honolulu.png
   ```

---

## Onboarding a New State / Jurisdiction (e.g., Seattle / King County, WA)

1. Split the source county PDF into `data/us/wa/seattle/tiles/`:
   ```bash
   .venv/bin/python scripts/split_tiles.py \
     --pdf /path/to/seattle-kzt-map.pdf \
     --jurisdiction us/wa/seattle \
     --name "City of Seattle (King County)" \
     --state-name "Washington" \
     --crs EPSG:26910 \
     --bias-lat 47.6062 \
     --bias-lon -122.3321
   ```
2. Calibrate each sheet (or anchor sheets + `propagate-grid`) using `scripts/calibrate_sheets.py`, or add a `pipeline.json` manifest for graticule/GeoPDF auto-calibration.
3. `data/index.json` and `data/us/wa/seattle/sheets.json` are updated automatically — the web app immediately supports the new jurisdiction with zero JavaScript changes.

---

## Deploying to GitHub Pages

Published at **https://aeclib.github.io/wind-criteria-tools/** (with `.nojekyll` at the repository root so GitHub Pages serves static assets directly):

1. Push the repository to GitHub (`main` branch).
2. Open **Settings → Pages**.
3. Under **Build and deployment**, select **Deploy from a branch**, branch **`main`**, folder **`/ (root)`**, and click **Save**.
4. *(Optional)* If adding many counties later, host `tiles/` on Cloudflare R2 or GitHub Releases (with CORS enabled) and update `"tile_base_url"` in each jurisdiction's `sheets.json`.
