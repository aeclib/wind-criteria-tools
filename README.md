# wind-criteria-tools

**Live app:** https://aeclib.github.io/wind-criteria-tools/

Zero-backend static web application and offline PDF processing pipeline for locating official county wind criteria map sheets ($K_{zt}$ topographic factor and Exposure Category), resolving deterministic site criteria values, plotting a precision site crosshair, and exporting an annotated **single-page permit-submittal PDF exhibit**.

Data is partitioned by country, state, and jurisdiction (`data/us/<state>/<jurisdiction>/`) with per-jurisdiction CRS metadata so adding new states (such as Seattle / King County, WA) requires zero web-app code changes.

---

## Features

- **URL Query-Parameter Routing:** Accepts `?lat=<lat>&lon=<lon>` (plus optional `&q=`, `&jurisdiction=`, `&sheet=`). Searching a street address geocodes it (Photon with Nominatim fallback) and updates the browser URL to canonical `?lat=...&lon=...` parameters for bookmarking and sharing.
- **On-Demand Single-Tile Loading:** Multi-page county PDFs are pre-split losslessly into individual single-page vector tile PDFs (~0.2–2.5 MB each), so the browser only downloads the tile covering the target site.
- **Permit-Submittal PDF & PNG Export:** Uses `PDF.js` for interactive pan/zoom preview and `pdf-lib` to burn a vector crosshair + site/coordinate callout stamp directly onto the tile PDF for download.
- **Reusable Data Contract:** `data/index.json`, `sheets.json`, and `data/exhibit_spec.json` are plain JSON so external tools (such as `aeckit` skill modules) can reuse the exact same calibrations.

---

## Local Preview

Because the app fetches local JSON and tile PDFs via `fetch()`, serve the repository over HTTP (no build step required):

```bash
cd wind-criteria-tools
python3 -m http.server 8000
```

Then open:
- Landing page: `http://localhost:8000/`
- Direct tile preview: `http://localhost:8000/?jurisdiction=us/hi/honolulu&sheet=E4`
- Direct coordinate link (after calibration): `http://localhost:8000/?lat=21.318500&lon=-157.855100&q=Honolulu%2C+HI`

---

## Calibrating Honolulu County (Oahu) Sheets

The 20 Oahu tiles (`A2.pdf`–`E5.pdf`) are already split and registered under `data/us/hi/honolulu/`. To calibrate coordinates:

1. **Install local Python dependencies** (one-time):
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r scripts/requirements.txt
   ```

2. **Calibrate 2 anchor tiles spanning different rows & columns** (e.g., `B2` North Shore/Wahiawa and `E4` Honolulu/Diamond Head):
   ```bash
   .venv/bin/python scripts/calibrate_sheets.py calibrate --jurisdiction us/hi/honolulu --sheet E4
   .venv/bin/python scripts/calibrate_sheets.py calibrate --jurisdiction us/hi/honolulu --sheet B2
   ```
   - Click 4+ recognizable highway interchanges or coastal landmarks in the `matplotlib` window, press **Enter**, and paste each point's `lat, lon` from Google Maps.
   - Verify the printed **RMS residual error** is `< 25 m`.

3. **Propagate across all 20 Oahu tiles** (uses the uniform 5×5 ArcGIS grid):
   ```bash
   .venv/bin/python scripts/calibrate_sheets.py propagate-grid --jurisdiction us/hi/honolulu
   ```

4. **Spot-check accuracy on another tile** (generates a pinned verification PNG):
   ```bash
   .venv/bin/python scripts/calibrate_sheets.py verify \
     --jurisdiction us/hi/honolulu \
     --lat 21.3069 --lon -157.8583 \
     --out-png /tmp/verify_honolulu.png
   ```

---

## Building Criteria Lookup Grids (`Kzt`, `Exposure`, & `Wind Speed`)

Each jurisdiction can declare all of its offline criteria extractors in `data/<jurisdiction>/pipeline.json` (see [data/us/hi/honolulu/pipeline.json](data/us/hi/honolulu/pipeline.json)). Run the unified `build` command to regenerate continuous raster contour grids (`kzt`), GeoPDF vector-boundary zone grids (`exposure`), and graticule-calibrated vector contour grids (`wind_speed_risk_ii`) and update `sheets.json` idempotently:

```bash
# Rebuild all criteria grids and map layers for Honolulu (Kzt + Exposure + Wind Speed Risk II)
.venv/bin/python scripts/extract_criteria_grid.py build \
  --jurisdiction us/hi/honolulu

# Rebuild only one criterion (e.g., exposure, kzt, or wind_speed_risk_ii)
.venv/bin/python scripts/extract_criteria_grid.py build \
  --jurisdiction us/hi/honolulu --only wind_speed_risk_ii

# Specify an alternate source PDF root and emit QA verification overlays
.venv/bin/python scripts/extract_criteria_grid.py build \
  --jurisdiction us/hi/honolulu \
  --pdf-root ../pdf-resources \
  --qa-dir /tmp/honolulu-qa
```

By default, external source PDFs referenced in `pipeline.json` (such as `hawaii/oahu/exposure.pdf`) are resolved against `--pdf-root`, `$WIND_PDF_ROOT`, or `../pdf-resources`.

To query all resolved criteria deterministically from the CLI (matching the web app bit-for-bit):

```bash
.venv/bin/python scripts/extract_criteria_grid.py query \
  --jurisdiction us/hi/honolulu \
  --lat 21.3185 --lon -157.8551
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
2. Calibrate each sheet (or anchor sheets + `propagate-grid`) using `scripts/calibrate_sheets.py`.
3. `data/index.json` and `data/us/wa/seattle/sheets.json` are updated automatically — the web app immediately supports Washington addresses and coordinates with zero JavaScript changes.

---

## Deploying to GitHub Pages

Published at **https://aeclib.github.io/wind-criteria-tools/** (with `.nojekyll` at the repository root so GitHub Pages serves static assets directly):

1. Push the repository to GitHub (`main` branch).
2. Open **Settings → Pages**.
3. Under **Build and deployment**, select **Deploy from a branch**, branch **`main`**, folder **`/ (root)`**, and click **Save**.
4. *(Optional)* If adding many counties later, host `tiles/` on Cloudflare R2 or GitHub Releases (with CORS enabled) and update `"tile_base_url"` in each jurisdiction's `sheets.json`.

## Stay Updated
You can get project updates on the architecture and design decisions behind this tool on [Substack](https://aeccoder.substack.com/).
