# wind-criteria-tools

**Live app:** https://aeclib.github.io/wind-criteria-tools/

Static web application for looking up official county wind design criteria ($K_{zt}$ topographic factor, Exposure Category, and Basic Wind Speed), verifying site locations directly on official county map sheets, and exporting annotated **single-page permit-submittal PDF exhibits**. You can also export the maps as an image file or even just share the URL for your results.

The tool is free and open-sourced and does not require any costs to run. If you have any questions or issues, please submit them through Github issue tracker. Code contributions are also welcomed.

---

## How It Works

1. **Enter a location:** Open the [live app](https://aeclib.github.io/wind-criteria-tools/) and paste `lat, lon` coordinates (recommended for best accuracy, e.g., copied from Google Maps) or enter a street address, then click **Locate**.
2. **Review criteria & verify on the map:** The **Results** panel displays the site's interpolated/zoned wind criteria while pinning the exact location on the matching official county map sheet. Use the toolbar tabs (**Kzt Map**, **Exposure Map**, **Wind Speed (Risk II)**) to switch views, or switch to the **Browse Maps** tab to inspect individual sheets manually.
3. **Export for submittal:** Use the **Export** menu in the top bar to download a vector **Permit Exhibit (PDF)** stamped with the site crosshair, coordinates, and wind criteria values, save a **Zoomed Snapshot (PNG)**, or copy a shareable link.

### Currently Supported Areas

- **City & County of Honolulu (Oahu, Hawaii)**
  - **Topographic Factor ($K_{zt}$):** 20 detailed contour map tiles (`A2`–`E5`) + site lookup (`0.90–1.60`)
  - **Exposure Category (`< 130 ft`):** Island-wide Exposure Category map + zone lookup (`Exposure B`, `Exposure C (Coastal)`, `Exposure C (Inland)`, `Exposure D`)
  - **Basic Wind Speed (Risk Category II):** 28 detailed contour tiles (`A3`–`F6`, Figure 26.5-2B) + site lookup (`120–200 mph`)

---

## Features

- **Permit-Submittal PDF & PNG Export:** Uses `PDF.js` for interactive pan/zoom preview and `pdf-lib` to burn a vector crosshair and site/criteria callout stamp directly onto the official PDF sheet for download.
- **On-Demand Single-Tile Loading:** Multi-page county PDFs are pre-split losslessly into individual single-page vector tile PDFs, so the browser only downloads the tile covering the target site.
- **URL Query-Parameter Routing:** Accepts `?lat=<lat>&lon=<lon>` (plus optional `&q=`, `&jurisdiction=`, `&layer=`, `&sheet=`). Every lookup updates the browser URL for bookmarking and sharing.

---

## Development

See [DEVELOPMENT.md](DEVELOPMENT.md) for local preview instructions, offline PDF extraction and calibration pipelines, CLI queries, onboarding new jurisdictions, and GitHub Pages deployment.

## Stay Updated

You can get project updates on the architecture and design decisions behind this tool on [Substack](https://aeccoder.substack.com/).

## License

[MIT](LICENSE)
