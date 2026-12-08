import * as pdfjsLib from "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.8.69/build/pdf.min.mjs";

pdfjsLib.GlobalWorkerOptions.workerSrc =
  "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.8.69/build/pdf.worker.min.mjs";

const BASE_PDF_SCALE = 2.25;
const MIN_ZOOM = 0.25;
const MAX_ZOOM = 8.0;
const SHOW_PDF_CALLOUT = false; // Toggle to re-enable permit callout box on exported PDFs

const state = {
  indexData: null,
  exhibitSpec: null,
  sampleLocations: [],
  lastRandomKey: "",
  sheetsCache: new Map(), // jurisdiction_id -> sheets.json object
  tileBytesCache: new Map(), // tileUrl -> Uint8Array (raw single-page PDF bytes)
  criteriaGridCache: new Map(), // gridPath -> { width, height, data: Uint8ClampedArray }
  activeSite: null, // { lat, lon, label }
  activeProjected: null, // { easting, northing }
  activeJurisdiction: null, // sheets.json object
  activeLayer: null, // { id, label, tile_base_url, sheets }
  appMode: "lookup", // "lookup" | "browse"
  browseJurisdictionData: null, // sheets.json currently selected in Browse Tiles
  browseLayerId: "", // layer id currently selected in Browse Tiles / toolbar
  matchedSheets: [], // [{ sheet, u, v, edgeMargin }]
  activeSheet: null, // sheet object
  activePin: null, // { u, v } or null when manually browsing
  activeCriteria: [], // [{ id, label, mode, value, display, ... }]
  view: { zoom: 1, tx: 0, ty: 0 },
  dragging: false,
  dragStart: { x: 0, y: 0, tx: 0, ty: 0 },
};

const els = {
  tabLookup: document.getElementById("tab-lookup"),
  tabBrowse: document.getElementById("tab-browse"),
  lookupView: document.getElementById("lookup-view"),
  browseView: document.getElementById("browse-view"),
  searchForm: document.getElementById("search-form"),
  jurisdictionSelect: document.getElementById("jurisdiction-select"),
  queryInput: document.getElementById("query-input"),
  searchBtn: document.getElementById("search-btn"),
  randomBtn: document.getElementById("random-btn"),
  statusBanner: document.getElementById("status-banner"),
  criteriaResults: document.getElementById("criteria-results"),
  criteriaCards: document.getElementById("criteria-cards"),
  siteMeta: document.getElementById("site-meta"),
  resolvedAddressBox: document.getElementById("resolved-address-box"),
  metaAddress: document.getElementById("meta-address"),
  metaCoords: document.getElementById("meta-coords"),
  metaJurisdiction: document.getElementById("meta-jurisdiction"),
  metaSheet: document.getElementById("meta-sheet"),
  metaUv: document.getElementById("meta-uv"),
  matchesPanel: document.getElementById("matches-panel"),
  sheetPills: document.getElementById("sheet-pills"),
  exportDropdown: document.getElementById("export-dropdown"),
  exportMenuBtn: document.getElementById("export-menu-btn"),
  exportMenu: document.getElementById("export-menu"),
  downloadPdfBtn: document.getElementById("download-pdf-btn"),
  downloadAllPdfBtn: document.getElementById("download-all-pdf-btn"),
  downloadPngBtn: document.getElementById("download-png-btn"),
  copyLinkBtn: document.getElementById("copy-link-btn"),
  browseJurisdiction: document.getElementById("browse-jurisdiction"),
  browseLayerSelect: document.getElementById("browse-layer-select"),
  browseSheet: document.getElementById("browse-sheet"),
  browseOpenBtn: document.getElementById("browse-open-btn"),
  layerSwitcher: document.getElementById("layer-switcher"),
  viewerViewport: document.getElementById("viewer-viewport"),
  emptyState: document.getElementById("empty-state"),
  loadingOverlay: document.getElementById("loading-overlay"),
  loadingText: document.getElementById("loading-text"),
  canvasStage: document.getElementById("canvas-stage"),
  pdfCanvas: document.getElementById("pdf-canvas"),
  overlayCanvas: document.getElementById("overlay-canvas"),
  zoomInBtn: document.getElementById("zoom-in-btn"),
  zoomOutBtn: document.getElementById("zoom-out-btn"),
  zoomReadout: document.getElementById("zoom-readout"),
  fitBtn: document.getElementById("fit-btn"),
  centerPinBtn: document.getElementById("center-pin-btn"),
};

// ---------------- Geometry & Projection Helpers ----------------

function parseCoordinateInput(raw) {
  const match = raw
    .trim()
    .match(/^\s*(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)\s*$/);
  if (!match) return null;
  const lat = Number.parseFloat(match[1]);
  const lon = Number.parseFloat(match[2]);
  if (Number.isNaN(lat) || Number.isNaN(lon)) return null;
  if (lat < -90 || lat > 90 || lon < -180 || lon > 180) return null;
  return { lat, lon };
}

function pointInRing(lon, lat, ring) {
  let inside = false;
  for (let i = 0; i < ring.length - 1; i += 1) {
    const [x1, y1] = ring[i];
    const [x2, y2] = ring[i + 1];
    if ((y1 > lat) !== (y2 > lat)) {
      const xIntersect = ((x2 - x1) * (lat - y1)) / (y2 - y1) + x1;
      if (lon < xIntersect) inside = !inside;
    }
  }
  return inside;
}

function projectToJurisdiction(lon, lat, sheetsData) {
  const code = sheetsData.crs;
  if (!window.proj4.defs(code)) {
    window.proj4.defs(code, sheetsData.crs_proj4);
  }
  const [easting, northing] = window.proj4("EPSG:4326", code, [lon, lat]);
  return { easting, northing };
}

function applyAffine(affine, easting, northing) {
  return {
    u: affine.a * easting + affine.b * northing + affine.tx,
    v: affine.c * easting + affine.d * northing + affine.ty,
  };
}

function neatlineEdgeMargin(u, v, nl) {
  return Math.min(u - nl.u_min, nl.u_max - u, v - nl.v_min, nl.v_max - v);
}

function getJurisdictionLayers(sheetsData) {
  if (!sheetsData) return [];
  const primary = {
    id: sheetsData.primary_layer_id || "kzt",
    label: sheetsData.primary_layer_label || "Kzt Map",
    tile_base_url: sheetsData.tile_base_url,
    sheets: sheetsData.sheets || [],
  };
  const extras = Array.isArray(sheetsData.map_layers) ? sheetsData.map_layers : [];
  return [primary, ...extras];
}

function resolveJurisdictionLayer(sheetsData, preferredLayerId = "") {
  const layers = getJurisdictionLayers(sheetsData);
  if (layers.length === 0) return null;
  if (preferredLayerId) {
    const found = layers.find((l) => l.id.toLowerCase() === preferredLayerId.toLowerCase());
    if (found) return found;
  }
  return layers[0];
}

function matchSheetsInLayer(layer, lon, lat, easting, northing) {
  const calibrated = (layer?.sheets || []).filter((s) => s.calibrated && s.bounds_wgs84);
  const hits = [];
  for (const sheet of calibrated) {
    if (pointInRing(lon, lat, sheet.bounds_wgs84)) {
      const { u, v } = applyAffine(sheet.utm_to_norm_affine, easting, northing);
      const edgeMargin = neatlineEdgeMargin(u, v, sheet.neatline_norm);
      hits.push({ sheet, u, v, edgeMargin });
    }
  }
  hits.sort((a, b) => b.edgeMargin - a.edgeMargin);
  return { hits, calibratedCount: calibrated.length };
}

// ---------------- Data Loading & Geocoding ----------------

async function fetchJson(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to load ${url} (HTTP ${resp.status})`);
  return resp.json();
}

async function loadJurisdictionSheets(jurisdictionId) {
  if (state.sheetsCache.has(jurisdictionId)) {
    return state.sheetsCache.get(jurisdictionId);
  }
  const meta = state.indexData.jurisdictions.find((j) => j.id === jurisdictionId);
  if (!meta) throw new Error(`Unknown jurisdiction '${jurisdictionId}'.`);
  const data = await fetchJson(meta.sheets_path);
  state.sheetsCache.set(jurisdictionId, data);
  return data;
}

async function loadCriteriaGrid(gridMeta) {
  if (state.criteriaGridCache.has(gridMeta.path)) {
    return state.criteriaGridCache.get(gridMeta.path);
  }
  const resp = await fetch(gridMeta.path);
  if (!resp.ok) {
    throw new Error(`Failed to load criteria grid ${gridMeta.path} (HTTP ${resp.status})`);
  }
  const blob = await resp.blob();
  let width;
  let height;
  let source;
  if (typeof window.createImageBitmap === "function") {
    source = await window.createImageBitmap(blob, { colorSpaceConversion: "none" });
    width = source.width;
    height = source.height;
  } else {
    source = await new Promise((resolve, reject) => {
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        resolve(img);
      };
      img.onerror = (err) => {
        URL.revokeObjectURL(url);
        reject(err);
      };
      img.src = url;
    });
    width = source.naturalWidth;
    height = source.naturalHeight;
  }

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(source, 0, 0);
  if (typeof source.close === "function") source.close();

  const rgba = ctx.getImageData(0, 0, width, height).data;
  // Store 1 byte per pixel (grayscale PNG R channel) to minimize RAM
  const data = new Uint8Array(width * height);
  for (let i = 0; i < data.length; i += 1) {
    data[i] = rgba[i * 4];
  }
  const entry = { width, height, data };
  state.criteriaGridCache.set(gridMeta.path, entry);
  return entry;
}

function sampleCriteriaGrid(gridMeta, grid, easting, northing) {
  const [minE, minN, maxE, maxN] = gridMeta.bounds_projected;
  const { width, height, data } = grid;
  if (easting < minE || easting > maxE || northing < minN || northing > maxN) {
    return null;
  }

  let px = ((easting - minE) / (maxE - minE)) * width - 0.5;
  let py = ((maxN - northing) / (maxN - minN)) * height - 0.5;
  px = Math.max(0, Math.min(width - 1, px));
  py = Math.max(0, Math.min(height - 1, py));
  const nodata = gridMeta.nodata ?? 0;

  if (gridMeta.mode === "categorical") {
    const ix = Math.round(px);
    const iy = Math.round(py);
    const code = data[iy * width + ix];
    if (code === nodata) return null;
    const label = gridMeta.classes?.[String(code)] ?? String(code);
    return {
      id: gridMeta.id,
      label: gridMeta.label,
      mode: "categorical",
      code,
      value: label,
      subtext: "",
      display: label,
      pdfDisplay: label,
    };
  }

  // Continuous bilinear interpolation ignoring nodata corners
  const x0 = Math.floor(px);
  const y0 = Math.floor(py);
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);
  const fx = px - x0;
  const fy = py - y0;

  const corners = [
    [data[y0 * width + x0], (1 - fx) * (1 - fy)],
    [data[y0 * width + x1], fx * (1 - fy)],
    [data[y1 * width + x0], (1 - fx) * fy],
    [data[y1 * width + x1], fx * fy],
  ];
  let wSum = 0;
  let vSum = 0;
  for (const [val, wt] of corners) {
    if (val !== nodata && wt > 0) {
      vSum += val * wt;
      wSum += wt;
    }
  }
  if (wSum <= 0) return null;

  const scale = gridMeta.scale ?? 0.01;
  const interp = (vSum / wSum) * scale;
  const step = gridMeta.contour_step ?? 0.1;
  const minV = gridMeta.min_value ?? 0;
  const maxV = gridMeta.max_value ?? 10;
  const decimals = gridMeta.decimals ?? 2;
  const unit = (gridMeta.unit || "").trim();
  const unitSuffix = unit ? ` ${unit}` : "";
  const bandDec = decimals === 0 ? 0 : 1;
  const mult = 10 ** decimals;
  const rounded = Math.round(interp * mult) / mult;

  let bandLo;
  let bandHi;
  if (Array.isArray(gridMeta.contour_levels) && gridMeta.contour_levels.length >= 2) {
    const sorted = [...gridMeta.contour_levels].map(Number).sort((a, b) => a - b);
    bandLo = sorted[0];
    bandHi = sorted[sorted.length - 1];
    for (let i = 0; i < sorted.length - 1; i += 1) {
      if (rounded <= sorted[i + 1] + 1e-6) {
        bandLo = sorted[i];
        bandHi = sorted[i + 1];
        break;
      }
    }
    if (rounded >= sorted[sorted.length - 1] - 1e-6) {
      bandLo = sorted[sorted.length - 1];
      bandHi = sorted[sorted.length - 1];
    }
  } else {
    bandLo = Math.max(minV, Math.floor((rounded + 1e-9) / step) * step);
    bandHi = Math.min(maxV, bandLo + step);
  }

  let bandText;
  let pdfBandText;
  if (Math.abs(rounded - bandLo) < 1e-6) {
    bandText =
      rounded < maxV - 1e-6
        ? `on ${bandLo.toFixed(bandDec)}${unitSuffix} contour`
        : `>= ${maxV.toFixed(bandDec)}${unitSuffix}`;
    pdfBandText = bandText;
  } else if (Math.abs(rounded - bandHi) < 1e-6) {
    bandText =
      rounded < maxV - 1e-6
        ? `on ${bandHi.toFixed(bandDec)}${unitSuffix} contour`
        : `>= ${maxV.toFixed(bandDec)}${unitSuffix}`;
    pdfBandText = bandText;
  } else {
    bandText = `${bandLo.toFixed(bandDec)}–${bandHi.toFixed(bandDec)}${unitSuffix}`;
    pdfBandText = `${bandLo.toFixed(bandDec)}-${bandHi.toFixed(bandDec)}${unitSuffix}`;
  }

  const formattedValue = `${rounded.toFixed(decimals)}${unitSuffix}`;
  return {
    id: gridMeta.id,
    label: gridMeta.label,
    shortLabel: gridMeta.short_label || "",
    mode: "continuous",
    value: rounded,
    unit,
    formattedValue,
    bandLow: Math.round(bandLo * 100) / 100,
    bandHigh: Math.round(bandHi * 100) / 100,
    subtext: bandText,
    display: `${formattedValue} (${bandText})`,
    pdfDisplay: `${formattedValue} (${pdfBandText})`,
  };
}

async function resolveSiteCriteria(sheetsData, easting, northing) {
  const grids = sheetsData?.criteria_grids;
  if (!Array.isArray(grids) || grids.length === 0) return [];
  const results = [];
  for (const gridMeta of grids) {
    try {
      const grid = await loadCriteriaGrid(gridMeta);
      const sampled = sampleCriteriaGrid(gridMeta, grid, easting, northing);
      if (sampled) results.push(sampled);
    } catch (err) {
      console.warn(`Failed to resolve criteria grid '${gridMeta.id}':`, err);
    }
  }
  return results;
}

async function geocodeAddress(query, bias) {
  // Primary: Photon geocoder
  try {
    const params = new URLSearchParams({ q: query, limit: "3" });
    if (bias && typeof bias.lat === "number" && typeof bias.lon === "number") {
      params.set("lat", String(bias.lat));
      params.set("lon", String(bias.lon));
    }
    const resp = await fetch(`https://photon.komoot.io/api/?${params.toString()}`);
    if (resp.ok) {
      const json = await resp.json();
      if (json.features && json.features.length > 0) {
        const feat = json.features[0];
        const [lon, lat] = feat.geometry.coordinates;
        const props = feat.properties || {};
        const labelParts = [
          props.housenumber && props.street
            ? `${props.housenumber} ${props.street}`
            : props.street || props.name,
          props.city || props.county,
          props.state,
          props.postcode,
        ].filter(Boolean);
        return { lat, lon, label: labelParts.join(", ") || query };
      }
    }
  } catch (err) {
    console.warn("Photon geocoder failed, falling back to Nominatim:", err);
  }

  // Fallback: OpenStreetMap Nominatim
  const nomParams = new URLSearchParams({
    format: "json",
    limit: "3",
    q: query,
  });
  const nomResp = await fetch(`https://nominatim.openstreetmap.org/search?${nomParams.toString()}`, {
    headers: { Accept: "application/json" },
  });
  if (!nomResp.ok) {
    throw new Error(`Geocoder error (HTTP ${nomResp.status}). Try pasting 'lat, lon' directly.`);
  }
  const results = await nomResp.json();
  if (!results || results.length === 0) {
    throw new Error(`Address '${query}' could not be geocoded. Try adding city/state or pasting 'lat, lon'.`);
  }
  return {
    lat: Number.parseFloat(results[0].lat),
    lon: Number.parseFloat(results[0].lon),
    label: results[0].display_name || query,
  };
}

// ---------------- URL Query-Parameter Routing ----------------

function buildUrlParams({ lat, lon, q, jurisdiction, layer, sheet }) {
  const params = new URLSearchParams();
  if (typeof lat === "number" && typeof lon === "number") {
    params.set("lat", lat.toFixed(6));
    params.set("lon", lon.toFixed(6));
  }
  if (q) params.set("q", q);
  if (jurisdiction && jurisdiction !== "auto") params.set("jurisdiction", jurisdiction);
  if (layer && layer !== "kzt") params.set("layer", layer);
  if (sheet) params.set("sheet", sheet);
  const qs = params.toString();
  return qs ? `${window.location.pathname}?${qs}` : window.location.pathname;
}

function updateUrl(paramsObj, replace = false) {
  const nextUrl = buildUrlParams(paramsObj);
  if (replace) {
    window.history.replaceState(paramsObj, "", nextUrl);
  } else {
    window.history.pushState(paramsObj, "", nextUrl);
  }
}

function readUrlParams() {
  const params = new URLSearchParams(window.location.search);
  const latRaw = params.get("lat");
  const lonRaw = params.get("lon");
  const lat = latRaw !== null ? Number.parseFloat(latRaw) : null;
  const lon = lonRaw !== null ? Number.parseFloat(lonRaw) : null;
  const validCoords =
    lat !== null &&
    lon !== null &&
    !Number.isNaN(lat) &&
    !Number.isNaN(lon) &&
    lat >= -90 &&
    lat <= 90 &&
    lon >= -180 &&
    lon <= 180;

  return {
    hasCoords: validCoords,
    lat: validCoords ? lat : null,
    lon: validCoords ? lon : null,
    q: params.get("q") || "",
    jurisdiction: params.get("jurisdiction") || "auto",
    layer: params.get("layer") || "",
    sheet: params.get("sheet") || "",
  };
}

// ---------------- Status & UI Helpers ----------------

function setStatus(message, tone = "idle") {
  if (!message) {
    els.statusBanner.textContent = "";
    els.statusBanner.hidden = true;
    return;
  }
  els.statusBanner.hidden = false;
  els.statusBanner.textContent = message;
  els.statusBanner.className = `status-banner status-${tone}`;
}

function setLoading(isLoading, text = "Loading tile PDF...") {
  els.loadingText.textContent = text;
  els.loadingOverlay.hidden = !isLoading;
}

function renderCriteriaResults() {
  els.criteriaCards.innerHTML = "";
  if (!state.activeCriteria || state.activeCriteria.length === 0) {
    els.criteriaResults.hidden = true;
    window.__windCriteriaResult = null;
    return;
  }
  els.criteriaResults.hidden = false;
  for (const item of state.activeCriteria) {
    const card = document.createElement("div");
    card.className = "criteria-card";
    card.dataset.criteriaId = item.id;

    const labelEl = document.createElement("span");
    labelEl.className = "criteria-label";
    labelEl.textContent = item.label;

    const valEl = document.createElement("span");
    valEl.className = "criteria-value";
    valEl.textContent =
      item.mode === "continuous"
        ? item.formattedValue || item.value.toFixed(2)
        : String(item.value);

    if (item.subtext) {
      const subEl = document.createElement("span");
      subEl.className = "criteria-sub";
      subEl.textContent = item.subtext;
      valEl.appendChild(subEl);
    }

    card.appendChild(labelEl);
    card.appendChild(valEl);
    els.criteriaCards.appendChild(card);
  }
  window.__windCriteriaResult = {
    jurisdiction_id: state.activeJurisdiction?.jurisdiction_id || null,
    site: state.activeSite,
    sheet_id: state.activeSheet?.sheet_id || null,
    criteria: state.activeCriteria.map((c) => ({
      id: c.id,
      label: c.label,
      mode: c.mode,
      value: c.value,
      display: c.display,
    })),
  };
}

function setAppMode(mode) {
  const next = mode === "browse" ? "browse" : "lookup";
  state.appMode = next;
  const isBrowse = next === "browse";
  els.lookupView.hidden = isBrowse;
  els.browseView.hidden = !isBrowse;
  els.tabLookup.classList.toggle("active", !isBrowse);
  els.tabLookup.setAttribute("aria-selected", !isBrowse ? "true" : "false");
  els.tabBrowse.classList.toggle("active", isBrowse);
  els.tabBrowse.setAttribute("aria-selected", isBrowse ? "true" : "false");
}

function setExportMenuOpen(isOpen) {
  const open = Boolean(isOpen) && !els.exportMenuBtn.disabled;
  els.exportMenu.hidden = !open;
  els.exportMenuBtn.setAttribute("aria-expanded", open ? "true" : "false");
}

function updateSidebarMeta() {
  const hasSheet = Boolean(state.activeSheet);
  const canExport = hasSheet || Boolean(state.activeSite);
  const canExportAll = Boolean(
    state.activeJurisdiction &&
    state.activeSite &&
    state.activeProjected &&
    getJurisdictionLayers(state.activeJurisdiction).length > 1
  );
  els.exportMenuBtn.disabled = !canExport;
  if (!canExport) setExportMenuOpen(false);
  els.downloadPdfBtn.disabled = !hasSheet;
  els.downloadAllPdfBtn.disabled = !canExportAll;
  els.downloadPngBtn.disabled = !hasSheet;
  els.copyLinkBtn.disabled = !canExport;
  els.zoomInBtn.disabled = !hasSheet;
  els.zoomOutBtn.disabled = !hasSheet;
  els.fitBtn.disabled = !hasSheet;
  els.centerPinBtn.disabled = !state.activePin;

  const showResolvedAddress = Boolean(state.activeSite?.isAddress && state.activeSite?.label);
  els.resolvedAddressBox.hidden = !showResolvedAddress;
  els.metaAddress.textContent = showResolvedAddress ? state.activeSite.label : "";

  if (!state.activeSite && !state.activeSheet) {
    els.siteMeta.hidden = true;
    return;
  }
  els.siteMeta.hidden = false;
  els.metaCoords.textContent = state.activeSite
    ? `${state.activeSite.lat.toFixed(6)}, ${state.activeSite.lon.toFixed(6)}`
    : "—";
  els.metaJurisdiction.textContent = state.activeJurisdiction?.name || "—";
  els.metaSheet.textContent = state.activeSheet
    ? `${state.activeLayer?.label ? `${state.activeLayer.label} — ` : ""}${state.activeSheet.sheet_id} (source p.${state.activeSheet.source_page})`
    : "—";
  els.metaUv.textContent = state.activePin
    ? `u=${state.activePin.u.toFixed(4)}, v=${state.activePin.v.toFixed(4)}`
    : "Browse mode";
}

function renderLayerSwitcher() {
  els.layerSwitcher.innerHTML = "";
  const jData = state.browseJurisdictionData || state.activeJurisdiction;
  const layers = getJurisdictionLayers(jData);
  if (layers.length <= 1) {
    els.layerSwitcher.hidden = true;
    return;
  }
  const currentLayerId = state.browseLayerId || state.activeLayer?.id || layers[0].id;
  els.layerSwitcher.hidden = false;
  for (const layer of layers) {
    const btn = document.createElement("button");
    btn.type = "button";
    const isActive = currentLayerId === layer.id;
    btn.className = `layer-tab${isActive ? " active" : ""}`;
    btn.setAttribute("role", "tab");
    btn.setAttribute("aria-selected", isActive ? "true" : "false");
    btn.textContent = layer.label;
    btn.addEventListener("click", () => switchActiveLayer(layer.id));
    els.layerSwitcher.appendChild(btn);
  }
}

async function switchActiveLayer(layerId) {
  const jData = state.activeJurisdiction || state.browseJurisdictionData;
  if (!jData) return;
  const targetLayer = resolveJurisdictionLayer(jData, layerId);
  if (!targetLayer) return;

  state.browseLayerId = targetLayer.id;

  if (state.activeSite && state.activeProjected && state.activeJurisdiction) {
    if (targetLayer.id === state.activeLayer?.id) return;
    const { hits } = matchSheetsInLayer(
      targetLayer,
      state.activeSite.lon,
      state.activeSite.lat,
      state.activeProjected.easting,
      state.activeProjected.northing
    );
    if (hits.length === 0) {
      setStatus(
        `Coordinates (${state.activeSite.lat.toFixed(5)}, ${state.activeSite.lon.toFixed(5)}) fall outside ${targetLayer.label}.`,
        "warn"
      );
      return;
    }
    state.matchedSheets = hits;
    const selected = hits[0];
    updateUrl(
      {
        lat: state.activeSite.lat,
        lon: state.activeSite.lon,
        q: state.activeSite.isAddress ? state.activeSite.label : "",
        jurisdiction: state.activeJurisdiction.jurisdiction_id,
        layer: targetLayer.id,
      },
      false
    );
    setStatus("");
    await renderTile(state.activeJurisdiction, targetLayer, selected.sheet, { u: selected.u, v: selected.v });
    renderSheetPills();
    return;
  }

  // If a sheet is already open in manual browse mode, switch directly to the new layer's first sheet
  if (state.activeSheet && state.activeJurisdiction) {
    if (targetLayer.id === state.activeLayer?.id) return;
    const firstSheet = targetLayer.sheets[0];
    if (!firstSheet) return;
    state.matchedSheets = [];
    updateUrl({
      jurisdiction: state.activeJurisdiction.jurisdiction_id,
      layer: targetLayer.id,
      sheet: firstSheet.sheet_id,
    });
    setStatus(
      `Viewing ${state.activeJurisdiction.name} — ${targetLayer.label} (${firstSheet.sheet_id}, manual browse mode).`,
      "idle"
    );
    await renderTile(state.activeJurisdiction, targetLayer, firstSheet, null);
    renderSheetPills();
    return;
  }

  // Landing state (no sheet loaded yet): switch active toggle and update the Browse Map Tiles dropdown
  await populateBrowseSheets(jData.jurisdiction_id, targetLayer.id);
}

function renderSheetPills() {
  if (state.matchedSheets.length <= 1) {
    els.matchesPanel.hidden = true;
    els.sheetPills.innerHTML = "";
    return;
  }
  els.matchesPanel.hidden = false;
  els.sheetPills.innerHTML = "";
  for (const item of state.matchedSheets) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `sheet-pill${state.activeSheet?.sheet_id === item.sheet.sheet_id ? " active" : ""}`;
    btn.textContent = `${item.sheet.sheet_id} (p.${item.sheet.source_page})`;
    btn.addEventListener("click", async () => {
      updateUrl(
        {
          lat: state.activeSite?.lat,
          lon: state.activeSite?.lon,
          q: state.activeSite?.isAddress ? state.activeSite.label : "",
          jurisdiction: state.activeJurisdiction?.jurisdiction_id,
          layer: state.activeLayer?.id,
          sheet: item.sheet.sheet_id,
        },
        true
      );
      await renderTile(state.activeJurisdiction, state.activeLayer, item.sheet, { u: item.u, v: item.v });
      renderSheetPills();
    });
    els.sheetPills.appendChild(btn);
  }
}

// ---------------- PDF Rendering & Pan/Zoom ----------------

async function fetchTileBytes(layer, sheet) {
  const url = `${layer.tile_base_url}${sheet.tile_file}`;
  if (state.tileBytesCache.has(url)) {
    return state.tileBytesCache.get(url);
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch tile PDF ${url} (HTTP ${resp.status})`);
  const buf = new Uint8Array(await resp.arrayBuffer());
  state.tileBytesCache.set(url, buf);
  return buf;
}

function drawOverlayCrosshair(pin) {
  const canvas = els.overlayCanvas;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!pin) return;

  const spec = state.exhibitSpec?.crosshair || {
    color_hex: "#DC2626",
    outer_ring_radius_pt: 14,
    inner_dot_radius_pt: 2.5,
    arm_length_pt: 22,
    stroke_width_pt: 1.75,
    halo_extra_width_pt: 1.5,
  };

  const cx = pin.u * canvas.width;
  const cy = pin.v * canvas.height;
  const scale = BASE_PDF_SCALE * (window.devicePixelRatio || 1);
  const ringR = spec.outer_ring_radius_pt * scale;
  const dotR = spec.inner_dot_radius_pt * scale;
  const arm = spec.arm_length_pt * scale;
  const strokeW = spec.stroke_width_pt * scale;
  const haloW = (spec.stroke_width_pt + spec.halo_extra_width_pt) * scale;

  const drawShape = (color, width) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.arc(cx, cy, ringR, 0, Math.PI * 2);
    ctx.moveTo(cx - arm, cy);
    ctx.lineTo(cx + arm, cy);
    ctx.moveTo(cx, cy - arm);
    ctx.lineTo(cx, cy + arm);
    ctx.stroke();
  };

  drawShape("#FFFFFF", haloW);
  drawShape(spec.color_hex, strokeW);

  ctx.fillStyle = spec.color_hex;
  ctx.beginPath();
  ctx.arc(cx, cy, dotR, 0, Math.PI * 2);
  ctx.fill();
}

function applyTransform() {
  const { zoom, tx, ty } = state.view;
  els.canvasStage.style.transform = `translate(${tx}px, ${ty}px) scale(${zoom})`;
  els.zoomReadout.textContent = `${Math.round(zoom * 100)}%`;
}

function fitToViewport() {
  const vp = els.viewerViewport.getBoundingClientRect();
  const w = els.pdfCanvas.clientWidth;
  const h = els.pdfCanvas.clientHeight;
  if (!w || !h) return;
  const pad = 24;
  const zoom = Math.min((vp.width - pad * 2) / w, (vp.height - pad * 2) / h, 1.5);
  state.view.zoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, zoom));
  state.view.tx = (vp.width - w * state.view.zoom) / 2;
  state.view.ty = (vp.height - h * state.view.zoom) / 2;
  applyTransform();
}

function centerOnPin(targetZoom = 2.4) {
  if (!state.activePin) {
    fitToViewport();
    return;
  }
  const vp = els.viewerViewport.getBoundingClientRect();
  const w = els.pdfCanvas.clientWidth;
  const h = els.pdfCanvas.clientHeight;
  const pinX = state.activePin.u * w;
  const pinY = state.activePin.v * h;
  const z = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, targetZoom));
  state.view.zoom = z;
  state.view.tx = vp.width / 2 - pinX * z;
  state.view.ty = vp.height / 2 - pinY * z;
  applyTransform();
}

async function renderTile(sheetsData, layer, sheet, pin = null) {
  setLoading(true, `Loading ${sheet.tile_file}...`);
  try {
    const rawBytes = await fetchTileBytes(layer, sheet);
    // Pass a copy because PDF.js transfers the buffer to its worker
    const pdfDoc = await pdfjsLib.getDocument({ data: rawBytes.slice() }).promise;
    const page = await pdfDoc.getPage(1);

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssViewport = page.getViewport({ scale: BASE_PDF_SCALE });
    const renderViewport = page.getViewport({ scale: BASE_PDF_SCALE * dpr });

    els.pdfCanvas.width = Math.floor(renderViewport.width);
    els.pdfCanvas.height = Math.floor(renderViewport.height);
    els.pdfCanvas.style.width = `${Math.floor(cssViewport.width)}px`;
    els.pdfCanvas.style.height = `${Math.floor(cssViewport.height)}px`;

    els.overlayCanvas.width = els.pdfCanvas.width;
    els.overlayCanvas.height = els.pdfCanvas.height;
    els.overlayCanvas.style.width = els.pdfCanvas.style.width;
    els.overlayCanvas.style.height = els.pdfCanvas.style.height;

    const ctx = els.pdfCanvas.getContext("2d");
    await page.render({ canvasContext: ctx, viewport: renderViewport }).promise;

    state.activeJurisdiction = sheetsData;
    state.activeLayer = layer;
    state.activeSheet = sheet;
    state.activePin = pin;

    drawOverlayCrosshair(pin);

    els.emptyState.hidden = true;
    els.canvasStage.hidden = false;
    renderLayerSwitcher();
    updateSidebarMeta();

    // Keep Browse Tiles tab and toolbar layer switcher synced
    if (els.browseJurisdiction.querySelector(`option[value="${CSS.escape(sheetsData.jurisdiction_id)}"]`)) {
      els.browseJurisdiction.value = sheetsData.jurisdiction_id;
    }
    await populateBrowseSheets(sheetsData.jurisdiction_id, layer.id, sheet.sheet_id);

    fitToViewport();
  } finally {
    setLoading(false);
  }
}

// ---------------- Permit Exhibit Exports (pdf-lib PDF + PNG) ----------------

function sanitizePdfText(text) {
  return String(text ?? "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[\u02BB\u02BC\u2018\u2019\u2032]/g, "'")
    .replace(/[\u201C\u201D]/g, '"')
    .replace(/[\u2013\u2014]/g, "-")
    .replace(/[^\x20-\x7E]/g, "");
}

function stampExhibitPage(page, { fontBold, fontReg, rgb, jurisdiction, layer, sheet, pin, site, criteria, dateStr }) {
  const { width, height } = page.getSize();
  const spec = state.exhibitSpec;
  const ch = spec.crosshair;
  const pinColor = rgb(...ch.color_rgb);
  const haloColor = rgb(...ch.halo_color_rgb);

  // Draw crosshair at (u * width, (1 - v) * height) — PDF uses bottom-left origin
  if (pin) {
    const px = pin.u * width;
    const py = (1 - pin.v) * height;
    const haloWidth = ch.stroke_width_pt + ch.halo_extra_width_pt;

    // White halo for legibility over dark contour/hillshade lines
    page.drawCircle({ x: px, y: py, size: ch.outer_ring_radius_pt, borderColor: haloColor, borderWidth: haloWidth });
    page.drawLine({ start: { x: px - ch.arm_length_pt, y: py }, end: { x: px + ch.arm_length_pt, y: py }, color: haloColor, thickness: haloWidth });
    page.drawLine({ start: { x: px, y: py - ch.arm_length_pt }, end: { x: px, y: py + ch.arm_length_pt }, color: haloColor, thickness: haloWidth });

    // Red crosshair + center dot
    page.drawCircle({ x: px, y: py, size: ch.outer_ring_radius_pt, borderColor: pinColor, borderWidth: ch.stroke_width_pt });
    page.drawLine({ start: { x: px - ch.arm_length_pt, y: py }, end: { x: px + ch.arm_length_pt, y: py }, color: pinColor, thickness: ch.stroke_width_pt });
    page.drawLine({ start: { x: px, y: py - ch.arm_length_pt }, end: { x: px, y: py + ch.arm_length_pt }, color: pinColor, thickness: ch.stroke_width_pt });
    page.drawCircle({ x: px, y: py, size: ch.inner_dot_radius_pt, color: pinColor });
  }

  if (!SHOW_PDF_CALLOUT) return;

  // Draw permit submittal callout box inside top-left of map neatline
  const co = spec.callout;
  const nl = sheet.neatline_norm || { u_min: 0.04, v_min: 0.06 };
  const boxX = nl.u_min * width + co.margin_pt;
  const layerTitle = (layer.label || "WIND CRITERIA").toUpperCase();
  const lines = [
    `PERMIT EXHIBIT - ${layerTitle} (${sheet.sheet_id})`,
    site?.label ? `Site: ${site.label}` : "Site: Manual Sheet View",
    site
      ? `Coords: ${site.lat.toFixed(6)}, ${site.lon.toFixed(6)} (WGS84)`
      : "Coords: N/A",
    ...criteria.map((c) => {
      const prefix = c.shortLabel || c.id.replace(/_/g, " ").toUpperCase();
      return `${prefix}: ${c.pdfDisplay || c.display} (verify on map)`;
    }),
    `Source: ${jurisdiction.name} (p.${sheet.source_page})`,
    `Generated: ${dateStr}`,
  ].map(sanitizePdfText);

  const boxH = co.padding_pt * 2 + lines.length * co.line_height_pt;
  const boxW = co.max_width_pt;
  const topExtra = layer.id === "exposure" ? 36 : 0;
  const boxTopY = (1 - nl.v_min) * height - co.margin_pt - topExtra;
  const boxY = boxTopY - boxH;

  page.drawRectangle({
    x: boxX,
    y: boxY,
    width: boxW,
    height: boxH,
    color: rgb(...co.background_rgb),
    opacity: co.background_opacity,
    borderColor: rgb(...co.border_rgb),
    borderWidth: co.border_width_pt,
  });

  lines.forEach((line, idx) => {
    const isTitle = idx === 0;
    const truncated = line.length > 52 ? `${line.slice(0, 49)}...` : line;
    page.drawText(truncated, {
      x: boxX + co.padding_pt,
      y: boxTopY - co.padding_pt - (idx + 1) * co.line_height_pt + 2,
      size: isTitle ? co.title_font_size_pt : co.body_font_size_pt,
      font: isTitle ? fontBold : fontReg,
      color: isTitle ? pinColor : rgb(0.08, 0.1, 0.14),
    });
  });
}

async function exportPermitPdf() {
  if (!state.activeJurisdiction || !state.activeLayer || !state.activeSheet) return;
  setLoading(true, "Generating vector permit exhibit PDF...");
  try {
    if (!window.PDFLib) {
      throw new Error("PDF export library (pdf-lib) failed to load.");
    }
    const { PDFDocument, StandardFonts, rgb } = window.PDFLib;
    const rawBytes = await fetchTileBytes(state.activeLayer, state.activeSheet);
    const pdfDoc = await PDFDocument.load(rawBytes, { ignoreEncryption: true });
    const page = pdfDoc.getPages()[0];
    const fontBold = await pdfDoc.embedFont(StandardFonts.HelveticaBold);
    const fontReg = await pdfDoc.embedFont(StandardFonts.Helvetica);

    stampExhibitPage(page, {
      fontBold,
      fontReg,
      rgb,
      jurisdiction: state.activeJurisdiction,
      layer: state.activeLayer,
      sheet: state.activeSheet,
      pin: state.activePin,
      site: state.activeSite,
      criteria: state.activeCriteria,
      dateStr: new Date().toISOString().slice(0, 10),
    });

    const outBytes = await pdfDoc.save();
    const slug = state.activeJurisdiction.jurisdiction_id.replace(/\//g, "_");
    const layerSlug = state.activeLayer.id || "wind";
    downloadBlob(
      new Blob([outBytes], { type: "application/pdf" }),
      `${slug}_${state.activeSheet.sheet_id}_${layerSlug}_exhibit.pdf`
    );
  } catch (err) {
    console.error("Permit PDF export failed:", err);
    setStatus(`Permit PDF export failed: ${err?.message || err}`, "error");
  } finally {
    setLoading(false);
  }
}

async function exportAllMapsPdf() {
  if (!state.activeJurisdiction || !state.activeSite || !state.activeProjected) return;
  const layers = getJurisdictionLayers(state.activeJurisdiction);
  if (layers.length === 0) return;

  setLoading(true, `Generating ${layers.length}-map permit packet PDF...`);
  try {
    if (!window.PDFLib) {
      throw new Error("PDF export library (pdf-lib) failed to load.");
    }
    const { PDFDocument, StandardFonts, rgb } = window.PDFLib;
    const mergedDoc = await PDFDocument.create();
    const fontBold = await mergedDoc.embedFont(StandardFonts.HelveticaBold);
    const fontReg = await mergedDoc.embedFont(StandardFonts.Helvetica);
    const dateStr = new Date().toISOString().slice(0, 10);

    let addedPages = 0;
    for (const layer of layers) {
      const { hits } = matchSheetsInLayer(
        layer,
        state.activeSite.lon,
        state.activeSite.lat,
        state.activeProjected.easting,
        state.activeProjected.northing
      );
      if (hits.length === 0) continue;

      // Preserve user's chosen overlapping tile if this layer is currently active
      const chosen =
        (layer.id === state.activeLayer?.id &&
          state.activeSheet &&
          hits.find((h) => h.sheet.sheet_id === state.activeSheet.sheet_id)) ||
        hits[0];

      setLoading(true, `Adding ${layer.label} (${chosen.sheet.sheet_id})...`);
      const rawBytes = await fetchTileBytes(layer, chosen.sheet);
      const srcDoc = await PDFDocument.load(rawBytes, { ignoreEncryption: true });
      const [copiedPage] = await mergedDoc.copyPages(srcDoc, [0]);
      mergedDoc.addPage(copiedPage);

      stampExhibitPage(copiedPage, {
        fontBold,
        fontReg,
        rgb,
        jurisdiction: state.activeJurisdiction,
        layer,
        sheet: chosen.sheet,
        pin: { u: chosen.u, v: chosen.v },
        site: state.activeSite,
        criteria: state.activeCriteria,
        dateStr,
      });
      addedPages += 1;
    }

    if (addedPages === 0) {
      throw new Error("No calibrated map sheets matched this coordinate.");
    }

    const outBytes = await mergedDoc.save();
    const slug = state.activeJurisdiction.jurisdiction_id.replace(/\//g, "_");
    downloadBlob(
      new Blob([outBytes], { type: "application/pdf" }),
      `${slug}_all_maps_exhibit.pdf`
    );
  } catch (err) {
    console.error("All-maps PDF export failed:", err);
    setStatus(`All-maps PDF export failed: ${err?.message || err}`, "error");
  } finally {
    setLoading(false);
  }
}

function exportZoomedPng() {
  if (!state.activeSheet) return;
  const vp = els.viewerViewport.getBoundingClientRect();
  const out = document.createElement("canvas");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  out.width = Math.floor(vp.width * dpr);
  out.height = Math.floor(vp.height * dpr);

  const ctx = out.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, out.width, out.height);

  const cssW = els.pdfCanvas.clientWidth;
  const cssH = els.pdfCanvas.clientHeight;
  const { zoom, tx, ty } = state.view;
  const drawX = tx * dpr;
  const drawY = ty * dpr;
  const drawW = cssW * zoom * dpr;
  const drawH = cssH * zoom * dpr;

  ctx.drawImage(els.pdfCanvas, drawX, drawY, drawW, drawH);
  ctx.drawImage(els.overlayCanvas, drawX, drawY, drawW, drawH);

  out.toBlob((blob) => {
    if (!blob) return;
    const slug = state.activeJurisdiction.jurisdiction_id.replace(/\//g, "_");
    const layerSlug = state.activeLayer?.id || "wind";
    downloadBlob(blob, `${slug}_${state.activeSheet.sheet_id}_${layerSlug}_snapshot.png`);
  }, "image/png");
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------------- Core Lookup Pipeline ----------------

async function locateCoordinates({
  lat,
  lon,
  label,
  isAddress = false,
  preserveInput = false,
  preferredJurisdiction = "auto",
  preferredLayer = "",
  preferredSheet = "",
}) {
  state.activeSite = {
    lat,
    lon,
    label: label || `${lat.toFixed(6)}, ${lon.toFixed(6)}`,
    isAddress: Boolean(isAddress),
  };
  state.activeProjected = null;
  state.matchedSheets = [];
  if (!preserveInput) {
    els.queryInput.value = label || `${lat.toFixed(6)}, ${lon.toFixed(6)}`;
  }

  const candidates = state.indexData.jurisdictions.filter((j) => {
    if (preferredJurisdiction && preferredJurisdiction !== "auto") {
      return j.id === preferredJurisdiction;
    }
    if (!j.bbox_wgs84) return true; // Check uncalibrated/unbounded jurisdictions too
    const [minLon, minLat, maxLon, maxLat] = j.bbox_wgs84;
    return lon >= minLon && lon <= maxLon && lat >= minLat && lat <= maxLat;
  });

  if (candidates.length === 0) {
    state.activeJurisdiction = null;
    state.activeLayer = null;
    state.activeSheet = null;
    state.activePin = null;
    state.activeCriteria = [];
    renderLayerSwitcher();
    renderCriteriaResults();
    updateSidebarMeta();
    renderSheetPills();
    setStatus(
      `Coordinates (${lat.toFixed(5)}, ${lon.toFixed(5)}) fall outside all currently supported jurisdictions.`,
      "warn"
    );
    return;
  }

  let matchedJurisdiction = null;
  let matchedLayer = null;
  let matchedProjected = null;
  let matches = [];
  let anyCalibrated = false;

  for (const jMeta of candidates) {
    const sheetsData = await loadJurisdictionSheets(jMeta.id);
    const targetLayer = resolveJurisdictionLayer(sheetsData, preferredLayer);
    const primaryLayer = resolveJurisdictionLayer(sheetsData, "");
    const { easting, northing } = projectToJurisdiction(lon, lat, sheetsData);

    let { hits, calibratedCount } = matchSheetsInLayer(targetLayer, lon, lat, easting, northing);
    if (calibratedCount > 0) anyCalibrated = true;

    let chosenLayer = targetLayer;
    if (hits.length === 0 && targetLayer !== primaryLayer) {
      const fallback = matchSheetsInLayer(primaryLayer, lon, lat, easting, northing);
      if (fallback.calibratedCount > 0) anyCalibrated = true;
      if (fallback.hits.length > 0) {
        hits = fallback.hits;
        chosenLayer = primaryLayer;
      }
    }

    if (hits.length > 0) {
      matchedJurisdiction = sheetsData;
      matchedLayer = chosenLayer;
      matchedProjected = { easting, northing };
      matches = hits;
      break;
    }
  }

  if (matches.length === 0) {
    state.activeJurisdiction = await loadJurisdictionSheets(candidates[0].id);
    state.activeLayer = resolveJurisdictionLayer(state.activeJurisdiction, preferredLayer);
    state.activeSheet = null;
    state.activePin = null;
    state.activeCriteria = [];
    renderLayerSwitcher();
    renderCriteriaResults();
    updateSidebarMeta();
    renderSheetPills();
    if (!anyCalibrated) {
      setStatus(
        `Resolved (${lat.toFixed(5)}, ${lon.toFixed(5)}), but map sheets for ${state.activeJurisdiction.name} are not available yet.`,
        "warn"
      );
    } else {
      setStatus(
        `Coordinates (${lat.toFixed(5)}, ${lon.toFixed(5)}) did not fall inside any map sheet for ${state.activeJurisdiction.name}.`,
        "warn"
      );
    }
    return;
  }

  state.activeJurisdiction = matchedJurisdiction;
  state.activeLayer = matchedLayer;
  state.activeProjected = matchedProjected;
  state.matchedSheets = matches;

  const selected =
    matches.find((m) => m.sheet.sheet_id.toUpperCase() === preferredSheet.toUpperCase()) || matches[0];

  setStatus("");

  const [criteria] = await Promise.all([
    resolveSiteCriteria(matchedJurisdiction, matchedProjected.easting, matchedProjected.northing),
    renderTile(matchedJurisdiction, matchedLayer, selected.sheet, { u: selected.u, v: selected.v }),
  ]);
  state.activeCriteria = criteria;
  renderCriteriaResults();
  renderSheetPills();
}

async function handleUrlState() {
  const parsed = readUrlParams();
  if (parsed.jurisdiction && els.jurisdictionSelect.querySelector(`option[value="${parsed.jurisdiction}"]`)) {
    els.jurisdictionSelect.value = parsed.jurisdiction;
  }

  if (parsed.hasCoords) {
    setAppMode("lookup");
    const isAddress = Boolean(parsed.q && !parseCoordinateInput(parsed.q));
    await locateCoordinates({
      lat: parsed.lat,
      lon: parsed.lon,
      label: parsed.q || `${parsed.lat.toFixed(6)}, ${parsed.lon.toFixed(6)}`,
      isAddress,
      preferredJurisdiction: parsed.jurisdiction,
      preferredLayer: parsed.layer,
      preferredSheet: parsed.sheet,
    });
    return;
  }

  // Optional direct browse link (?jurisdiction=us/hi/honolulu&layer=exposure&sheet=EXPOSURE)
  if (parsed.sheet || parsed.layer) {
    const jId =
      parsed.jurisdiction !== "auto"
        ? parsed.jurisdiction
        : state.indexData.jurisdictions[0]?.id;
    if (jId) {
      const sheetsData = await loadJurisdictionSheets(jId);
      const layer = resolveJurisdictionLayer(sheetsData, parsed.layer);
      const sheet = parsed.sheet
        ? layer?.sheets.find((s) => s.sheet_id.toUpperCase() === parsed.sheet.toUpperCase())
        : layer?.sheets[0];
      if (layer && sheet) {
        setAppMode("browse");
        state.activeSite = null;
        state.activeProjected = null;
        state.matchedSheets = [];
        state.activeCriteria = [];
        renderCriteriaResults();
        setStatus(
          `Viewing ${sheetsData.name} — ${layer.label} (${sheet.sheet_id}, manual browse mode).`,
          "idle"
        );
        await renderTile(sheetsData, layer, sheet, null);
        renderSheetPills();
        return;
      }
    }
  }

  // Reset to landing state
  state.activeSite = null;
  state.activeProjected = null;
  state.matchedSheets = [];
  state.activeJurisdiction = null;
  state.activeLayer = null;
  state.activeSheet = null;
  state.activePin = null;
  state.activeCriteria = [];
  renderLayerSwitcher();
  renderCriteriaResults();
  els.queryInput.value = "";
  els.emptyState.hidden = false;
  els.canvasStage.hidden = true;
  updateSidebarMeta();
  renderSheetPills();
  setStatus("Paste lat, lon coordinates or enter a street address — or open a link with ?lat=...&lon=...", "idle");
}

// ---------------- Event Wiring ----------------

async function onSearchSubmit(event) {
  event.preventDefault();
  const raw = els.queryInput.value.trim();
  if (!raw) return;

  const selectedJurisdiction = els.jurisdictionSelect.value;
  const activeLayerId = state.activeLayer?.id || state.browseLayerId || "";
  const coords = parseCoordinateInput(raw);

  try {
    els.searchBtn.disabled = true;
    let lat;
    let lon;
    let label = "";
    let isAddress = false;

    if (coords) {
      lat = coords.lat;
      lon = coords.lon;
    } else {
      setStatus(`Geocoding "${raw}"...`, "idle");
      const jMeta = state.indexData.jurisdictions.find((j) => j.id === selectedJurisdiction);
      const fallbackBias = state.indexData.jurisdictions[0]?.geocoder_bias || null;
      const geo = await geocodeAddress(raw, jMeta?.geocoder_bias || fallbackBias);
      lat = geo.lat;
      lon = geo.lon;
      label = geo.label;
      isAddress = true;
    }

    // Route URL to canonical ?lat=...&lon=... (preserving active layer if switched to e.g. exposure)
    updateUrl({
      lat,
      lon,
      q: isAddress ? label : "",
      jurisdiction: selectedJurisdiction,
      layer: activeLayerId,
    });

    await locateCoordinates({
      lat,
      lon,
      label,
      isAddress,
      preserveInput: true,
      preferredJurisdiction: selectedJurisdiction,
      preferredLayer: activeLayerId,
    });
  } catch (err) {
    setStatus(err.message || String(err), "error");
  } finally {
    els.searchBtn.disabled = false;
  }
}

async function onViewRandom() {
  if (!state.sampleLocations.length) return;
  const selectedJurisdiction = els.jurisdictionSelect.value;
  let pool =
    selectedJurisdiction && selectedJurisdiction !== "auto"
      ? state.sampleLocations.filter((loc) => loc.jurisdiction === selectedJurisdiction)
      : state.sampleLocations;
  if (pool.length === 0) pool = state.sampleLocations;

  const filtered =
    pool.length > 1
      ? pool.filter((loc) => `${loc.lat},${loc.lon}` !== state.lastRandomKey)
      : pool;
  const pick = filtered[Math.floor(Math.random() * filtered.length)];
  state.lastRandomKey = `${pick.lat},${pick.lon}`;

  const activeLayerId = state.activeLayer?.id || state.browseLayerId || "";
  els.queryInput.value = `${pick.lat.toFixed(6)}, ${pick.lon.toFixed(6)}`;

  try {
    els.searchBtn.disabled = true;
    els.randomBtn.disabled = true;
    updateUrl({
      lat: pick.lat,
      lon: pick.lon,
      jurisdiction: selectedJurisdiction,
      layer: activeLayerId,
    });
    await locateCoordinates({
      lat: pick.lat,
      lon: pick.lon,
      label: pick.name || "",
      isAddress: false,
      preserveInput: true,
      preferredJurisdiction: selectedJurisdiction,
      preferredLayer: activeLayerId,
    });
  } catch (err) {
    setStatus(err.message || String(err), "error");
  } finally {
    els.searchBtn.disabled = false;
    els.randomBtn.disabled = state.sampleLocations.length === 0;
  }
}

async function openBrowseSheet(jurisdictionId, layerId, sheetId) {
  const sheetsData = await loadJurisdictionSheets(jurisdictionId);
  const layer = resolveJurisdictionLayer(sheetsData, layerId);
  const sheet = layer?.sheets.find((s) => s.sheet_id === sheetId);
  if (!layer || !sheet) return;
  state.activeSite = null;
  state.activeProjected = null;
  state.matchedSheets = [];
  state.activeCriteria = [];
  renderCriteriaResults();
  updateUrl({ jurisdiction: jurisdictionId, layer: layer.id, sheet: sheetId });
  setStatus(
    `Viewing ${sheetsData.name} — ${layer.label} (${sheet.sheet_id}, manual browse mode).`,
    "idle"
  );
  await renderTile(sheetsData, layer, sheet, null);
  renderSheetPills();
}

async function populateBrowseSheets(jurisdictionId, preferredLayerId = "", preferredSheetId = "") {
  const sheetsData = await loadJurisdictionSheets(jurisdictionId);
  state.browseJurisdictionData = sheetsData;
  const layers = getJurisdictionLayers(sheetsData);
  const layer = resolveJurisdictionLayer(
    sheetsData,
    preferredLayerId || state.activeLayer?.id || state.browseLayerId
  );
  state.browseLayerId = layer?.id || "";

  // Populate layer dropdown inside Browse Tiles tab
  els.browseLayerSelect.innerHTML = "";
  for (const lyr of layers) {
    const opt = document.createElement("option");
    opt.value = lyr.id;
    opt.textContent = lyr.label;
    els.browseLayerSelect.appendChild(opt);
  }
  if (layer) {
    els.browseLayerSelect.value = layer.id;
  }

  // Populate sheet tile dropdown for the active layer
  els.browseSheet.innerHTML = "";
  const sheets = layer?.sheets || [];
  const activeSheetId = preferredSheetId || (state.activeLayer?.id === layer?.id ? state.activeSheet?.sheet_id : "");
  for (const sheet of sheets) {
    const opt = document.createElement("option");
    opt.value = sheet.sheet_id;
    opt.textContent = sheets.length === 1 ? sheet.label : `${sheet.sheet_id} (p.${sheet.source_page})`;
    els.browseSheet.appendChild(opt);
  }
  if (activeSheetId && els.browseSheet.querySelector(`option[value="${CSS.escape(activeSheetId)}"]`)) {
    els.browseSheet.value = activeSheetId;
  }

  renderLayerSwitcher();
}

function wirePanAndZoom() {
  els.viewerViewport.addEventListener(
    "wheel",
    (e) => {
      if (els.canvasStage.hidden) return;
      e.preventDefault();
      const vp = els.viewerViewport.getBoundingClientRect();
      const mouseX = e.clientX - vp.left;
      const mouseY = e.clientY - vp.top;
      const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      const nextZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, state.view.zoom * factor));
      const ratio = nextZoom / state.view.zoom;

      state.view.tx = mouseX - (mouseX - state.view.tx) * ratio;
      state.view.ty = mouseY - (mouseY - state.view.ty) * ratio;
      state.view.zoom = nextZoom;
      applyTransform();
    },
    { passive: false }
  );

  els.viewerViewport.addEventListener("pointerdown", (e) => {
    if (els.canvasStage.hidden || e.button !== 0) return;
    state.dragging = true;
    state.dragStart = { x: e.clientX, y: e.clientY, tx: state.view.tx, ty: state.view.ty };
    els.viewerViewport.classList.add("dragging");
    els.viewerViewport.setPointerCapture(e.pointerId);
  });

  els.viewerViewport.addEventListener("pointermove", (e) => {
    if (!state.dragging) return;
    state.view.tx = state.dragStart.tx + (e.clientX - state.dragStart.x);
    state.view.ty = state.dragStart.ty + (e.clientY - state.dragStart.y);
    applyTransform();
  });

  const endDrag = () => {
    state.dragging = false;
    els.viewerViewport.classList.remove("dragging");
  };
  els.viewerViewport.addEventListener("pointerup", endDrag);
  els.viewerViewport.addEventListener("pointercancel", endDrag);

  els.zoomInBtn.addEventListener("click", () => {
    const vp = els.viewerViewport.getBoundingClientRect();
    const nextZoom = Math.min(MAX_ZOOM, state.view.zoom * 1.25);
    const ratio = nextZoom / state.view.zoom;
    state.view.tx = vp.width / 2 - (vp.width / 2 - state.view.tx) * ratio;
    state.view.ty = vp.height / 2 - (vp.height / 2 - state.view.ty) * ratio;
    state.view.zoom = nextZoom;
    applyTransform();
  });

  els.zoomOutBtn.addEventListener("click", () => {
    const vp = els.viewerViewport.getBoundingClientRect();
    const nextZoom = Math.max(MIN_ZOOM, state.view.zoom / 1.25);
    const ratio = nextZoom / state.view.zoom;
    state.view.tx = vp.width / 2 - (vp.width / 2 - state.view.tx) * ratio;
    state.view.ty = vp.height / 2 - (vp.height / 2 - state.view.ty) * ratio;
    state.view.zoom = nextZoom;
    applyTransform();
  });

  els.fitBtn.addEventListener("click", fitToViewport);
  els.centerPinBtn.addEventListener("click", () => centerOnPin(2.4));
}

// ---------------- Bootstrap ----------------

async function init() {
  try {
    const [indexData, exhibitSpec, samplesData] = await Promise.all([
      fetchJson("data/index.json"),
      fetchJson("data/exhibit_spec.json"),
      fetchJson("data/sample_locations.json").catch(() => ({ locations: [] })),
    ]);
    state.indexData = indexData;
    state.exhibitSpec = exhibitSpec;
    state.sampleLocations = Array.isArray(samplesData?.locations) ? samplesData.locations : [];
    els.randomBtn.disabled = state.sampleLocations.length === 0;

    for (const j of indexData.jurisdictions) {
      const opt1 = document.createElement("option");
      opt1.value = j.id;
      opt1.textContent = `${j.state_name} — ${j.name}`;
      els.jurisdictionSelect.appendChild(opt1);

      const opt2 = opt1.cloneNode(true);
      els.browseJurisdiction.appendChild(opt2);
    }

    if (indexData.jurisdictions.length > 0) {
      await populateBrowseSheets(indexData.jurisdictions[0].id);
    }

    els.tabLookup.addEventListener("click", () => setAppMode("lookup"));
    els.tabBrowse.addEventListener("click", () => setAppMode("browse"));

    els.jurisdictionSelect.addEventListener("change", () => {
      const val = els.jurisdictionSelect.value;
      if (val && val !== "auto") {
        els.browseJurisdiction.value = val;
        populateBrowseSheets(val, state.browseLayerId);
      }
    });

    els.browseJurisdiction.addEventListener("change", () =>
      populateBrowseSheets(els.browseJurisdiction.value, "")
    );

    els.browseLayerSelect.addEventListener("change", () =>
      switchActiveLayer(els.browseLayerSelect.value)
    );

    const openSelectedBrowseTile = () => {
      const jId = els.browseJurisdiction.value;
      const layerId = els.browseLayerSelect.value || state.browseLayerId;
      const sheetId = els.browseSheet.value;
      if (!jId || !sheetId) return;
      openBrowseSheet(jId, layerId, sheetId);
    };
    els.browseSheet.addEventListener("change", openSelectedBrowseTile);
    els.browseOpenBtn.addEventListener("click", openSelectedBrowseTile);

    els.exportMenuBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      setExportMenuOpen(els.exportMenu.hidden);
    });
    document.addEventListener("click", (event) => {
      if (!els.exportMenu.hidden && !els.exportDropdown.contains(event.target)) {
        setExportMenuOpen(false);
      }
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !els.exportMenu.hidden) {
        setExportMenuOpen(false);
      }
    });

    els.searchForm.addEventListener("submit", onSearchSubmit);
    els.randomBtn.addEventListener("click", onViewRandom);
    els.downloadPdfBtn.addEventListener("click", () => {
      setExportMenuOpen(false);
      exportPermitPdf();
    });
    els.downloadAllPdfBtn.addEventListener("click", () => {
      setExportMenuOpen(false);
      exportAllMapsPdf();
    });
    els.downloadPngBtn.addEventListener("click", () => {
      setExportMenuOpen(false);
      exportZoomedPng();
    });
    els.copyLinkBtn.addEventListener("click", async () => {
      await navigator.clipboard.writeText(window.location.href);
      const orig = els.copyLinkBtn.textContent;
      els.copyLinkBtn.textContent = "Copied!";
      setTimeout(() => {
        els.copyLinkBtn.textContent = orig;
        setExportMenuOpen(false);
      }, 1200);
    });

    wirePanAndZoom();
    window.addEventListener("popstate", handleUrlState);
    await handleUrlState();
  } catch (err) {
    setStatus(`Initialization failed: ${err.message}`, "error");
  }
}

init();
