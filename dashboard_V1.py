"""
Florida Population by Elevation — Streamlit Dashboard
Author: Bellah Harandi
Date: July-September 2026

Run: python -m streamlit run dashboard.py
"""

# ── PROJ database fix ──────────────────────────────────────────────────────────
# PostgreSQL/PostGIS ships its own PROJ database which can override rasterio's,
# causing CRS transformation failures. Point PROJ to rasterio's own copy first,
# before any geopandas/rasterio imports.
import os as _os, sys as _sys, importlib.util as _ilu
_rasterio_spec = _ilu.find_spec("rasterio")
if _rasterio_spec is not None:
    _rasterio_proj = _os.path.join(
        _os.path.dirname(_rasterio_spec.origin), "proj_data"
    )
    if not _os.path.isdir(_rasterio_proj):
        # fallback: search common locations
        import glob as _glob
        _hits = _glob.glob(
            _os.path.join(_os.path.expanduser("~"), "**", "rasterio", "proj_data"),
            recursive=True,
        )
        if _hits:
            _rasterio_proj = _hits[0]
    if _os.path.isdir(_rasterio_proj):
        _os.environ["PROJ_DATA"] = _rasterio_proj
        _os.environ["PROJ_LIB"]  = _rasterio_proj
del _os, _sys, _ilu
# ──────────────────────────────────────────────────────────────────────────────

import streamlit as st
import pandas as pd
import geopandas as gpd
import plotly.express as px
import plotly.graph_objects as go
from shapely.geometry import shape

# Plotly renamed the token-free tile-map traces from *mapbox to *map starting
# around 5.24/6.0 (Scattermapbox still works but is deprecated). Resolve the
# trace class and layout key at import time so the app keeps working no matter
# which plotly release actually gets installed.
if hasattr(go, "Scattermapbox"):
    ScatterMapTrace = go.Scattermapbox
    _MAP_LAYOUT_KEY = "mapbox"
else:
    ScatterMapTrace = go.Scattermap
    _MAP_LAYOUT_KEY = "map"


def _map_layout(**kwargs):
    """Build the {'mapbox': {...}} / {'map': {...}} kwarg for fig.update_layout()."""
    return {_MAP_LAYOUT_KEY: kwargs}


# Same *mapbox → *map rename applies to Plotly Express's choropleth_mapbox.
if hasattr(px, "choropleth_mapbox"):
    _choropleth_map_fn = px.choropleth_mapbox
    _MAP_STYLE_KWARG = "mapbox_style"
else:
    _choropleth_map_fn = px.choropleth_map
    _MAP_STYLE_KWARG = "map_style"

# go.Choroplethmapbox was renamed to go.Choroplethmap in the same Plotly release
if hasattr(go, "Choroplethmapbox"):
    ChoroplethMapTrace = go.Choroplethmapbox
else:
    ChoroplethMapTrace = go.Choroplethmap
import numpy as np
import rasterio
from rasterio.mask import mask as rio_mask
from PIL import Image, ImageDraw
import json
import io
import base64
import os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Florida Population by Elevation",
    page_icon="🌊",
    layout="wide",
)

_BASE      = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(_BASE, "data", "population_by_elevation.parquet")
COUNTY_SHP = os.path.join(_BASE, "data", "shp", "counties", "tl_2010_12_county10.shp")
STATE_SHP  = os.path.join(_BASE, "data", "shp", "state",    "tl_2020_12_state.shp")
# ── DEM source ────────────────────────────────────────────────────────────────
# Default is the USGS 3DEP 1 arc-second (~30 m) seamless DEM; set
# FL_DEM_PRODUCT=13 for 1/3 arc-second (~10 m). Lookup order:
#   1. data/dem_florida_30m.tif — local mosaic from `python dem_3dep.py download`
#   2. data/dem_florida_30m.vrt — small VRT that streams the USGS tiles (COGs)
#   3. build that VRT on first run (needs internet; probes ~60 USGS tiles once)
#   4. the old 3 arc-second (~90 m) data/dem_florida_100m.tif, with a warning
# The coarse DEM is still used as DEM_COARSE_PATH to draw maps whose display
# pixels are coarser than 90 m anyway (e.g. statewide), which saves streaming
# hundreds of MB of 30 m data that would be averaged away.
import dem_3dep

DEM_PRODUCT     = os.environ.get("FL_DEM_PRODUCT", "1")
if DEM_PRODUCT not in dem_3dep.PRODUCTS:
    DEM_PRODUCT = "1"
DEM_COARSE_PATH = os.path.join(_BASE, "data", "dem_florida_100m.tif")
DEM_COARSE_RES_M = 90.0


@st.cache_resource(show_spinner="Connecting to the USGS 3DEP DEM …")
def _resolve_dem_source(product: str):
    """Return (path, label, nominal_res_m) for the finest available DEM."""
    label, res_m, _ = dem_3dep.PRODUCTS[product]
    local_tif = dem_3dep.default_path(product, ".tif")
    local_vrt = dem_3dep.default_path(product, ".vrt")
    if os.path.exists(local_tif):
        return local_tif, label, float(res_m)
    if os.path.exists(local_vrt):
        return local_vrt, label + " — streamed from USGS", float(res_m)
    try:
        return (dem_3dep.build_vrt(product, local_vrt),
                label + " — streamed from USGS", float(res_m))
    except Exception as _e:
        print(f"[DEM] could not reach USGS 3DEP ({_e}); falling back to 90 m DEM", flush=True)
    return DEM_COARSE_PATH, "3 arc-second DEM (~90 m) — USGS 3DEP unavailable", DEM_COARSE_RES_M


DEM_PATH, DEM_LABEL, DEM_RES_M = _resolve_dem_source(DEM_PRODUCT)
DEM_NODATA_SENTINEL = -1000.0   # dem_florida_100m.tif stores gaps as -999999 without a nodata tag
WATER_MASK_PATH   = os.path.join(_BASE, "data", "water_mask_nlcd2021_fl.tif")
HYDRO_CONNECT_PATH = os.path.join(_BASE, "data", "hydro_connect_threshold_m_V1.tif")
_wp_local     = os.path.join(_BASE, "data", "worldpop_wgs84")
WORLDPOP_DIR  = _wp_local if os.path.isdir(_wp_local) else r"E:\2026\Datasets\worldpop-data\wgs84"
_HAZARDS_LOCAL  = os.path.join(_BASE, "data", "Florida_Hazards_1996-2024.parquet")
_HAZARDS_GITHUB = "https://raw.githubusercontent.com/BHarandi/Florida-population-elevation/main/data/Florida_Hazards_1996-2024.parquet"
HAZARDS_PATH    = _HAZARDS_LOCAL if os.path.exists(_HAZARDS_LOCAL) else _HAZARDS_GITHUB

# ── Tide datums (NAVD88) + extreme sea level (ESL) return-level data ──────────
_TIDE_LOCAL  = os.path.join(_BASE, "data", "tide", "station_datums_navd88_all.csv")
_TIDE_GITHUB = "https://raw.githubusercontent.com/BHarandi/Florida-population-elevation/main/data/tide/station_datums_navd88_all.csv"
TIDE_DATUMS_PATH = _TIDE_LOCAL if os.path.exists(_TIDE_LOCAL) else _TIDE_GITHUB

_ESL_LOCAL  = os.path.join(_BASE, "data", "esl_return_levels_fl.parquet")
_ESL_GITHUB = "https://raw.githubusercontent.com/BHarandi/Florida-population-elevation/main/data/esl_return_levels_fl.parquet"
ESL_PATH    = _ESL_LOCAL if os.path.exists(_ESL_LOCAL) else _ESL_GITHUB

# ── Future Rainfall (Atlas 14 × Change Factors) ───────────────────────────────
_GITHUB_RAW      = "https://raw.githubusercontent.com/BHarandi/Florida-population-elevation/main/data"
_RAINFALL_FNAME  = "future_rainfall_20261008_144133.csv"
_RAINFALL_LOCAL  = os.path.join(_BASE, "data", _RAINFALL_FNAME)
_RAINFALL_GITHUB = f"{_GITHUB_RAW}/{_RAINFALL_FNAME}"
RAINFALL_PATH    = _RAINFALL_LOCAL if os.path.exists(_RAINFALL_LOCAL) else _RAINFALL_GITHUB

# FDEP Solid Waste Facilities (statewide, from services1.arcgis.com/9lDFdeC4JIBgML6L/
# .../FDEP_Solid_Waste_Facilities/FeatureServer/260 — see data/Solid Waste/ for how it
# was pulled). Points, one row per permitted/registered facility.
_WASTE_LOCAL  = os.path.join(_BASE, "data", "Solid Waste", "Solid_Waste_Facilities.parquet")
_WASTE_GITHUB = "https://raw.githubusercontent.com/BHarandi/Florida-population-elevation/main/data/Solid%20Waste/Solid_Waste_Facilities.parquet"
WASTE_PATH    = _WASTE_LOCAL if os.path.exists(_WASTE_LOCAL) else _WASTE_GITHUB

# ── Infrastructure data paths ──────────────────────────────────────────────────
# Primary source: GitHub raw URLs (public — works for everyone).
# Falls back to local copy in data/Transportation/ if present (faster for dev),
# then to F: drive Final Data folder.
_GITHUB_BASE = "https://raw.githubusercontent.com/BHarandi/Florida-population-elevation/main/data/Transportation"
_INFRA_LOCAL = os.path.join(_BASE, "data", "Transportation")
_FINAL_DATA  = r"F:\2026\Datasets\infrastracture\Final Data\Transportation"
_fin_local   = os.path.join(_BASE, "data", "Finance")
_fin_github  = "https://raw.githubusercontent.com/BHarandi/Florida-population-elevation/main/data/Finance"
FINANCE_DIR  = _fin_local if os.path.isdir(_fin_local) else _fin_github
FINANCE_FILES = [
    "F10_grsales_cy1011.xlsx", "F10_grsales_cy1213.xlsx",
    "F10_grsales_cy1415.xlsx", "F10_grsales_cy1617.xlsx",
    "F10_grsales_cy1819.xlsx", "F10_grsales_cy2021.xlsx",
    "F10_grsales_cy2223.xlsx", "F10_grsales_cy2425.xlsx",
]


def _resolve_layer_path(lcfg: dict) -> str:
    """Prefer local copy (fast), else GitHub raw URL (public access)."""
    local = lcfg.get("local", "")
    if local:
        p = os.path.join(_INFRA_LOCAL, local)
        if os.path.exists(p):
            return p
        f = os.path.join(_FINAL_DATA, local)
        if os.path.exists(f):
            return f
        return f"{_GITHUB_BASE}/{local}"
    return ""


INFRA_LAYERS = {
    "Roadways": {
        "local": "Roadways.geojson",
        "color": "#e377c2", "group": "Transportation",
        "is_line": True,
    },
    "Bridges": {
        "local": "Bridges.geojson",
        "color": "#ff7f0e", "group": "Transportation",
        "is_line": True,
    },
    "Bus Terminals": {
        "local": "Bus Terminals.geojson",
        "color": "#d62728", "group": "Transportation",
    },
    "Rail Facilities (Lines)": {
        "local": "Rail Facilities (PL).geojson",
        "color": "#7f7f7f", "group": "Transportation",
        "is_line": True,
    },
    "Rail Facilities (Points)": {
        "local": "Rail Facilities (PT).geojson",
        "color": "#595959", "group": "Transportation",
    },
    "Railway": {
        "local": "Railway.geojson",
        "color": "#2ca02c", "group": "Transportation",
        "is_line": True,
    },
    "Ports": {
        "local": "Ports.geojson",
        "color": "#8c564b", "group": "Transportation",
    },
    "Marinas": {
        "local": "Marinas.geojson",
        "color": "#9467bd", "group": "Transportation",
    },
    "Aviation (Airports)": {
        "local": "Airports.geojson",
        "color": "#1f77b4", "group": "Transportation",
    },
}

BAND_ORDER_M  = ["0-1 m",   "1-2 m",   "2-5 m",   "5-10 m",  "10-25 m", "25-50 m", "50+ m"]
BAND_ORDER_FT = ["0-3 ft",  "3-7 ft",  "7-16 ft", "16-33 ft","33-82 ft","82-164 ft","164+ ft"]

BAND_MAP_M_TO_FT = dict(zip(BAND_ORDER_M, BAND_ORDER_FT))
BAND_MAP_FT_TO_M = dict(zip(BAND_ORDER_FT, BAND_ORDER_M))

BAND_COLORS_M = {
    "0-1 m":   "#fee090", "1-2 m":   "#1a9850", "2-5 m":   "#66bd63",
    "5-10 m":  "#a6d96a", "10-25 m": "#d4aa4a", "25-50 m": "#a06020",
    "50+ m":   "#6b3a0f",
}
BAND_COLORS_FT = {
    "0-3 ft":   "#fee090", "3-7 ft":   "#1a9850", "7-16 ft":  "#66bd63",
    "16-33 ft": "#a6d96a", "33-82 ft": "#d4aa4a", "82-164 ft":"#a06020",
    "164+ ft":  "#6b3a0f",
}

MONTH_NAMES = {
    1: "January", 2: "February", 3: "March",    4: "April",
    5: "May",     6: "June",     7: "July",      8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}
MONTH_NUM = {v: k for k, v in MONTH_NAMES.items()}

# ESL return-level dataset (BAYEX-TG-EXT): 4 storm-tide construction methods,
# each with a central estimate + lower/upper bound, values in meters relative
# to local MSL (see build_tide_esl_data.py for how the source NetCDF was
# filtered to Florida and reshaped into esl_return_levels_fl.parquet).
ESL_METHODS = {
    "Convolution (tide × storm surge)": "conv",
    "MHW + storm surge":                     "mhw",
    "MHHW + storm surge":                    "mhhw",
    "HAT + storm surge":                     "hat",
}
ESL_STATS = {
    "Best estimate":             "central",
    "Lower bound (conservative)": "lower",
    "Upper bound (conservative)": "upper",
}



def _is_lfs_pointer_stub(path: str) -> bool:
    """True if `path` is an un-uploaded Git LFS pointer file instead of the real
    binary asset (happens when git-lfs fails to push/pull the actual object —
    the file exists and is tiny, just three lines of pointer text). Guards every
    binary-file loader below so a broken LFS push degrades to "data unavailable"
    instead of a native parser (parquet/GDAL) choking on garbage bytes and
    crashing the whole app process rather than raising a catchable exception."""
    try:
        if os.path.getsize(path) > 1024:
            return False
        with open(path, "rb") as f:
            head = f.read(30)
        return head.startswith(b"version https://git-lfs")
    except Exception:
        return False


# ── Data loaders ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH) or _is_lfs_pointer_stub(DATA_PATH):
        return None
    return pd.read_parquet(DATA_PATH)


@st.cache_data(show_spinner="Loading hazards data…")
def load_hazards_data():
    _is_url = HAZARDS_PATH.startswith("http")
    if not _is_url and (not os.path.exists(HAZARDS_PATH) or _is_lfs_pointer_stub(HAZARDS_PATH)):
        return None
    cols = [
        "GEOID", "CZ_NAME", "EVENT_TYPE", "HAZARD",
        "start_year", "BEGIN_LAT", "BEGIN_LON", "BEGIN_DATETIME",
        "ADJ_DAMAGE_PROPERTY", "TOTAL_DEATHS", "TOTAL_INJURIES",
    ]
    try:
        df = pd.read_parquet(HAZARDS_PATH, columns=cols)
    except Exception:
        return None
    df["start_year"] = df["start_year"].astype(int)
    df["ADJ_DAMAGE_PROPERTY"] = pd.to_numeric(df["ADJ_DAMAGE_PROPERTY"], errors="coerce").fillna(0)
    df["TOTAL_DEATHS"]        = pd.to_numeric(df["TOTAL_DEATHS"],        errors="coerce").fillna(0)
    df["TOTAL_INJURIES"]      = pd.to_numeric(df["TOTAL_INJURIES"],      errors="coerce").fillna(0)
    hazard_name_map = (
        df.dropna(subset=["HAZARD", "EVENT_TYPE"])
        .groupby("HAZARD")["EVENT_TYPE"]
        .agg(lambda x: x.value_counts().index[0])
    )
    df["HAZARD"] = df["HAZARD"].map(hazard_name_map).fillna(df["HAZARD"])
    return df


@st.cache_data(show_spinner="Loading tide station datums…")
def load_tide_datums():
    """NOAA CO-OPS tidal datums (MHHW/MSL/MLLW/…) referenced to NAVD88, per station."""
    _is_url = TIDE_DATUMS_PATH.startswith("http")
    if not _is_url and (not os.path.exists(TIDE_DATUMS_PATH) or _is_lfs_pointer_stub(TIDE_DATUMS_PATH)):
        return None
    try:
        df = pd.read_csv(TIDE_DATUMS_PATH)
    except Exception:
        return None
    return df.dropna(subset=["MSL"])  # MSL needed to reference ESL data to NAVD88


@st.cache_data(show_spinner="Loading extreme sea level data…")
def load_esl_data():
    """BAYEX-TG-EXT storm-tide return levels for Florida (meters relative to MSL)."""
    _is_url = ESL_PATH.startswith("http")
    if not _is_url and (not os.path.exists(ESL_PATH) or _is_lfs_pointer_stub(ESL_PATH)):
        return None
    try:
        return pd.read_parquet(ESL_PATH)
    except Exception:
        return None


def _nearest_row(df, lat_col, lon_col, lat, lon):
    """Row in df whose (lat_col, lon_col) is closest to (lat, lon) — planar distance,
    accurate enough at Florida's scale."""
    d2 = (df[lat_col] - lat) ** 2 + (df[lon_col] - lon) ** 2
    return df.loc[d2.idxmin()]


def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return r * 2 * np.arcsin(np.sqrt(a))


@st.cache_data
def load_county_geojson():
    """Load Florida county boundaries from local 2010 TIGER shapefile."""
    if not os.path.exists(COUNTY_SHP):
        return None, None
    gdf = gpd.read_file(COUNTY_SHP)                      # already Florida-only (state FIPS 12)
    gdf = gdf[["GEOID10", "NAME10", "geometry"]].copy()
    gdf = gdf.to_crs(epsg=4326)
    return json.loads(gdf.to_json()), gdf[["GEOID10", "NAME10"]]


@st.cache_data
def load_state_boundary():
    """Load Florida state boundary — returns list of (lons, lats) per polygon ring."""
    if not os.path.exists(STATE_SHP):
        return []
    gdf = gpd.read_file(STATE_SHP).to_crs(epsg=4326)
    rings = []
    for geom in gdf.geometry:
        for poly in geom.geoms:                 # iterate MultiPolygon parts
            coords = list(poly.exterior.coords)
            rings.append(([c[0] for c in coords], [c[1] for c in coords]))
    return rings


@st.cache_data
def load_state_geometry_wkt():
    """Return Florida state boundary as a single WGS84 WKT string for DEM clipping."""
    if not os.path.exists(STATE_SHP):
        return None
    from shapely.ops import unary_union
    gdf = gpd.read_file(STATE_SHP).to_crs(epsg=4326)
    return unary_union(gdf.geometry).wkt


@st.cache_data(show_spinner="Loading gross sales data — first run only…")
def load_finance_data():
    """Parse all F10 Excel files → long-format DataFrame. Works local or via GitHub URL."""
    _is_url = FINANCE_DIR.startswith("http")
    SKIP = {'Summary', 'Line Item Detail'}
    records = []
    for fname in FINANCE_FILES:
        xl = None
        actual_path = None
        if not _is_url:
            _lp = os.path.join(FINANCE_DIR, fname)
            if os.path.exists(_lp):
                try:
                    xl = pd.ExcelFile(_lp)
                    actual_path = _lp
                except Exception:
                    pass
        if xl is None:
            _up = f"{_fin_github}/{fname}"
            try:
                xl = pd.ExcelFile(_up)
                actual_path = _up
            except Exception:
                continue
        for sheet in xl.sheet_names:
            if sheet in SKIP:
                continue
            try:
                raw = pd.read_excel(actual_path, sheet_name=sheet, header=None)
            except Exception:
                continue
            hdr_idx = None
            for i, row in raw.iterrows():
                if any(str(v).strip() == 'Kind Code' for v in row.values):
                    hdr_idx = i
                    break
            if hdr_idx is None:
                continue
            hdr = list(raw.iloc[hdr_idx].values)
            month_cols = {}
            for ci in range(2, len(hdr)):
                v = hdr[ci]
                try:
                    if pd.isna(v):
                        continue
                except Exception:
                    pass
                try:
                    dt = pd.to_datetime(v)
                    month_cols[ci] = (dt.year, dt.month)
                except Exception:
                    pass
            if not month_cols:
                continue
            for ri in range(hdr_idx + 1, len(raw)):
                row = list(raw.iloc[ri].values)
                try:
                    kc = int(float(str(row[0]).strip()))
                except (ValueError, TypeError):
                    continue
                kind_name = str(row[1]).strip() if len(row) > 1 else ''
                for ci, (yr, mo) in month_cols.items():
                    if ci >= len(row):
                        continue
                    try:
                        sales = float(row[ci])
                    except (TypeError, ValueError):
                        continue
                    if pd.isna(sales) or sales < 0:
                        continue
                    records.append((sheet, yr, mo, kc, kind_name, sales))
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records, columns=[
        'county', 'year', 'month', 'kind_code', 'kind_name', 'gross_sales'
    ])
    df['date'] = pd.to_datetime(
        df['year'].astype(str) + '-' + df['month'].astype(str).str.zfill(2) + '-01'
    )
    return df


@st.cache_data(show_spinner="Loading infrastructure layer…")
def load_infra_layer(path: str, simplify_tol: float = 0.0):
    """Load an infrastructure shapefile or GeoJSON into a WGS-84 GeoDataFrame."""
    _is_url = path.startswith("http") if path else False
    if not path or (not _is_url and not os.path.exists(path)):
        return None, f"File not found: {path}"
    if not _is_url and _is_lfs_pointer_stub(path):
        return None, "File is an un-uploaded Git LFS pointer, not the real data."
    try:
        gdf = gpd.read_file(path)
        if gdf.empty:
            return None, "File loaded but contains no features."
        if gdf.crs is None:
            gdf = gdf.set_crs(epsg=4326)
        else:
            gdf = gdf.to_crs(epsg=4326)
        if simplify_tol > 0:
            gdf = gdf.copy()
            gdf["geometry"] = gdf.geometry.simplify(simplify_tol, preserve_topology=True)
        return gdf, None
    except Exception as e:
        return None, str(e)


@st.cache_data(show_spinner="Sampling DEM for elevation profile…")
def _infra_elev_bands(path: str, simplify_tol: float, county_wkt, county_bbox):
    """
    Load an infrastructure layer, clip to county polygon, sample the DEM at each
    point centroid, and return a DataFrame with columns [_band (metric), _elev_m].
    """
    _is_url = path.startswith("http") if path else False
    if not path or (not _is_url and (not os.path.exists(path) or _is_lfs_pointer_stub(path))):
        return None
    try:
        gdf = gpd.read_file(path)
        if gdf.empty:
            return None
        gdf = gdf.set_crs(epsg=4326) if gdf.crs is None else gdf.to_crs(epsg=4326)
        if simplify_tol > 0:
            gdf = gdf.copy()
            gdf["geometry"] = gdf.geometry.simplify(simplify_tol, preserve_topology=True)
    except Exception:
        return None

    # County clip
    if county_wkt:
        try:
            from shapely import wkt as _swkt
            gdf = gpd.clip(gdf, _swkt.loads(county_wkt))
        except Exception:
            if county_bbox:
                gdf = gdf.cx[county_bbox[0]:county_bbox[2], county_bbox[1]:county_bbox[3]]
    if gdf.empty:
        return None

    # Centroids
    lons = gdf.geometry.apply(lambda g: g.centroid.x if g and not g.is_empty else None)
    lats = gdf.geometry.apply(lambda g: g.centroid.y if g and not g.is_empty else None)
    valid = lons.notna() & lats.notna()
    lons, lats = lons[valid].tolist(), lats[valid].tolist()
    if not lons:
        return None

    # Sample DEM
    if not os.path.exists(DEM_PATH):
        return None
    elevs = _sample_dem(lons, lats)

    def _band(e):
        if not np.isfinite(e):
            return None
        e = float(e)
        if e < 0:   return None
        if e < 1:   return "0-1 m"
        if e < 2:   return "1-2 m"
        if e < 5:   return "2-5 m"
        if e < 10:  return "5-10 m"
        if e < 25:  return "10-25 m"
        if e < 50:  return "25-50 m"
        return "50+ m"

    df = pd.DataFrame({"_band": [_band(e) for e in elevs],
                       "_elev_m": [float(e) for e in elevs]})
    df = df.dropna(subset=["_band"])
    return df if not df.empty else None


def _infra_hover_texts(gdf: "gpd.GeoDataFrame") -> list:
    """Build hover label strings for an infrastructure GeoDataFrame."""
    cols = set(gdf.columns)
    name_col   = next((c for c in ["Name", "NAME", "FACILITYNAM", "LABEL", "SITENAME"] if c in cols), None)
    county_col = next((c for c in ["COUNTY", "County", "COUNTY_NAM"] if c in cols), None)
    names    = gdf[name_col].fillna("—").astype(str)   if name_col   else ["—"] * len(gdf)
    counties = gdf[county_col].fillna("").astype(str)  if county_col else [""] * len(gdf)
    return [
        f"<b>{n.strip() or '—'}</b>" + (f"<br>{c.strip()} County" if c.strip() else "")
        for n, c in zip(names, counties)
    ]


DEM_OVERLAY_MAX_PX = 2048   # max image side; most counties fit at full 30 m


def _read_dem_for_geom(geom_wgs84, max_px: int = DEM_OVERLAY_MAX_PX):
    """
    Read the DEM window covering `geom_wgs84` (shapely, EPSG:4326), decimated
    so neither side exceeds `max_px`. Returns
    (dem float32 m with NaN for nodata, transform, crs_string, poly_outside)
    or (None, None, None, None).

    Only the window is read (with HTTP range requests when DEM_PATH is the
    streamed VRT), and decimated reads use the COG overviews. When decimation
    would make display pixels >= 90 m anyway, the local 90 m DEM is read
    instead: it looks the same at that scale and avoids streaming the
    statewide 30 m mosaic just to average it away.
    """
    from math import ceil, floor
    from rasterio.windows import Window
    from rasterio.enums import Resampling
    from rasterio.features import geometry_mask
    from rasterio.transform import Affine
    from rasterio.warp import transform_geom
    from shapely.geometry import mapping, shape

    def _window(src):
        crs = src.crs.to_string() if src.crs else "EPSG:4269"
        g = transform_geom("EPSG:4326", crs, mapping(geom_wgs84))
        l, b, r, t = shape(g).bounds
        T = src.transform
        c0 = max(0, floor((l - T.c) / T.a))
        c1 = min(src.width, ceil((r - T.c) / T.a))
        r0 = max(0, floor((t - T.f) / T.e))
        r1 = min(src.height, ceil((b - T.f) / T.e))
        if c1 <= c0 or r1 <= r0:
            return None, None, None, None
        hh, ww = r1 - r0, c1 - c0
        factor = max(1, ceil(max(hh, ww) / max_px))
        return Window(c0, r0, ww, hh), factor, crs, g

    path, res_m = DEM_PATH, DEM_RES_M
    try:
        with rasterio.open(path) as src:
            win, factor, _, _ = _window(src)
        if (win is not None and path != DEM_COARSE_PATH
                and factor * res_m >= DEM_COARSE_RES_M
                and os.path.exists(DEM_COARSE_PATH)
                and not _is_lfs_pointer_stub(DEM_COARSE_PATH)):
            path = DEM_COARSE_PATH

        with rasterio.open(path) as src:
            win, factor, crs, g = _window(src)
            if win is None:
                return None, None, None, None
            out_h = ceil(win.height / factor)
            out_w = ceil(win.width / factor)
            arr = src.read(
                1, window=win, out_shape=(out_h, out_w), masked=True,
                resampling=Resampling.average if factor > 1 else Resampling.nearest,
            )
            transform = src.window_transform(win) * Affine.scale(
                win.width / out_w, win.height / out_h,
            )
    except Exception as _e:
        print(f"[DEM] read failed for {path}: {_e}", flush=True)
        return None, None, None, None

    dem = np.ma.filled(arr.astype(np.float32), np.nan)
    dem[~(dem > DEM_NODATA_SENTINEL)] = np.nan     # untagged -999999 gaps (90 m DEM)
    poly_outside = geometry_mask([g], out_shape=dem.shape, transform=transform, invert=False)
    return dem, transform, crs, poly_outside


def _water_mask_on_grid(shape, transform, crs):
    """NLCD open-water mask (True = water) resampled onto an arbitrary raster grid."""
    if not os.path.exists(WATER_MASK_PATH) or _is_lfs_pointer_stub(WATER_MASK_PATH):
        return None
    try:
        from rasterio.warp import reproject as _reproject, Resampling as _RS
        with rasterio.open(WATER_MASK_PATH) as wm:
            out = np.full(shape, 255, dtype=np.uint8)
            _reproject(
                source=rasterio.band(wm, 1), destination=out,
                src_transform=wm.transform, src_crs=wm.crs or "EPSG:4269",
                dst_transform=transform, dst_crs=crs,
                src_nodata=wm.nodata, dst_nodata=255,
                resampling=_RS.nearest,
            )
        return out == 1            # 1 = open water (NLCD class 11), 0 = land
    except Exception as _e:
        print(f"[DEM] water mask resample failed: {_e}", flush=True)
        return None


def _sample_dem(lons, lats) -> np.ndarray:
    """DEM elevation (m, NAVD88) at each lon/lat point; NaN for nodata / outside."""
    lons, lats = list(lons), list(lats)
    out = np.full(len(lons), np.nan, dtype=np.float64)
    if not lons or not os.path.exists(DEM_PATH) or _is_lfs_pointer_stub(DEM_PATH):
        return out
    try:
        with rasterio.open(DEM_PATH) as src:
            xs, ys = lons, lats
            if src.crs and src.crs.to_epsg() not in (4269, 4326):
                from rasterio.warp import transform as _xy
                xs, ys = _xy("EPSG:4326", src.crs, lons, lats)
            nd = src.nodata
            vals = np.array([v[0] for v in src.sample(zip(xs, ys))], dtype=np.float64)
    except Exception as _e:
        print(f"[DEM] point sampling failed: {_e}", flush=True)
        return out
    bad = ~np.isfinite(vals) | (vals <= DEM_NODATA_SENTINEL)
    if nd is not None:
        bad |= np.abs(vals - float(nd)) < 1
    vals[bad] = np.nan
    return vals


def _rgba_to_mercator_png(rgba, transform, src_crs, step_h=1, step_w=1):
    """
    Warp an RGBA overlay from a geographic (lon/lat) grid onto a Web Mercator
    grid, PNG-encode it, and return (data_uri, [west, south, east, north]).

    Mapbox/MapLibre image layers stretch the picture linearly in Web Mercator
    between the four corner coordinates. Rasters in EPSG:4269/4326 are linear
    in *latitude*, so without this warp every row is drawn at the wrong
    latitude (up to ~5.5 km off for the statewide extent, ~3.7 km at Miami).
    `step_h`/`step_w` are the downsampling strides already applied to `rgba`.
    """
    from rasterio.transform import Affine
    from rasterio.warp import (
        reproject as _reproject, Resampling as _RS,
        calculate_default_transform as _cdt, transform_bounds as _tb,
    )
    h, w = rgba.shape[:2]
    src_t = transform * Affine.scale(step_w, step_h)   # transform of the downsampled grid
    left, top = src_t.c, src_t.f
    right, bottom = left + w * src_t.a, top + h * src_t.e
    dst_crs = "EPSG:3857"
    dst_t, dw, dh = _cdt(src_crs, dst_crs, w, h, left, bottom, right, top,
                         dst_width=w, dst_height=h)
    out = np.zeros((4, dh, dw), dtype=np.uint8)
    for b in range(4):
        _reproject(
            source=np.ascontiguousarray(rgba[..., b]), destination=out[b],
            src_transform=src_t, src_crs=src_crs,
            dst_transform=dst_t, dst_crs=dst_crs,
            resampling=_RS.nearest,
        )
    mx0, my1 = dst_t.c, dst_t.f
    mx1, my0 = mx0 + dw * dst_t.a, my1 + dh * dst_t.e
    west, south, east, north = _tb(dst_crs, "EPSG:4326", mx0, my0, mx1, my1)
    buf = io.BytesIO()
    Image.fromarray(np.moveaxis(out, 0, -1), "RGBA").save(buf, format="PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return data_uri, [west, south, east, north]


@st.cache_data(show_spinner="Reading DEM …")
def get_dem_overlay(geom_wkt: str, unit_k: str):
    """
    Clip the DEM (USGS 3DEP ~30 m by default, see DEM_PATH) to a county or state
    geometry, colorize it by elevation class, and return
    (data_uri_png, [west, south, east, north], hover_dict).
    Returns (None, None, None) if the DEM is missing or clipping fails.

    The image is capped at DEM_OVERLAY_MAX_PX per side. A typical county fits
    at full 30 m resolution; larger extents are read decimated (from the COG
    overviews, or from the 90 m DEM once display pixels are >= 90 m anyway).
    """
    try:
        from shapely import wkt as shapely_wkt
        geom_wgs84 = shapely_wkt.loads(geom_wkt)
    except Exception:
        return None, None, None

    dem, out_transform, dem_crs, poly_outside = _read_dem_for_geom(
        geom_wgs84, DEM_OVERLAY_MAX_PX,
    )
    if dem is None:
        return None, None, None
    h, w = dem.shape

    west  = out_transform.c
    north = out_transform.f
    east  = west  + w * out_transform.a
    south = north + h * out_transform.e

    dem_disp = dem * 3.28084 if unit_k == "Feet" else dem
    poly_outside_ds = poly_outside
    # 3DEP marks open ocean as nodata (the old 90 m DEM filled it with 0.0),
    # so inside-polygon nodata is water, not a data gap: draw it transparent.
    inside_nodata_ds = np.zeros_like(poly_outside)

    # 5 elevation classes + below-0 water — colours match BAND_COLORS_FT/M
    if unit_k == "Feet":
        bands = [
            (-9999,  0,   ( 33, 102, 172)),   # below 0 ft  — deep blue
            (    0,  3,   (254, 224, 144)),   # 0–3 ft      — amber
            (    3,  7,   ( 26, 152,  80)),   # 3–7 ft      — dark green
            (    7, 16,   (102, 189,  99)),   # 7–16 ft     — medium green
            (   16, 33,   (166, 217, 106)),   # 16–33 ft    — light green
            (   33, 82,   (212, 170,  74)),   # 33–82 ft    — tan
            (   82,164,   (160,  96,  32)),   # 82–164 ft   — brown
            (  164,9999,  (107,  58,  15)),   # 164+ ft     — dark brown
        ]
        band_labels = ["below 0 ft","0–3 ft","3–7 ft","7–16 ft","16–33 ft","33–82 ft","82–164 ft","164+ ft"]
        unit_str = "ft"
    else:
        bands = [
            (-9999,  0,   ( 33, 102, 172)),   # below 0 m  — deep blue
            (    0,  1,   (254, 224, 144)),   # 0–1 m      — #fee090 amber
            (    1,  2,   ( 26, 152,  80)),   # 1–2 m      — #1a9850
            (    2,  5,   (102, 189,  99)),   # 2–5 m      — #66bd63
            (    5, 10,   (166, 217, 106)),   # 5–10 m     — #a6d96a
            (   10, 25,   (212, 170,  74)),   # 10–25 m    — #d4aa4a
            (   25, 50,   (160,  96,  32)),   # 25–50 m    — #a06020
            (   50, 9999, (107,  58,  15)),   # 50+ m      — #6b3a0f
        ]
        band_labels = ["below 0 m", "0–1 m", "1–2 m", "2–5 m",
                       "5–10 m", "10–25 m", "25–50 m", "50+ m"]
        unit_str = "m"

    rows, cols = dem_disp.shape
    rgba = np.zeros((rows, cols, 4), dtype=np.uint8)
    label_arr = np.full((rows, cols), "", dtype=object)
    for (low, high, (r, g, b)), lbl in zip(bands, band_labels):
        px = (dem_disp >= low) & (dem_disp < high)
        rgba[px] = [r, g, b, 205]
        label_arr[px] = lbl

    # Mask out water bodies — the DEM stores water-surface elevations for lakes
    # and bays, so without this they render as coloured land. The NLCD mask is
    # on its own (90 m) grid, so resample it onto this DEM window's grid.
    water_ds = _water_mask_on_grid((h, w), out_transform, dem_crs)
    if water_ds is not None:
        rgba[water_ds] = [0, 0, 0, 0]       # transparent for open water
        label_arr[water_ds] = ""

    # Outside polygon → fully transparent
    rgba[poly_outside_ds] = [0, 0, 0, 0]
    # Inside polygon but DEM has no data (open water in 3DEP) → transparent
    rgba[inside_nodata_ds] = [0, 0, 0, 0]

    data_uri, img_bounds = _rgba_to_mercator_png(rgba, out_transform, dem_crs)

    # Hover grid — ~60×60 points across the county
    HOVER_N = 60
    sh = max(1, rows // HOVER_N)
    sw = max(1, cols // HOVER_N)
    hdem   = dem_disp[::sh, ::sw]
    hlabel = label_arr[::sh, ::sw]
    hr, hc = hdem.shape
    # pixel centres of the sampled cells
    lon_arr = west  + (np.arange(hc) * sw + 0.5) * out_transform.a
    lat_arr = north + (np.arange(hr) * sh + 0.5) * out_transform.e
    lons_m, lats_m = np.meshgrid(lon_arr, lat_arr)

    # no hover over water / outside the polygon (transparent pixels)
    valid = ~np.isnan(hdem) & (rgba[::sh, ::sw, 3] > 0)
    hover = {
        "lons": lons_m[valid].tolist(),
        "lats": lats_m[valid].tolist(),
        "text": [f"{v:.1f} {unit_str} above MSL" for v in hdem[valid].tolist()],
    }

    return data_uri, img_bounds, hover


@st.cache_data(show_spinner="Computing flood overlay …")
def get_flood_overlay(geom_wkt: str, sea_level_m: float, baseline_m: float = 0.0):
    """
    Color pixels that become newly connected to the ocean between baseline_m and
    sea_level_m as flooded (red). baseline_m = tidal datum for datum modes (so
    red only appears when extra SLR is added above the datum); 0.0 for custom /
    ESL modes. Uses hydro_connect_threshold_m.tif so isolated depressions aren't
    flagged. Returns (data_uri_png, [west, south, east, north]) or (None, None).
    """
    if not os.path.exists(HYDRO_CONNECT_PATH):
        print("[flood overlay] HYDRO_CONNECT_PATH not found", flush=True)
        return None, None
    if _is_lfs_pointer_stub(HYDRO_CONNECT_PATH):
        print("[flood overlay] HYDRO_CONNECT_PATH is a Git LFS pointer stub — real file not pulled", flush=True)
        return None, None

    try:
        from shapely import wkt as shapely_wkt
        geom_wgs84 = shapely_wkt.loads(geom_wkt)
        gdf = gpd.GeoDataFrame(geometry=[geom_wgs84], crs="EPSG:4326").to_crs("EPSG:4269")
        geom_4269 = gdf.geometry.iloc[0]
    except Exception as _e:
        print(f"[flood overlay] geometry parse FAILED: {_e}", flush=True)
        return None, None

    try:
        with rasterio.open(HYDRO_CONNECT_PATH) as src:
            src_crs = src.crs
            out_image, out_transform = rio_mask(
                src, [geom_4269.__geo_interface__], crop=True, filled=False,
            )
    except Exception as _e:
        print(f"[flood overlay] rasterio open/mask FAILED: {_e}", flush=True)
        return None, None

    from rasterio.features import geometry_mask
    thr_ma = out_image[0]
    h, w = thr_ma.shape
    print(f"[flood overlay] raster crop OK — shape={h}×{w}, sea_level={sea_level_m:.2f}m, baseline={baseline_m:.2f}m", flush=True)
    if h == 0 or w == 0:
        print("[flood overlay] zero-size crop — returning None", flush=True)
        return None, None

    poly_outside = geometry_mask(
        [geom_4269.__geo_interface__],
        out_shape=(h, w), transform=out_transform, invert=False,
    )
    thr = thr_ma.filled(np.nan).astype(np.float32)

    west  = out_transform.c
    north = out_transform.f
    east  = west  + w * out_transform.a
    south = north + h * out_transform.e

    MAX_PX = 2000
    step_h = max(1, h // MAX_PX)
    step_w = max(1, w // MAX_PX)
    thr_ds          = thr[::step_h, ::step_w]
    poly_outside_ds = poly_outside[::step_h, ::step_w]
    valid           = np.isfinite(thr_ds) & ~poly_outside_ds

    rgba = np.zeros((thr_ds.shape[0], thr_ds.shape[1], 4), dtype=np.uint8)
    _effective_baseline = max(float(baseline_m), 0.0)
    red_mask = valid & (thr_ds > _effective_baseline) & (thr_ds <= sea_level_m)
    if sea_level_m > _effective_baseline:
        rgba[red_mask] = [255, 0, 0, 245]
        print(f"[flood overlay] red pixels before water mask: {red_mask.sum()} (baseline={_effective_baseline:.2f}m)", flush=True)
    else:
        print(f"[flood overlay] sea_level_m={sea_level_m:.2f} not > effective_baseline={_effective_baseline:.2f} — no red", flush=True)
    rgba[poly_outside_ds] = [0, 0, 0, 0]

    # Mask open-water bodies (NLCD class 11). Reproject water mask onto the
    # exact pixel grid of the flood raster so every pixel aligns perfectly.
    if os.path.exists(WATER_MASK_PATH) and not _is_lfs_pointer_stub(WATER_MASK_PATH):
        try:
            from rasterio.warp import reproject as _reproject, Resampling as _RS
            with rasterio.open(WATER_MASK_PATH) as wm:
                water_aligned = np.full((h, w), 255, dtype=np.uint8)
                _reproject(
                    source=rasterio.band(wm, 1),
                    destination=water_aligned,
                    src_transform=wm.transform,
                    src_crs=wm.crs,
                    dst_transform=out_transform,
                    dst_crs=src_crs,
                    src_nodata=wm.nodata,
                    dst_nodata=255,
                    resampling=_RS.nearest,
                )
            vals, counts = np.unique(water_aligned, return_counts=True)
            print(f"[flood overlay] water mask unique values: {dict(zip(vals.tolist(), counts.tolist()))}", flush=True)
            # water_mask_nlcd2021_fl.tif is binary: 1 = open water (NLCD class 11), 0 = land
            water_ds = water_aligned[::step_h, ::step_w] == 1
            print(f"[flood overlay] candidates before masking: {red_mask.sum()}", flush=True)
            print(f"[flood overlay] candidates classified as water: {np.count_nonzero(red_mask & water_ds)}", flush=True)
            print(f"[flood overlay] candidates remaining on land: {np.count_nonzero(red_mask & ~water_ds)}", flush=True)
            rgba[water_ds] = [0, 0, 0, 0]
            print(f"[flood overlay] red pixels after water mask: {np.count_nonzero((rgba[..., 0] == 255) & (rgba[..., 3] > 0))}", flush=True)
        except Exception as _wm_err:
            print(f"[flood overlay] water mask FAILED: {_wm_err}", flush=True)
    elif not os.path.exists(WATER_MASK_PATH):
        print("[flood overlay] water mask file not found — skipping", flush=True)
    else:
        print("[flood overlay] water mask is a Git LFS stub — skipping", flush=True)

    return _rgba_to_mercator_png(rgba, out_transform, src_crs, step_h, step_w)


@st.cache_data(show_spinner="Computing population at risk from raster data…")
def compute_population_at_risk(geom_wkt: str, year: int, threshold_m: float):
    """
    Sum population connected to the ocean at `threshold_m` (NAVD88), sampling
    hydro_connect_threshold_m.tif and the WorldPop raster together, pixel by
    pixel — a pre-aggregated elevation-band table can't say a band is at risk
    until its whole range is submerged.

    Processes in row chunks via windowed reads to keep memory low regardless
    of area size (statewide would otherwise need ~300MB+ arrays at once).

    Returns (pop_at_risk, pop_total), or (None, None) if a raster is unavailable.
    """
    pop_path = os.path.join(WORLDPOP_DIR, f"pop_{year}_florida.tif")
    if not os.path.exists(HYDRO_CONNECT_PATH) or _is_lfs_pointer_stub(HYDRO_CONNECT_PATH):
        return None, None
    if not os.path.exists(pop_path) or _is_lfs_pointer_stub(pop_path):
        return None, None

    from shapely import wkt as shapely_wkt
    from rasterio.windows import from_bounds, Window, bounds as window_bounds
    from rasterio.features import geometry_mask
    from rasterio.warp import reproject, Resampling

    CHUNK_ROWS = 256

    try:
        geom_wgs84 = shapely_wkt.loads(geom_wkt)
        gdf = gpd.GeoDataFrame(geometry=[geom_wgs84], crs="EPSG:4326").to_crs("EPSG:4269")
        geom_4269 = gdf.geometry.iloc[0]
    except Exception:
        return None, None

    pop_total = 0.0
    pop_at_risk = 0.0

    try:
        with rasterio.open(HYDRO_CONNECT_PATH) as thr_src, rasterio.open(pop_path) as pop_src:
            minx, miny, maxx, maxy = geom_4269.bounds
            thr_window = from_bounds(minx, miny, maxx, maxy, transform=thr_src.transform)
            thr_window = thr_window.round_offsets().round_lengths()
            thr_window = thr_window.intersection(Window(0, 0, thr_src.width, thr_src.height))
            if thr_window.width <= 0 or thr_window.height <= 0:
                return None, None

            total_rows = int(thr_window.height)
            pop_crs    = pop_src.crs
            pop_nodata = pop_src.nodata

            for row_off in range(0, total_rows, CHUNK_ROWS):
                h = min(CHUNK_ROWS, total_rows - row_off)
                sub_window = Window(thr_window.col_off, thr_window.row_off + row_off,
                                     thr_window.width, h)
                thr_transform = thr_src.window_transform(sub_window)

                thr_chunk = thr_src.read(1, window=sub_window, masked=True)
                if thr_chunk.size == 0:
                    continue

                chunk_bounds = window_bounds(sub_window, thr_src.transform)
                poly_outside = geometry_mask(
                    [geom_4269.__geo_interface__],
                    out_shape=thr_chunk.shape,
                    transform=thr_transform,
                    invert=False,
                )

                # Corresponding population window — own CRS/transform, nearly
                # identical grid, reconciled properly below via reproject().
                pminx, pminy, pmaxx, pmaxy = chunk_bounds
                pop_window = from_bounds(pminx, pminy, pmaxx, pmaxy, transform=pop_src.transform)
                pop_window = pop_window.round_offsets().round_lengths()
                pop_window = pop_window.intersection(Window(0, 0, pop_src.width, pop_src.height))
                if pop_window.width <= 0 or pop_window.height <= 0:
                    continue
                pop_chunk = pop_src.read(1, window=pop_window)
                pop_chunk_transform = pop_src.window_transform(pop_window)

                pop_aligned = np.full(thr_chunk.shape, np.nan, dtype=np.float32)
                reproject(
                    source=pop_chunk.astype(np.float32),
                    destination=pop_aligned,
                    src_transform=pop_chunk_transform,
                    src_crs=pop_crs,
                    dst_transform=thr_transform,
                    dst_crs="EPSG:4269",
                    resampling=Resampling.nearest,
                    src_nodata=pop_nodata if pop_nodata is not None else np.nan,
                    dst_nodata=np.nan,
                )

                thr_vals = thr_chunk.filled(np.nan).astype(np.float32)
                valid = (
                    ~np.isnan(thr_vals) & ~np.isnan(pop_aligned) &
                    (pop_aligned >= 0) & ~poly_outside
                )
                if not valid.any():
                    continue
                pop_total   += float(np.nansum(pop_aligned[valid]))
                pop_at_risk += float(np.nansum(pop_aligned[valid & (thr_vals <= threshold_m)]))
    except Exception:
        return None, None

    if pop_total <= 0:
        return None, None
    return pop_at_risk, pop_total


@st.cache_data(show_spinner="Loading future rainfall data…")
def load_rainfall_data():
    if not RAINFALL_PATH:
        return None
    if RAINFALL_PATH.startswith("http"):
        try:
            return pd.read_csv(RAINFALL_PATH)
        except Exception:
            return None
    if not os.path.exists(RAINFALL_PATH):
        return None
    try:
        return pd.read_csv(RAINFALL_PATH)
    except Exception:
        return None


@st.cache_data(show_spinner="Building Voronoi polygons…")
def _build_voronoi_geojson(lons_t, lats_t, vals_t):
    """Thiessen/Voronoi polygons clipped to Florida.
    Returns (geojson, ids, values, error_msg). error_msg is None on success."""
    try:
        from shapely.ops import unary_union, voronoi_diagram
        from shapely.geometry import MultiPoint, Polygon
        from scipy.spatial import cKDTree
        import geopandas as gpd
    except ImportError as e:
        return None, [], [], f"Missing package: {e}"

    try:
        lons = np.array(lons_t)
        lats = np.array(lats_t)
        vals = np.array(vals_t)

        if os.path.exists(STATE_SHP):
            fl_poly = unary_union(gpd.read_file(STATE_SHP).to_crs(epsg=4326).geometry)
        else:
            fl_poly = Polygon([(-87.7, 24.4), (-79.9, 24.4), (-79.9, 31.1), (-87.7, 31.1)])

        pts_geom = MultiPoint(list(zip(lons.tolist(), lats.tolist())))
        envelope = fl_poly.buffer(0.5).envelope
        regions = voronoi_diagram(pts_geom, envelope=envelope)

        pts_arr = np.column_stack([lons, lats])
        tree = cKDTree(pts_arr)

        features = []
        feat_vals = []
        for region in regions.geoms:
            try:
                clipped = region.intersection(fl_poly)
            except Exception:
                continue
            if clipped.is_empty or clipped.geom_type not in ("Polygon", "MultiPolygon"):
                continue
            cx, cy = region.centroid.x, region.centroid.y
            _, idx = tree.query([cx, cy])
            j = len(features)
            features.append({
                "type": "Feature",
                "id": str(j),
                "geometry": clipped.__geo_interface__,
                "properties": {"id": str(j)},
            })
            feat_vals.append(float(vals[idx]))

        geojson = {"type": "FeatureCollection", "features": features}
        ids = [f["id"] for f in features]
        return geojson, ids, feat_vals, None

    except Exception as e:
        return None, [], [], f"{type(e).__name__}: {e}"


@st.cache_data(show_spinner="Interpolating rainfall surface…")
def _build_interp_raster(lons_t, lats_t, vals_t, resolution=0.10):
    """Linear interpolation onto a regular grid masked to Florida.
    Returns (geojson, ids, vals, error_msg) — each cell is a filled rectangle
    rendered with ChoroplethMapTrace for a proper continuous-looking grid."""
    try:
        from scipy.interpolate import griddata
        from shapely.geometry import Point, Polygon
        from shapely.ops import unary_union
        from shapely.prepared import prep
        import geopandas as gpd
    except ImportError as e:
        return None, [], [], f"Missing package: {e}"

    try:
        lons = np.array(lons_t)
        lats = np.array(lats_t)
        vals = np.array(vals_t)

        if os.path.exists(STATE_SHP):
            fl_poly = unary_union(gpd.read_file(STATE_SHP).to_crs(epsg=4326).geometry)
        else:
            fl_poly = Polygon([(-87.7, 24.4), (-79.9, 24.4), (-79.9, 31.1), (-87.7, 31.1)])

        glon_arr = np.arange(lons.min(), lons.max() + resolution, resolution)
        glat_arr = np.arange(lats.min(), lats.max() + resolution, resolution)
        glon, glat = np.meshgrid(glon_arr, glat_arr)
        glon_flat = glon.ravel()
        glat_flat = glat.ravel()

        zvals = griddata(
            np.column_stack([lons, lats]),
            vals,
            (glon_flat, glat_flat),
            method="linear",
        )

        valid = ~np.isnan(zvals)

        # Mask to Florida polygon
        prepped = prep(fl_poly)
        valid_idxs = np.where(valid)[0]
        in_fl = np.array([
            prepped.contains_properly(Point(float(glon_flat[k]), float(glat_flat[k])))
            for k in valid_idxs
        ])
        final = np.zeros(len(glon_flat), dtype=bool)
        final[valid_idxs[in_fl]] = True
        valid = final

        # Build GeoJSON rectangles — each cell is a filled square tile
        half = resolution / 2
        features = []
        feat_vals = []
        for i, (glo, gla, gv) in enumerate(
            zip(glon_flat[valid], glat_flat[valid], zvals[valid])
        ):
            features.append({
                "type": "Feature",
                "id": str(i),
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [float(glo - half), float(gla - half)],
                        [float(glo + half), float(gla - half)],
                        [float(glo + half), float(gla + half)],
                        [float(glo - half), float(gla + half)],
                        [float(glo - half), float(gla - half)],
                    ]],
                },
                "properties": {"id": str(i)},
            })
            feat_vals.append(float(gv))

        geojson = {"type": "FeatureCollection", "features": features}
        ids = [f["id"] for f in features]
        return geojson, ids, feat_vals, None

    except Exception as e:
        return None, [], [], f"{type(e).__name__}: {e}"


@st.cache_data(show_spinner="Loading waste facilities and sampling flood connectivity…")
def get_waste_facilities_with_threshold():
    """
    Load FDEP's statewide Solid Waste Facilities points and attach each one's
    hydro-connectivity threshold (NAVD88 m, from hydro_connect_threshold_m.tif).

    Sampled once here rather than per sea-level query — a facility's threshold
    doesn't depend on the scenario, only the comparison against it does.
    Returns (GeoDataFrame, error) or (None, error_message).
    """
    _is_url = WASTE_PATH.startswith("http") if WASTE_PATH else False
    if not WASTE_PATH or (not _is_url and (not os.path.exists(WASTE_PATH) or _is_lfs_pointer_stub(WASTE_PATH))):
        return None, "Waste facilities file not found."
    try:
        if WASTE_PATH.endswith(".parquet"):
            import geopandas as _gpd
            gdf = _gpd.read_parquet(WASTE_PATH) if not _is_url else None
            if gdf is None:
                gdf, err = load_infra_layer(WASTE_PATH)
                if gdf is None:
                    return None, err
        else:
            gdf, err = load_infra_layer(WASTE_PATH)
            if gdf is None:
                return None, err
    except Exception as e:
        return None, str(e)
    if gdf is None:
        return None, err

    gdf = gdf.copy()
    gdf["CLASS"] = gdf["CLASS"].fillna("(Unspecified)")

    if not os.path.exists(HYDRO_CONNECT_PATH) or _is_lfs_pointer_stub(HYDRO_CONNECT_PATH):
        gdf["_hydro_threshold_m"] = np.nan
        return gdf, None

    lons = gdf.geometry.x.tolist()
    lats = gdf.geometry.y.tolist()
    try:
        with rasterio.open(HYDRO_CONNECT_PATH) as src:
            gdf["_hydro_threshold_m"] = [v[0] for v in src.sample(zip(lons, lats))]
    except Exception:
        gdf["_hydro_threshold_m"] = np.nan

    # Sample DEM elevation at each facility location
    if os.path.exists(DEM_PATH) and not _is_lfs_pointer_stub(DEM_PATH):
        gdf["_elev_m"] = _sample_dem(lons, lats)
    else:
        gdf["_elev_m"] = np.nan

    return gdf, None


# ── Continuous colormaps for population overlays ──────────────────────────────
def _apply_colormap(norm_arr: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Interpolate norm_arr values [0,1] through an N×3 color stop array."""
    n = len(colors) - 1
    v = np.clip(norm_arr, 0, 1) * n
    lo = np.floor(v).astype(np.int32).clip(0, n - 1)
    hi = (lo + 1).clip(0, n)
    t  = (v - lo)[..., np.newaxis]
    return (colors[lo] * (1 - t) + colors[hi] * t).astype(np.uint8)

_BLUES = np.array([
    [237, 248, 255],
    [198, 219, 239],
    [107, 174, 214],
    [ 33, 113, 181],
    [  8,  48, 107],
], dtype=np.float32)

_YLORRD = np.array([
    [255, 255, 178],
    [254, 204,  92],
    [253, 141,  60],
    [240,  59,  32],
    [189,   0,  38],
], dtype=np.float32)

_LOG_COUNT_MAX = np.log1p(1000.0)     # ~890 peak in Florida (Miami)
_LOG_DENS_MAX  = np.log1p(100_000.0)  # matching density ceiling


@st.cache_data(show_spinner="Loading population map …")
def get_pop_overlay(geom_wkt: str, year: int):
    """Clip WorldPop raster to geometry; return count image, density image, bounds, hover, error."""
    pop_path = os.path.join(WORLDPOP_DIR, f"pop_{year}_florida.tif")
    if not os.path.exists(pop_path):
        return None, None, None, None, None, f"File not found: {pop_path}"

    if not geom_wkt:
        return None, None, None, None, None, "No geometry provided."
    from shapely import wkt as shapely_wkt
    try:
        geom_wgs84 = shapely_wkt.loads(geom_wkt)
    except Exception as e:
        return None, None, None, None, None, f"Invalid geometry WKT: {e}"

    try:
        with rasterio.open(pop_path) as src:
            pop_nodata = src.nodata
            pop_src_crs = src.crs or "EPSG:4326"
            out_image, out_transform = rio_mask(
                src, [geom_wgs84.__geo_interface__], crop=True, filled=False,
            )
    except Exception as e:
        return None, None, None, None, None, f"Raster processing error: {e}"

    from rasterio.features import geometry_mask
    pop_ma = out_image[0]
    h, w = pop_ma.shape
    if h == 0 or w == 0:
        return None, None, None, None, None, "Empty crop — geometry may not overlap raster extent."

    poly_outside = geometry_mask(
        [geom_wgs84.__geo_interface__],
        out_shape=(h, w), transform=out_transform, invert=False,
    )
    pop = pop_ma.filled(np.nan).astype(np.float32)
    # Convert WorldPop's NoData sentinel to NaN (exact match)
    if pop_nodata is not None:
        pop[pop == np.float32(pop_nodata)] = np.nan
    # Safety: any negative value is impossible for population counts
    pop[pop < 0] = np.nan

    west  = out_transform.c
    north = out_transform.f
    east  = west  + w * out_transform.a
    south = north + h * out_transform.e

    # Use full resolution for small areas (counties); cap at 3000px for large areas (statewide)
    MAX_PX = 3000
    step_h = max(1, h // MAX_PX)
    step_w = max(1, w // MAX_PX)
    pop_ds          = pop[::step_h, ::step_w]
    poly_outside_ds = poly_outside[::step_h, ::step_w]

    rows, cols = pop_ds.shape
    # Color pixels with population > 0 (includes fractional values e.g. 0.3, 0.7 people/pixel)
    # Exactly 0 = no people at all; NaN = water/outside boundary
    valid = ~np.isnan(pop_ds) & (pop_ds > 0)

    # ── 5-class quantile breaks (matching ArcGIS Classify → Quantile, 5 classes) ─
    valid_vals = pop_ds[valid]
    if valid_vals.size >= 5:
        q20, q40, q60, q80 = np.percentile(valid_vals, [20, 40, 60, 80])
    else:
        q20, q40, q60, q80 = 0.5, 3.5, 10.5, 17.5

    # Yellow → orange → bright red (matching ArcGIS "Yellow to Red" ramp, 5 classes)
    _Q5_COLORS = [
        (255, 255,   0, 210),  # Q1 — bright yellow
        (255, 168,   0, 215),  # Q2 — amber
        (255,  98,   0, 220),  # Q3 — orange
        (255,  30,   0, 225),  # Q4 — red-orange
        (255,   0,   0, 230),  # Q5 — bright red
    ]

    # ── Density image: 5-class quantile (same upper-value logic as ArcGIS) ───
    rgba_dens = np.zeros((rows, cols, 4), dtype=np.uint8)
    # Class 1: ≤ q20  (includes all 0-valued land pixels when q20 = 0)
    rgba_dens[valid & (pop_ds <= q20)] = _Q5_COLORS[0]
    # Classes 2–4: (prev_break, curr_break]
    rgba_dens[valid & (pop_ds > q20) & (pop_ds <= q40)] = _Q5_COLORS[1]
    rgba_dens[valid & (pop_ds > q40) & (pop_ds <= q60)] = _Q5_COLORS[2]
    rgba_dens[valid & (pop_ds > q60) & (pop_ds <= q80)] = _Q5_COLORS[3]
    # Class 5: > q80
    rgba_dens[valid & (pop_ds > q80)] = _Q5_COLORS[4]
    rgba_dens[poly_outside_ds] = 0

    data_uri_dens, dens_img_bounds = _rgba_to_mercator_png(
        rgba_dens, out_transform, pop_src_crs, step_h, step_w,
    )

    # [min, q20, q40, q60, q80, max] in people/km² for the legend
    max_dens = round(float(np.nanmax(valid_vals)) * 100) if valid.any() else 100
    dens_breaks = [0, round(q20 * 100, 1), round(q40 * 100, 1),
                   round(q60 * 100, 1), round(q80 * 100, 1), max_dens]

    # ── Hover grid — ~60×60 sample points ────────────────────────────────────
    HOVER_N = 60
    sh = max(1, rows // HOVER_N)
    sw = max(1, cols // HOVER_N)
    pop_h = pop_ds[::sh, ::sw]
    hr, hc = pop_h.shape
    lon_arr = np.linspace(west, east,  hc)
    lat_arr = np.linspace(north, south, hr)
    lons_m, lats_m = np.meshgrid(lon_arr, lat_arr)
    valid_h = ~np.isnan(pop_h)
    hover = {
        "lons": lons_m[valid_h].tolist(),
        "lats": lats_m[valid_h].tolist(),
        "text": [
            f"{'< 1 person' if v < 0.01 else f'~{v:.1f} people'} | "
            f"{'< 1' if v * 100 < 1 else f'~{v * 100:.0f}'} people/km²"
            for v in pop_h[valid_h].tolist()
        ],
    }

    return None, data_uri_dens, dens_img_bounds, hover, dens_breaks, None


def _pop_legend_html(breaks: list) -> str:
    """Continuous gradient legend — breaks = [min, q20, q40, q60, q80, max] in people/km²."""
    min_d, max_d = breaks[0], breaks[-1]

    def _fmt(v):
        if v >= 10_000: return f"{v/1_000:.0f}k"
        if v >= 1_000:  return f"{v/1_000:.1f}k"
        return f"{v:.0f}"

    gradient = "linear-gradient(to right, #FFFF00, #FF8800, #FF0000)"
    return (
        '<div style="font-size:0.8rem;line-height:1.6;">'
        'Population density (people/km²):'
        '<br>'
        f'<span style="display:inline-block;width:220px;height:12px;'
        f'background:{gradient};border-radius:2px;"></span>'
        '<br>'
        f'<div style="display:flex;justify-content:space-between;width:220px;font-size:0.75rem;">'
        f'<span>{_fmt(min_d)}</span>'
        f'<span>{_fmt(max_d)}</span>'
        f'</div>'
        '</div>'
    )


def _dem_legend_html(unit_k: str) -> str:
    """Return an HTML colour-strip legend for the DEM overlay (5 classes + water)."""
    if unit_k == "Feet":
        items = [
            ("#08306b", "below 0 ft"),
            ("#fee090", "0–3 ft"),
            ("#1a9850", "3–7 ft"),
            ("#66bd63", "7–16 ft"),
            ("#a6d96a", "16–33 ft"),
            ("#d4aa4a", "33–82 ft"),
            ("#a06020", "82–164 ft"),
            ("#6b3a0f", "164+ ft"),
        ]
    else:
        items = [
            ("#08306b", "below 0 m"),
            ("#fee090", "0–1 m"),
            ("#1a9850", "1–2 m"),
            ("#66bd63", "2–5 m"),
            ("#a6d96a", "5–10 m"),
            ("#d4aa4a", "10–25 m"),
            ("#a06020", "25–50 m"),
            ("#6b3a0f", "50+ m"),
        ]
    swatches = " ".join(
        f'<span title="{label}" style="display:inline-block;width:14px;height:14px;'
        f'background:{color};border-radius:2px;margin-right:2px;vertical-align:middle;"></span>'
        f'<small style="margin-right:8px;">{label}</small>'
        for color, label in items
    )
    return (f'<div style="line-height:2;">{swatches}'
            f'<br><small style="color:#666;">DEM: {DEM_LABEL}, NAVD88</small></div>')


def to_display_bands(df, use_feet):
    """Rename Elev_Band from metric to feet names for display."""
    if use_feet:
        df = df.copy()
        df["Elev_Band"] = df["Elev_Band"].map(BAND_MAP_M_TO_FT).fillna(df["Elev_Band"])
    return df

def to_query_band(band_name, use_feet):
    """Convert a display band name to the metric name stored in the parquet."""
    if use_feet:
        return BAND_MAP_FT_TO_M.get(band_name, band_name)
    return band_name

def to_query_bands(bands, use_feet):
    if use_feet:
        return [BAND_MAP_FT_TO_M.get(b, b) for b in bands]
    return bands


df_all = load_data()

# ── Header ────────────────────────────────────────────────────────────────────
st.title("Florida Population by Elevation (2010–2025)")
st.caption("Author: Bellah Harandi")
st.caption("Supervisors: Ivan David Haigh  |  Thomas Wahl  |  Christopher Emrich")
st.caption("University of Central Florida (UCF)  |  2026")

if df_all is None:
    st.error(
        f"Data file not found: `{DATA_PATH}`\n\n"
        "Run **`create_sample_data.py`** or **`processing.ipynb`** first."
    )
    st.stop()

fl_geojson, county_meta = load_county_geojson()
state_rings = load_state_boundary()


# ── Filter state (widgets live inside the Distribution tab) ───────────────────
_unit      = st.session_state.get("dist_unit", "Feet (ft)")
use_feet   = _unit == "Feet (ft)"
unit_key   = "Feet" if use_feet else "Metric"
band_order  = BAND_ORDER_FT  if use_feet else BAND_ORDER_M
band_colors = BAND_COLORS_FT if use_feet else BAND_COLORS_M
unit_label  = "elevation above MSL (ft)" if use_feet else "elevation above MSL (m)"

all_years = sorted(df_all["Year"].unique())

county_options = ["Florida (Statewide)"] + sorted(
    df_all[df_all["Scope"] == "County"]["County_Name"].unique()
)

# Reset bands when unit changes
if "dist_bands" in st.session_state:
    stale = [b for b in st.session_state["dist_bands"] if b not in band_order]
    if stale:
        st.session_state["dist_bands"] = band_order

selected_area  = st.session_state.get("dist_county", "Florida (Statewide)")
selected_bands = st.session_state.get("dist_bands",  band_order)


# ── Filter helpers ────────────────────────────────────────────────────────────
def get_area_df(area_name, unit_k, yr_min, yr_max, bands):
    scope = "Statewide" if area_name == "Florida (Statewide)" else "County"
    bands_m = to_query_bands(bands, unit_k == "Feet")
    df = df_all[
        (df_all["Scope"] == scope)  &
        (df_all["Year"]  >= yr_min) &
        (df_all["Year"]  <= yr_max) &
        (df_all["Elev_Band"].isin(bands_m))
    ].copy()
    if scope == "County":
        df = df[df["County_Name"] == area_name]
    df = to_display_bands(df, unit_k == "Feet")
    df["Elev_Band"] = pd.Categorical(df["Elev_Band"], categories=band_order, ordered=True)
    return df.sort_values(["Year", "Elev_Band"])


df_area = get_area_df(selected_area, unit_key,
                      min(all_years), max(all_years), selected_bands)


# Pre-initialize infra checkbox state so it survives tab switches without resetting.
for _ln_pre in INFRA_LAYERS:
    _k_pre = f"infra_{_ln_pre.replace(' ', '_')}"
    if _k_pre not in st.session_state:
        st.session_state[_k_pre] = _ln_pre in ("Aviation (Airports)",)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(["Distribution", "Map", "Sea Level Rise", "FEMA Lifeline", "Economic Activity", "Hazards", "Waste Facilities", "Rainfall"])


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — Distribution (single year snapshot)
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    # ── Inline filters ────────────────────────────────────────────────────────
    fi_c1, fi_c2, fi_c3 = st.columns([1, 1, 3])
    with fi_c1:
        st.radio("Elevation unit", ["Feet (ft)", "Metric (m)"],
                 horizontal=True, key="dist_unit")
    with fi_c2:
        st.selectbox("County / Statewide", county_options, key="dist_county")
    with fi_c3:
        st.multiselect("Elevation bands", options=band_order,
                       default=band_order, key="dist_bands")
    st.markdown("---")

    col_ctrl, _ = st.columns([1, 3])
    snap_year   = col_ctrl.selectbox("Select year", all_years,
                                      index=len(all_years) - 1, key="snap_year")
    df_snap = df_area[df_area["Year"] == snap_year].sort_values("Elev_Band")

    if not selected_bands:
        st.info("Select at least one elevation band above.")
    elif df_snap.empty:
        # Check whether any band has data for this county (to give a helpful message)
        scope = "Statewide" if selected_area == "Florida (Statewide)" else "County"
        county_bands_m = df_all[df_all["Scope"] == scope] if scope == "Statewide" else df_all[(df_all["Scope"] == scope) & (df_all["County_Name"] == selected_area)]
        county_bands_m = county_bands_m["Elev_Band"].unique()
        if use_feet:
            available = [BAND_MAP_M_TO_FT.get(b, b) for b in county_bands_m if BAND_MAP_M_TO_FT.get(b, b) in BAND_ORDER_FT]
            available = sorted(available, key=lambda x: BAND_ORDER_FT.index(x) if x in BAND_ORDER_FT else 99)
        else:
            available = [b for b in BAND_ORDER_M if b in county_bands_m]
        if available:
            st.warning(
                f"No population recorded for the selected band(s) in **{selected_area}**. "
                f"Available elevation bands: {', '.join(available)}."
            )
        else:
            st.warning("No data for this selection.")
    else:
        total_pop = df_snap["Population"].sum()
        col_ctrl.metric("Total population", f"{total_pop:,.0f}")
        col_ctrl.metric("Year", snap_year)
        col_ctrl.markdown(
            f'<div style="font-size:0.875rem;color:#6b7280;margin-top:4px;">Area</div>'
            f'<div style="font-size:1.75rem;font-weight:400;line-height:1.2;letter-spacing:-0.01em;">{selected_area}</div>',
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns(2)

        with c1:
            fig_bar = px.bar(
                df_snap, x="Elev_Band", y="Population",
                color="Elev_Band", color_discrete_map=band_colors,
                text="Pct_of_State",
                title=f"Population by elevation ({unit_label}) — {snap_year}",
                labels={"Population": "Population", "Elev_Band": "Elevation band"},
                category_orders={"Elev_Band": band_order},
            )
            fig_bar.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_bar.update_layout(showlegend=False, height=420)
            st.plotly_chart(fig_bar, use_container_width=True)

        with c2:
            fig_pie = px.pie(
                df_snap, names="Elev_Band", values="Pct_of_State",
                color="Elev_Band", color_discrete_map=band_colors,
                title=f"Population share by elevation — {snap_year}",
                hole=0.4,
                category_orders={"Elev_Band": band_order},
            )
            fig_pie.update_traces(
                hovertemplate="<b>%{label}</b><br>%{value:.2f}% of state population<extra></extra>"
            )
            fig_pie.update_layout(height=420)
            st.plotly_chart(fig_pie, use_container_width=True)

        st.dataframe(
            df_snap[["Elev_Band", "Population", "Pct_of_State"]]
            .rename(columns={"Elev_Band": f"Elevation ({unit_label})",
                              "Pct_of_State": "% of State"})
            .reset_index(drop=True),
            use_container_width=True, hide_index=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Map (Florida county choropleth)
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    if fl_geojson is None:
        st.warning(f"County shapefile not found at: `{COUNTY_SHP}`")
    else:
        st.subheader("Florida counties — population by elevation band")

        map_col1, map_col2 = st.columns([3, 1])

        with map_col2:
            map_year = st.selectbox("Year", all_years,
                                    index=len(all_years) - 1, key="map_year")

            map_unit      = st.radio("Elevation unit", ["Feet (ft)", "Metric (m)"],
                                     horizontal=True, key="map_unit")
            map_use_feet   = map_unit == "Feet (ft)"
            map_band_order  = BAND_ORDER_FT  if map_use_feet else BAND_ORDER_M
            map_band_colors = BAND_COLORS_FT if map_use_feet else BAND_COLORS_M
            map_unit_label  = "elevation above MSL (ft)"  if map_use_feet else "elevation above MSL (m)"

            # Reset band selection if unit changed
            if "map_band" in st.session_state and st.session_state["map_band"] not in (["All elevations"] + map_band_order):
                st.session_state["map_band"] = "All elevations"

            band_options = ["All elevations"] + map_band_order
            map_band = st.selectbox("Elevation band", band_options, key="map_band")

            map_county_options = ["All counties"] + sorted(
                df_all[df_all["Scope"] == "County"]["County_Name"].unique()
            )
            # Use a non-widget storage key so map clicks can set it without conflict
            if "map_county_sel" not in st.session_state:
                st.session_state["map_county_sel"] = "All counties"
            _mc_idx = (
                map_county_options.index(st.session_state["map_county_sel"])
                if st.session_state["map_county_sel"] in map_county_options else 0
            )
            map_county = st.selectbox("County", map_county_options, index=_mc_idx)
            # Keep storage key in sync when user changes the dropdown manually
            st.session_state["map_county_sel"] = map_county

            map_metric = st.radio("Colour by", ["Population", "% of State"],
                                  horizontal=True)

        # ── Build county data ─────────────────────────────────────────────────
        if map_band == "All elevations":
            df_map = (
                df_all[
                    (df_all["Scope"] == "County") &
                    (df_all["Year"]  == map_year)
                ]
                .groupby(["County_GEOID", "County_Name"], as_index=False)
                .agg(Population=("Population", "sum"))
            )
            state_total = df_map["Population"].sum()
            df_map["Pct_of_State"] = (df_map["Population"] / state_total * 100).round(2)
            band_title = "All elevations"
        else:
            df_map = df_all[
                (df_all["Scope"]     == "County") &
                (df_all["Year"]      == map_year) &
                (df_all["Elev_Band"] == to_query_band(map_band, map_use_feet))
            ][["County_GEOID", "County_Name", "Population", "Pct_of_State"]].copy()
            band_title = map_band

        color_col   = "Population" if map_metric == "Population" else "Pct_of_State"
        color_label = "Population" if map_metric == "Population" else "% of State"

        if df_map.empty:
            st.warning("No data for this selection.")
        else:
            n_counties = df_map["County_GEOID"].nunique()
            with map_col1:
                st.caption(f"{n_counties} counties  |  {band_title}  |  {map_year}")

            highlight_df = pd.DataFrame()
            if map_county != "All counties":
                highlight_df = df_map[df_map["County_Name"] == map_county]

            fig_map = px.choropleth(
                df_map,
                geojson=fl_geojson,
                locations="County_GEOID",
                featureidkey="properties.GEOID10",
                color=color_col,
                hover_name="County_Name",
                hover_data={"Population": ":,.0f", "Pct_of_State": ":.2f",
                             "County_GEOID": False},
                color_continuous_scale="Reds",
                labels={color_col: color_label},
                title=f"Florida — {band_title} ({map_year})",
            )
            if not highlight_df.empty:
                fig_map.add_choropleth(
                    geojson=fl_geojson,
                    locations=highlight_df["County_GEOID"].tolist(),
                    featureidkey="properties.GEOID10",
                    z=[1] * len(highlight_df),
                    colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
                    showscale=False,
                    marker=dict(line=dict(color="gold", width=3)),
                    hoverinfo="skip", name="selected",
                )
            for i, (lons, lats) in enumerate(state_rings):
                fig_map.add_scattergeo(
                    lon=lons, lat=lats, mode="lines",
                    line=dict(color="black", width=1.5),
                    showlegend=False, hoverinfo="skip",
                    name=f"_boundary_{i}",
                )
            fig_map.update_geos(fitbounds="locations", visible=False)
            fig_map.update_layout(
                height=650, margin={"r": 0, "t": 40, "l": 0, "b": 0},
                coloraxis_colorbar=dict(title=color_label),
            )

            with map_col1:
                event = st.plotly_chart(fig_map, use_container_width=True,
                                         on_select="rerun", selection_mode="points",
                                         key="county_map")
                if event and event.selection and event.selection.get("points"):
                    clicked_geoid = event.selection["points"][0].get("location")
                    if clicked_geoid:
                        match = df_map[df_map["County_GEOID"] == clicked_geoid]["County_Name"]
                        if not match.empty:
                            clicked_name = match.iloc[0]
                            if (clicked_name in map_county_options and
                                    clicked_name != st.session_state.get("map_county_sel")):
                                st.session_state["map_county_sel"] = clicked_name
                                st.rerun()

        # ── Detail table — full width below map ───────────────────────────────
        detail_label = map_county if map_county != "All counties" else "Florida (Statewide)"
        det_scope = "Statewide" if map_county == "All counties" else "County"
        detail = df_all[
            (df_all["Scope"] == det_scope) &
            (df_all["Year"]  == map_year)
        ].copy()
        detail = to_display_bands(detail, map_use_feet)
        if map_county != "All counties":
            detail = detail[detail["County_Name"] == map_county]

        detail["Elev_Band"] = pd.Categorical(
            detail["Elev_Band"], categories=map_band_order, ordered=True)
        detail = detail.sort_values("Elev_Band")

        band_col = f"Band ({map_unit_label})"
        detail_display = (
            detail[["Elev_Band", "Population", "Pct_of_State"]]
            .rename(columns={"Elev_Band": band_col, "Pct_of_State": "% State"})
            .reset_index(drop=True)
        )

        st.markdown(f"**{detail_label} — population by elevation band ({map_year})**")

        def highlight_band(row):
            if map_band != "All elevations" and row[band_col] == map_band:
                return ["background-color: #fff3cd"] * len(row)
            return [""] * len(row)

        st.dataframe(
            detail_display.style.apply(highlight_band, axis=1),
            use_container_width=True, hide_index=True,
        )
        st.caption(f"Total population: {detail['Population'].sum():,.0f}")

        # ══════════════════════════════════════════════════════════════════════
        # COUNTY ZOOM & ELEVATION PROFILE — shown only when a county is selected
        # ══════════════════════════════════════════════════════════════════════
        if map_county != "All counties" and map_county in df_map["County_Name"].values:
            st.markdown("---")
            zoom_col1, zoom_col3 = st.columns(2)

            # ── Get county geometry + centroid ────────────────────────────────
            county_geoid_sel = df_map[
                df_map["County_Name"] == map_county
            ]["County_GEOID"].iloc[0]

            county_feat_list = [
                f for f in fl_geojson["features"]
                if f["properties"]["GEOID10"] == county_geoid_sel
            ]
            county_geojson_single = {"type": "FeatureCollection",
                                      "features": county_feat_list}

            if county_feat_list:
                geom       = shape(county_feat_list[0]["geometry"])
                center_lat = geom.centroid.y
                center_lon = geom.centroid.x
                minx, miny, maxx, maxy = geom.bounds
                max_span   = max(maxx - minx, maxy - miny)
                zoom_level = max(6, min(10, round(8.0 - max_span * 6)))
            else:
                geom = None
                center_lat, center_lon, zoom_level = 27.5, -81.5, 7

            # ── Zoom map with DEM overlay ─────────────────────────────────────
            with zoom_col1:
                st.markdown(f"**{map_county} — elevation map (DEM)**")

                if geom is None:
                    st.info("County geometry not found.")
                    dem_img = dem_bounds = dem_hover = None
                else:
                    dem_img, dem_bounds, dem_hover = get_dem_overlay(geom.wkt, "Feet" if map_use_feet else "Metric")

                # Basemap + DEM layer controls
                _basemap_map = {
                    "Streets (OpenStreetMap)": "open-street-map",
                    "Light (Carto)":           "carto-positron",
                    "Dark (Carto)":            "carto-darkmatter",
                }
                ctrl_sel, ctrl_bmap, ctrl_dem = st.columns([2, 1, 1])
                basemap_style = ctrl_sel.selectbox(
                    "Basemap style",
                    options=list(_basemap_map.keys()),
                    index=0,
                    key="basemap_style",
                    label_visibility="collapsed",
                )
                show_basemap = ctrl_bmap.toggle("Basemap", value=True, key="show_basemap")
                show_dem     = ctrl_dem.toggle("DEM",     value=True, key="show_dem")

                mapbox_style = _basemap_map[basemap_style] if show_basemap else "white-bg"
                dem_opacity  = 0.78 if show_basemap else 1.0

                # Build county boundary lons/lats for outline trace
                if geom is not None and geom.geom_type == "MultiPolygon":
                    boundary_lons, boundary_lats = [], []
                    for poly in geom.geoms:
                        coords = list(poly.exterior.coords)
                        boundary_lons += [c[0] for c in coords] + [None]
                        boundary_lats += [c[1] for c in coords] + [None]
                elif geom is not None:
                    coords = list(geom.exterior.coords)
                    boundary_lons = [c[0] for c in coords]
                    boundary_lats = [c[1] for c in coords]
                else:
                    boundary_lons, boundary_lats = [], []

                fig_zoom = go.Figure()
                fig_zoom.add_trace(ScatterMapTrace(
                    lon=boundary_lons,
                    lat=boundary_lats,
                    mode="lines",
                    line=dict(color="black", width=2.5),
                    hoverinfo="skip",
                    showlegend=False,
                ))

                mapbox_cfg = dict(
                    style=mapbox_style,
                    zoom=zoom_level,
                    center={"lat": center_lat, "lon": center_lon},
                )
                if dem_img is not None and show_dem:
                    w84, s84, e84, n84 = dem_bounds
                    mapbox_cfg["layers"] = [{
                        "sourcetype": "image",
                        "source": dem_img,
                        "coordinates": [
                            [w84, n84],
                            [e84, n84],
                            [e84, s84],
                            [w84, s84],
                        ],
                        "opacity": dem_opacity,
                        "below": "traces",
                    }]

                # Invisible hover-grid — lets user see elevation on mouse-over
                if dem_hover is not None and show_dem:
                    fig_zoom.add_trace(ScatterMapTrace(
                        lon=dem_hover["lons"],
                        lat=dem_hover["lats"],
                        mode="markers",
                        marker=dict(size=14, color="rgba(0,0,0,0)"),
                        text=dem_hover["text"],
                        hovertemplate="%{text}<extra></extra>",
                        showlegend=False,
                        name="",
                    ))

                fig_zoom.update_layout(
                    **_map_layout(**mapbox_cfg),
                    height=440,
                    margin={"r": 0, "t": 10, "l": 0, "b": 0},
                    uirevision=map_county,  # preserve user zoom/pan unless county changes
                )
                st.plotly_chart(fig_zoom, use_container_width=True, config={"scrollZoom": True})

                if dem_img is not None and show_dem:
                    st.markdown(_dem_legend_html("Feet" if map_use_feet else "Metric"), unsafe_allow_html=True)
                elif dem_img is None and geom is not None:
                    st.warning("DEM file not found — outline only.")

            # ── Right column: population density map (yellow→red) ────────────
            if geom is not None:
                pop_img_count, pop_img_dens, pop_bounds, pop_hover, pop_dens_breaks, _pop_err = get_pop_overlay(geom.wkt, map_year)
            else:
                pop_img_count, pop_img_dens, pop_bounds, pop_hover, pop_dens_breaks, _pop_err = None, None, None, None, None, "No county geometry."
            _pop_bmap_map = {
                "Streets (OpenStreetMap)": "open-street-map",
                "Light (Carto)":           "carto-positron",
                "Dark (Carto)":            "carto-darkmatter",
            }
            with zoom_col3:
                st.markdown(f"**{map_county} — population density ({map_year})**")
                pd_sel, pd_bmap, pd_tog = st.columns([2, 1, 1])
                pop_dens_bstyle  = pd_sel.selectbox("Basemap", options=list(_pop_bmap_map.keys()), index=0, key="pop_dens_basemap_county", label_visibility="collapsed")
                show_dens_bmap   = pd_bmap.toggle("Basemap",  value=True, key="pop_dens_show_basemap_county")
                show_dens        = pd_tog.toggle("Population density",   value=True, key="show_dens_county")
                pop_dens_style   = _pop_bmap_map[pop_dens_bstyle] if show_dens_bmap else "white-bg"
                if pop_img_dens is None:
                    st.info(_pop_err or f"WorldPop raster for {map_year} not available.")
                else:
                    fig_dens = go.Figure()
                    fig_dens.add_trace(ScatterMapTrace(
                        lon=boundary_lons, lat=boundary_lats, mode="lines",
                        line=dict(color="black", width=2.5),
                        hoverinfo="skip", showlegend=False,
                    ))
                    if pop_hover:
                        fig_dens.add_trace(ScatterMapTrace(
                            lon=pop_hover["lons"], lat=pop_hover["lats"],
                            mode="markers",
                            marker=dict(size=14, color="rgba(0,0,0,0)"),
                            text=pop_hover["text"],
                            hovertemplate="%{text}<extra></extra>",
                            showlegend=False, name="",
                        ))
                    pw84, ps84, pe84, pn84 = pop_bounds
                    _dens_layers = [{
                        "sourcetype": "image",
                        "source": pop_img_dens,
                        "coordinates": [
                            [pw84, pn84], [pe84, pn84],
                            [pe84, ps84], [pw84, ps84],
                        ],
                        "opacity": 0.85,
                        "below": "traces",
                    }] if show_dens else []
                    fig_dens.update_layout(
                        **_map_layout(
                            style=pop_dens_style,
                            zoom=zoom_level,
                            center={"lat": center_lat, "lon": center_lon},
                            layers=_dens_layers,
                        ),
                        height=440,
                        margin={"r": 0, "t": 10, "l": 0, "b": 0},
                        uirevision=f"{map_county}_pop_dens",
                    )
                    st.plotly_chart(fig_dens, use_container_width=True, config={"scrollZoom": True})
                    if show_dens and pop_dens_breaks:
                        st.markdown(_pop_legend_html(pop_dens_breaks), unsafe_allow_html=True)

            # ── Elevation profile chart (below, full width) ───────────────────
            st.markdown(f"**{map_county} — elevation profile ({map_year})**")

            elev_profile = df_all[
                (df_all["Scope"]       == "County") &
                (df_all["Year"]        == map_year) &
                (df_all["County_Name"] == map_county)
            ].copy()
            elev_profile = to_display_bands(elev_profile, map_use_feet)
            elev_profile["Elev_Band"] = pd.Categorical(
                elev_profile["Elev_Band"], categories=map_band_order, ordered=True)
            elev_profile = elev_profile.sort_values("Elev_Band")

            fig_profile = go.Figure()
            for _, row in elev_profile.iterrows():
                color = map_band_colors.get(row["Elev_Band"], "#888888")
                fig_profile.add_trace(go.Bar(
                    x=[row["Elev_Band"]],
                    y=[row["Population"]],
                    marker_color=color,
                    marker_line_color="white",
                    marker_line_width=1.5,
                    name=str(row["Elev_Band"]),
                    hovertemplate=(
                        f"<b>{row['Elev_Band']}</b><br>"
                        f"Population: {row['Population']:,}<br>"
                        f"% of State: {row['Pct_of_State']:.2f}%<extra></extra>"
                    ),
                ))

            fig_profile.add_trace(go.Scatter(
                x=elev_profile["Elev_Band"].tolist(),
                y=elev_profile["Population"].tolist(),
                mode="lines",
                line=dict(color="rgba(60,60,60,0.6)", width=2, shape="spline"),
                fill="tozeroy",
                fillcolor="rgba(100,149,237,0.12)",
                showlegend=False,
                hoverinfo="skip",
            ))

            fig_profile.update_layout(
                title=f"Population by elevation — {map_county}",
                xaxis_title=f"Elevation ({map_unit_label})",
                yaxis_title="Population",
                showlegend=False,
                height=400,
                margin={"r": 10, "t": 50, "l": 10, "b": 50},
                plot_bgcolor="#f8f9fa",
                xaxis=dict(categoryorder="array", categoryarray=map_band_order),
            )
            _, _chart_mid, _ = st.columns([1, 2, 1])
            with _chart_mid:
                st.plotly_chart(fig_profile, use_container_width=True)

        # ══════════════════════════════════════════════════════════════════════
        # STATEWIDE DEM — shown when no county is selected
        # ══════════════════════════════════════════════════════════════════════
        elif map_county == "All counties":
            st.markdown("---")
            state_col1, state_col3 = st.columns(2)

            # ── Statewide DEM map ─────────────────────────────────────────────
            with state_col1:
                st.markdown("**Florida — elevation map (DEM)**")
                state_wkt = load_state_geometry_wkt()
                if state_wkt:
                    dem_img, dem_bounds, dem_hover = get_dem_overlay(state_wkt, "Feet" if map_use_feet else "Metric")

                    _basemap_map_state = {
                        "Streets (OpenStreetMap)": "open-street-map",
                        "Light (Carto)":           "carto-positron",
                        "Dark (Carto)":            "carto-darkmatter",
                    }
                    s_sel, s_bmap, s_dem = st.columns([2, 1, 1])
                    state_basemap_style = s_sel.selectbox(
                        "Basemap style", options=list(_basemap_map_state.keys()),
                        index=0, key="state_basemap_style", label_visibility="collapsed",
                    )
                    show_state_basemap = s_bmap.toggle("Basemap", value=True, key="state_show_basemap")
                    show_state_dem     = s_dem.toggle("DEM",     value=True, key="state_show_dem")

                    mapbox_style_state = _basemap_map_state[state_basemap_style] if show_state_basemap else "white-bg"
                    dem_opacity_state  = 0.78 if show_state_basemap else 1.0

                    fig_state = go.Figure()
                    for lons, lats in state_rings:
                        fig_state.add_trace(ScatterMapTrace(
                            lon=lons, lat=lats, mode="lines",
                            line=dict(color="black", width=2),
                            hoverinfo="skip", showlegend=False,
                        ))

                    mapbox_cfg_state = dict(
                        style=mapbox_style_state,
                        zoom=5.5,
                        center={"lat": 27.8, "lon": -81.5},
                    )
                    if dem_img is not None and show_state_dem:
                        w84, s84, e84, n84 = dem_bounds
                        mapbox_cfg_state["layers"] = [{
                            "sourcetype": "image",
                            "source": dem_img,
                            "coordinates": [
                                [w84, n84], [e84, n84], [e84, s84], [w84, s84],
                            ],
                            "opacity": dem_opacity_state,
                            "below": "traces",
                        }]

                    if dem_hover is not None and show_state_dem:
                        fig_state.add_trace(ScatterMapTrace(
                            lon=dem_hover["lons"], lat=dem_hover["lats"],
                            mode="markers",
                            marker=dict(size=14, color="rgba(0,0,0,0)"),
                            text=dem_hover["text"],
                            hovertemplate="%{text}<extra></extra>",
                            showlegend=False, name="",
                        ))

                    fig_state.update_layout(
                        **_map_layout(**mapbox_cfg_state),
                        height=480,
                        margin={"r": 0, "t": 10, "l": 0, "b": 0},
                        uirevision="state_dem",
                    )
                    st.plotly_chart(fig_state, use_container_width=True, config={"scrollZoom": True})

                    if dem_img is not None and show_state_dem:
                        st.markdown(_dem_legend_html("Feet" if map_use_feet else "Metric"), unsafe_allow_html=True)
                    elif dem_img is None:
                        st.warning("DEM file not found — outline only.")

            # ── Right column: statewide population density ────────────────────
            _pop_bmap_map_s = {
                "Streets (OpenStreetMap)": "open-street-map",
                "Light (Carto)":           "carto-positron",
                "Dark (Carto)":            "carto-darkmatter",
            }
            if state_wkt:
                pop_img_count_s, pop_img_dens_s, pop_bounds_s, pop_hover_s, pop_dens_breaks_s, _pop_err_s = get_pop_overlay(state_wkt, map_year)
            else:
                pop_img_count_s, pop_img_dens_s, pop_bounds_s, pop_hover_s, pop_dens_breaks_s, _pop_err_s = None, None, None, None, None, "State boundary shapefile not found."

            with state_col3:
                st.markdown(f"**Florida — population density ({map_year})**")
                pds_sel, pds_bmap, pds_tog = st.columns([2, 1, 1])
                pop_dens_bstyle_s  = pds_sel.selectbox("Basemap", options=list(_pop_bmap_map_s.keys()), index=0, key="pop_dens_basemap_state", label_visibility="collapsed")
                show_dens_bmap_s   = pds_bmap.toggle("Basemap",  value=True, key="pop_dens_show_basemap_state")
                show_dens_s        = pds_tog.toggle("Population density",   value=True, key="show_dens_state")
                pop_dens_style_s   = _pop_bmap_map_s[pop_dens_bstyle_s] if show_dens_bmap_s else "white-bg"
                if pop_img_dens_s is None:
                    st.info(_pop_err_s or f"WorldPop raster for {map_year} not available.")
                else:
                    fig_dens_s = go.Figure()
                    for lons, lats in state_rings:
                        fig_dens_s.add_trace(ScatterMapTrace(
                            lon=lons, lat=lats, mode="lines",
                            line=dict(color="black", width=2),
                            hoverinfo="skip", showlegend=False,
                        ))
                    if pop_hover_s:
                        fig_dens_s.add_trace(ScatterMapTrace(
                            lon=pop_hover_s["lons"], lat=pop_hover_s["lats"],
                            mode="markers",
                            marker=dict(size=14, color="rgba(0,0,0,0)"),
                            text=pop_hover_s["text"],
                            hovertemplate="%{text}<extra></extra>",
                            showlegend=False, name="",
                        ))
                    pw84s, ps84s, pe84s, pn84s = pop_bounds_s
                    _dens_layers_s = [{
                        "sourcetype": "image",
                        "source": pop_img_dens_s,
                        "coordinates": [
                            [pw84s, pn84s], [pe84s, pn84s],
                            [pe84s, ps84s], [pw84s, ps84s],
                        ],
                        "opacity": 0.85,
                        "below": "traces",
                    }] if show_dens_s else []
                    fig_dens_s.update_layout(
                        **_map_layout(
                            style=pop_dens_style_s,
                            zoom=5.5,
                            center={"lat": 27.8, "lon": -81.5},
                            layers=_dens_layers_s,
                        ),
                        height=480,
                        margin={"r": 0, "t": 10, "l": 0, "b": 0},
                        uirevision="state_pop_dens",
                    )
                    st.plotly_chart(fig_dens_s, use_container_width=True, config={"scrollZoom": True})
                    if show_dens_s and pop_dens_breaks_s:
                        st.markdown(_pop_legend_html(pop_dens_breaks_s), unsafe_allow_html=True)

            # ── Statewide elevation profile chart (below, full width) ─────────
            st.markdown(f"**Florida — elevation profile ({map_year})**")

            elev_profile_state = df_all[
                (df_all["Scope"] == "Statewide") &
                (df_all["Year"]  == map_year)
            ].copy()
            elev_profile_state = to_display_bands(elev_profile_state, map_use_feet)
            elev_profile_state["Elev_Band"] = pd.Categorical(
                elev_profile_state["Elev_Band"], categories=map_band_order, ordered=True)
            elev_profile_state = elev_profile_state.sort_values("Elev_Band")

            fig_state_profile = go.Figure()
            for _, row in elev_profile_state.iterrows():
                color = map_band_colors.get(row["Elev_Band"], "#888888")
                fig_state_profile.add_trace(go.Bar(
                    x=[row["Elev_Band"]],
                    y=[row["Population"]],
                    marker_color=color,
                    marker_line_color="white",
                    marker_line_width=1.5,
                    name=str(row["Elev_Band"]),
                    hovertemplate=(
                        f"<b>{row['Elev_Band']}</b><br>"
                        f"Population: {row['Population']:,}<br>"
                        f"% of State: {row['Pct_of_State']:.2f}%<extra></extra>"
                    ),
                ))

            fig_state_profile.add_trace(go.Scatter(
                x=elev_profile_state["Elev_Band"].tolist(),
                y=elev_profile_state["Population"].tolist(),
                mode="lines",
                line=dict(color="rgba(60,60,60,0.6)", width=2, shape="spline"),
                fill="tozeroy",
                fillcolor="rgba(100,149,237,0.12)",
                showlegend=False,
                hoverinfo="skip",
            ))

            fig_state_profile.update_layout(
                title=f"Population by elevation — Florida ({map_year})",
                xaxis_title=f"Elevation ({map_unit_label})",
                yaxis_title="Population",
                showlegend=False,
                height=400,
                margin={"r": 10, "t": 50, "l": 10, "b": 50},
                plot_bgcolor="#f8f9fa",
                xaxis=dict(categoryorder="array", categoryarray=map_band_order),
            )
            _, _state_chart_mid, _ = st.columns([1, 2, 1])
            with _state_chart_mid:
                st.plotly_chart(fig_state_profile, use_container_width=True)

        # ══════════════════════════════════════════════════════════════════════
        # DOWNLOAD SECTION
        # ══════════════════════════════════════════════════════════════════════
        st.markdown("---")
        st.markdown("### Download data")
        dl_col1, dl_col2, dl_col3 = st.columns(3)

        # 1. Selected county — all years
        with dl_col1:
            if map_county != "All counties":
                dl_county = df_all[
                    (df_all["Scope"]       == "County") &
                    (df_all["County_Name"] == map_county)
                ][["Year", "County_GEOID", "County_Name",
                   "Elev_Band", "Elev_Min_m", "Elev_Max_m",
                   "Population", "Pct_of_State"]].sort_values(["Year", "Elev_Min_m"])
                dl_county = to_display_bands(dl_county, use_feet)
                dl_county = dl_county.rename(columns={"County_GEOID": "GEOID"})
                fname = f"{map_county.replace(' ', '_').replace('.', '')}_elevation_{unit_key.lower()}_2010_2025.csv"
                st.download_button(
                    label=f"County: {map_county} (all years)",
                    data=dl_county.to_csv(index=False).encode("utf-8"),
                    file_name=fname,
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.info("Select a county to enable county download.")

        # 2. All counties — selected year & band
        with dl_col2:
            dl_year_band = df_all[
                (df_all["Scope"] == "County") &
                (df_all["Year"]  == map_year)
            ]
            if map_band != "All elevations":
                dl_year_band = dl_year_band[dl_year_band["Elev_Band"] == to_query_band(map_band, use_feet)]
            dl_year_band = dl_year_band[
                ["County_GEOID", "County_Name", "Elev_Band",
                 "Elev_Min_m", "Elev_Max_m", "Population", "Pct_of_State"]
            ].sort_values(["County_Name", "Elev_Min_m"])
            dl_year_band = to_display_bands(dl_year_band, use_feet)
            dl_year_band = dl_year_band.rename(columns={"County_GEOID": "GEOID"})
            band_slug = band_title.replace(" ", "_").replace(">", "gt").replace("/", "-")
            st.download_button(
                label=f"All counties — {map_year} / {band_title}",
                data=dl_year_band.to_csv(index=False).encode("utf-8"),
                file_name=f"florida_all_counties_{map_year}_{band_slug}_{unit_key.lower()}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        # 3. Full dataset
        with dl_col3:
            dl_full = df_all[
                ["Year", "Scope", "County_GEOID", "County_Name",
                 "Elev_Band", "Elev_Min_m", "Elev_Max_m",
                 "Population", "Pct_of_State"]
            ].sort_values(["Year", "County_Name", "Elev_Min_m"])
            dl_full = to_display_bands(dl_full, use_feet)
            dl_full = dl_full.rename(columns={"County_GEOID": "GEOID", "Scope": "LEVEL"})
            st.download_button(
                label=f"Full dataset ({unit_key}, 2010–2025)",
                data=dl_full.to_csv(index=False).encode("utf-8"),
                file_name=f"florida_population_by_elevation_{unit_key.lower()}_2010_2025.csv",
                mime="text/csv",
                use_container_width=True,
            )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Sea Level Rise
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Sea Level Rise — Flood Risk")

    slr_col1, slr_col2 = st.columns([3, 1])

    with slr_col2:
        slr_area = st.selectbox(
            "County / Statewide", county_options, key="slr_area",
        )
        slr_year = st.selectbox(
            "Year", all_years, index=len(all_years) - 1, key="slr_year",
        )

        esl_df  = load_esl_data()
        tide_df = load_tide_datums()
        esl_available = esl_df is not None and tide_df is not None

        tide_available    = tide_df is not None
        _slr_mode_options = []
        if tide_available:
            _slr_mode_options += ["MHHW (Mean Higher High Water)", "MHW (Mean High Water)", "MSL (Mean Sea Level)"]
        if esl_available:
            _slr_mode_options.append("Extreme sea level (tide + storm surge)")
        _slr_mode_options.append("Custom level (m NAVD88)")
        slr_mode = st.radio("Flood scenario", _slr_mode_options, key="slr_mode")
        if not tide_available:
            st.caption("Tide data not found — only custom level available.")

        # Read unit toggle first (default Feet) so slider range/labels are correct
        slr_use_meters = st.session_state.get("slr_unit_toggle", False)
        slr_use_feet   = not slr_use_meters
        slr_band_order = BAND_ORDER_FT if slr_use_feet else BAND_ORDER_M
        slr_unit_label = "elevation above MSL (ft)" if slr_use_feet else "elevation above MSL (m)"

        slr_extra_m = 0.0   # additional rise on top of tidal datum (metres)

        if slr_mode == "Custom level (m NAVD88)":
            if slr_use_feet:
                slr_ft    = st.slider("Flood level (ft NAVD88)", 0.0, 65.0, 3.0, 0.5, key="slr_slider")
                slr_m     = slr_ft / 3.28084
                slr_label = f"{slr_ft:.1f} ft NAVD88"
            else:
                slr_m     = st.slider("Flood level (m NAVD88)", 0.0, 20.0, 1.0, 0.1, key="slr_slider")
                slr_label = f"{slr_m:.2f} m NAVD88"
        elif slr_mode == "Extreme sea level (tide + storm surge)":
            esl_method_label = st.selectbox(
                "Storm-tide method", list(ESL_METHODS.keys()), index=2, key="esl_method",
            )
            esl_stat_label = st.selectbox(
                "Estimate", list(ESL_STATS.keys()), index=0, key="esl_stat",
            )
            esl_rp = st.slider(
                "Return period (years)", 2, 1000, 100, key="esl_rp",
                help="How often a storm tide of this height is expected to occur, on average.",
            )
            slr_m, slr_label = None, None  # resolved after geometry
        else:
            # MHHW, MHW, or MSL — datum resolved after geometry; extra rise chosen here
            _datum_short = "MHHW" if "MHHW" in slr_mode else ("MSL" if "MSL" in slr_mode else "MHW")
            if slr_use_feet:
                _extra_ft   = st.slider(
                    f"SLR above {_datum_short} (ft)", 0.0, 10.0, 0.0, 0.5,
                    key="slr_extra_ft",
                    help=f"Additional sea level rise on top of the {_datum_short} tidal datum.",
                )
                slr_extra_m = _extra_ft / 3.28084
            else:
                slr_extra_m = st.slider(
                    f"SLR above {_datum_short} (m)", 0.0, 3.0, 0.0, 0.1,
                    key="slr_extra_m",
                    help=f"Additional sea level rise on top of the {_datum_short} tidal datum.",
                )
            slr_m, slr_label = None, None

        # Unit toggle — for tidal datum / ESL modes where the level is computed
        if slr_mode != "Custom level (m NAVD88)":
            st.caption("Units for the resulting flood level, shown below:")
        u_left, u_mid, u_right = st.columns([2, 1, 2])
        u_left.markdown("<div style='text-align:right;padding-top:6px;font-size:0.9rem;'>Feet</div>", unsafe_allow_html=True)
        u_mid.toggle("", value=slr_use_meters, key="slr_unit_toggle", label_visibility="collapsed")
        u_right.markdown("<div style='padding-top:6px;font-size:0.9rem;'>Meters</div>", unsafe_allow_html=True)

        _slr_basemap_map = {
            "Streets (OpenStreetMap)": "open-street-map",
            "Light (Carto)":           "carto-positron",
            "Dark (Carto)":            "carto-darkmatter",
        }
        slr_basemap_style = st.selectbox(
            "Basemap", options=list(_slr_basemap_map.keys()), index=0, key="slr_basemap",
        )

    # ── Get geometry ─────────────────────────────────────────────────────────
    if slr_area == "Florida (Statewide)":
        slr_geom_wkt = load_state_geometry_wkt()
        slr_center   = {"lat": 27.8, "lon": -81.5}
        slr_zoom     = 5.5
    else:
        slr_geoid = df_all[
            (df_all["Scope"] == "County") &
            (df_all["County_Name"] == slr_area)
        ]["County_GEOID"].iloc[0] if not df_all[
            (df_all["Scope"] == "County") &
            (df_all["County_Name"] == slr_area)
        ].empty else None

        slr_feat = [f for f in fl_geojson["features"]
                    if f["properties"]["GEOID10"] == slr_geoid] if (slr_geoid and fl_geojson) else []
        if slr_feat:
            slr_geom     = shape(slr_feat[0]["geometry"])
            slr_geom_wkt = slr_geom.wkt
            slr_center   = {"lat": slr_geom.centroid.y, "lon": slr_geom.centroid.x}
            minx, miny, maxx, maxy = slr_geom.bounds
            max_span = max(maxx - minx, maxy - miny)
            slr_zoom = max(6, min(10, round(8.0 - max_span * 6)))
        else:
            slr_geom_wkt = None

    # ── Resolve tidal datum / ESL scenario to an absolute NAVD88 elevation ───────
    slr_station_info = None
    _datum_zero_warning = None  # set to datum name string when station reports 0/missing datum
    _slr_baseline_m = 0.0       # lower bound for red pixels (tidal floor handled inside get_flood_overlay)
    if slr_m is None and slr_geom_wkt is not None:
        _nearest_station = _nearest_row(tide_df, "Lat", "Lon", slr_center["lat"], slr_center["lon"])
        _msl_navd88      = float(_nearest_station["MSL"])
        _dist_km         = _haversine_km(slr_center["lat"], slr_center["lon"],
                                          _nearest_station["Lat"], _nearest_station["Lon"])

        if slr_mode == "MHHW (Mean Higher High Water)":
            _datum_m = float(_nearest_station["MHHW"])
            if not np.isfinite(_datum_m) or _datum_m == 0.0:
                slr_m = 0.0
                slr_label = "MHHW datum is 0 / missing — no flood overlay"
                _datum_zero_warning = "MHHW"
            else:
                slr_m     = _datum_m + slr_extra_m
                slr_ft    = slr_m * 3.28084
                _extra_ft = slr_extra_m * 3.28084
                if slr_extra_m > 0:
                    slr_label = (
                        f"MHHW + {_extra_ft:.1f} ft SLR — {slr_m:.2f} m / {slr_ft:.1f} ft NAVD88"
                        if slr_use_feet else
                        f"MHHW + {slr_extra_m:.2f} m SLR — {slr_m:.2f} m / {slr_ft:.1f} ft NAVD88"
                    )
                else:
                    slr_label = f"MHHW — {slr_m:.2f} m / {slr_ft:.1f} ft NAVD88"

        elif slr_mode == "MHW (Mean High Water)":
            _datum_m = float(_nearest_station["MHW"])
            if not np.isfinite(_datum_m) or _datum_m == 0.0:
                slr_m = 0.0
                slr_label = "MHW datum is 0 / missing — no flood overlay"
                _datum_zero_warning = "MHW"
            else:
                slr_m     = _datum_m + slr_extra_m
                slr_ft    = slr_m * 3.28084
                _extra_ft = slr_extra_m * 3.28084
                if slr_extra_m > 0:
                    slr_label = (
                        f"MHW + {_extra_ft:.1f} ft SLR — {slr_m:.2f} m / {slr_ft:.1f} ft NAVD88"
                        if slr_use_feet else
                        f"MHW + {slr_extra_m:.2f} m SLR — {slr_m:.2f} m / {slr_ft:.1f} ft NAVD88"
                    )
                else:
                    slr_label = f"MHW — {slr_m:.2f} m / {slr_ft:.1f} ft NAVD88"

        elif slr_mode == "MSL (Mean Sea Level)":
            _datum_m = float(_nearest_station["MSL"])
            if not np.isfinite(_datum_m) or _datum_m == 0.0:
                slr_m = 0.0
                slr_label = "MSL datum is 0 / missing — no flood overlay"
                _datum_zero_warning = "MSL"
            else:
                slr_m     = _datum_m + slr_extra_m
                slr_ft    = slr_m * 3.28084
                _extra_ft = slr_extra_m * 3.28084
                if slr_extra_m > 0:
                    slr_label = (
                        f"MSL + {_extra_ft:.1f} ft SLR — {slr_m:.2f} m / {slr_ft:.1f} ft NAVD88"
                        if slr_use_feet else
                        f"MSL + {slr_extra_m:.2f} m SLR — {slr_m:.2f} m / {slr_ft:.1f} ft NAVD88"
                    )
                else:
                    slr_label = f"MSL — {slr_m:.2f} m / {slr_ft:.1f} ft NAVD88"

        elif slr_mode == "Extreme sea level (tide + storm surge)":
            _esl_method    = ESL_METHODS[esl_method_label]
            _esl_stat      = ESL_STATS[esl_stat_label]
            _esl_col       = f"esl_{_esl_method}_{_esl_stat}"
            _esl_rows      = esl_df[esl_df["return_period"] == esl_rp]
            _nearest_site  = _nearest_row(_esl_rows, "lat", "lon", slr_center["lat"], slr_center["lon"])
            _esl_above_msl = float(_nearest_site[_esl_col])
            slr_m     = _esl_above_msl + _msl_navd88
            slr_ft    = slr_m * 3.28084
            slr_label = f"{esl_rp}-yr {esl_method_label} ({esl_stat_label}) — {slr_m:.2f} m / {slr_ft:.1f} ft NAVD88"

        slr_station_info = {
            "name":    _nearest_station["StationName"],
            "dist_km": _dist_km,
            "datums":  {
                k: float(_nearest_station[k])
                for k in ["MHHW", "MHW", "MTL", "MSL", "DTL", "MLW", "MLLW"]
                if k in _nearest_station.index and pd.notna(_nearest_station[k])
            },
        }
    if slr_m is None:
        slr_m, slr_label = 0.0, "0.0 m (no station data available)"
        _datum_zero_warning = None

    _scenario_desc = slr_label

    if slr_mode != "Custom level (m NAVD88)":
        slr_ft = slr_m * 3.28084
        slr_col2.metric(
            "Flood level (NAVD88)",
            f"{slr_ft:.1f} ft" if slr_use_feet else f"{slr_m:.2f} m",
            help="Water level in NAVD88 used for the flood connectivity analysis.",
        )

    # ── Flood map ─────────────────────────────────────────────────────────────
    with slr_col1:
        if slr_geom_wkt is None:
            st.warning("Could not load geometry for selected area.")
        else:
            if _datum_zero_warning:
                st.warning(
                    f"The nearest tide station reports **{_datum_zero_warning} = 0 m** "
                    f"(datum likely missing from station record). "
                    f"Red flood coloring is suppressed — only areas already below sea level are shown in blue."
                )
            flood_img, flood_bounds = get_flood_overlay(slr_geom_wkt, slr_m, _slr_baseline_m)

            fig_slr = go.Figure()
            # Dummy trace — forces Plotly to render as mapbox instead of cartesian
            fig_slr.add_trace(ScatterMapTrace(
                lon=[], lat=[], mode="markers",
                showlegend=False, hoverinfo="skip",
            ))
            # State/county boundary outline
            for lons, lats in state_rings:
                fig_slr.add_trace(ScatterMapTrace(
                    lon=lons, lat=lats, mode="lines",
                    line=dict(color="black", width=1.5),
                    hoverinfo="skip", showlegend=False,
                ))
            mapbox_cfg_slr = dict(
                style=_slr_basemap_map[slr_basemap_style],
                zoom=slr_zoom,
                center=slr_center,
            )
            if flood_img is not None:
                w84, s84, e84, n84 = flood_bounds
                mapbox_cfg_slr["layers"] = [{
                    "sourcetype": "image",
                    "source": flood_img,
                    "coordinates": [
                        [w84, n84], [e84, n84], [e84, s84], [w84, s84],
                    ],
                    "opacity": 1.0,
                    "below": "traces",
                }]
            elif flood_img is None and not os.path.exists(HYDRO_CONNECT_PATH):
                if _is_lfs_pointer_stub(HYDRO_CONNECT_PATH):
                    st.warning("Hydro-connectivity raster is a Git LFS pointer stub — run `git lfs pull` in the Codespace to download the real file.")
                else:
                    st.warning("Hydro-connectivity raster not found — flood overlay unavailable.")

            fig_slr.update_layout(
                **_map_layout(**mapbox_cfg_slr),
                height=520,
                margin={"r": 0, "t": 10, "l": 0, "b": 0},
                uirevision=f"{slr_area}_{slr_m}",
            )
            st.plotly_chart(fig_slr, use_container_width=True, config={"scrollZoom": True})

            # Legend
            st.markdown(
                '<span style="display:inline-block;width:14px;height:14px;background:#DC0000;'
                'border-radius:2px;margin-right:4px;vertical-align:middle;"></span>'
                f'<small>Flooded at {_scenario_desc}</small>',
                unsafe_allow_html=True,
            )

            if slr_station_info is not None:
                st.caption(
                    f"Nearest tide station: **{slr_station_info['name']}** "
                    f"({slr_station_info['dist_km']:.0f} km away)"
                )
                if slr_station_info["datums"]:
                    _dtm = slr_station_info["datums"]
                    _datum_df = pd.DataFrame({
                        "Datum": list(_dtm.keys()),
                        "m (NAVD88)":  [f"{v:+.3f}" for v in _dtm.values()],
                        "ft (NAVD88)": [f"{v * 3.28084:+.3f}" for v in _dtm.values()],
                    })
                    st.dataframe(_datum_df, use_container_width=True, hide_index=True)

    # ── Population at risk — computed pixel-by-pixel from hydro-connectivity + population raster ──
    st.markdown("---")
    st.markdown(f"**Population at risk — {slr_area} ({slr_year}) at {_scenario_desc}**")

    _raster_pop_at_risk, _raster_pop_total = (
        compute_population_at_risk(slr_geom_wkt, slr_year, slr_m)
        if slr_geom_wkt is not None else (None, None)
    )

    if _raster_pop_at_risk is not None:
        at_risk_pop   = _raster_pop_at_risk
        total_pop_slr = _raster_pop_total
        _risk_source  = "computed directly from the hydro-connectivity and population rasters, pixel by pixel"
    else:
        scope_slr = "Statewide" if slr_area == "Florida (Statewide)" else "County"
        at_risk_df = df_all[
            (df_all["Scope"] == scope_slr) &
            (df_all["Year"]  == slr_year)
        ].copy()
        if scope_slr == "County":
            at_risk_df = at_risk_df[at_risk_df["County_Name"] == slr_area]
        at_risk_pop   = at_risk_df[at_risk_df["Elev_Max_m"] <= slr_m]["Population"].sum()
        total_pop_slr = at_risk_df["Population"].sum()
        _risk_source  = "estimated from pre-aggregated elevation bands (raster data unavailable)"
    pct_at_risk = (at_risk_pop / total_pop_slr * 100) if total_pop_slr > 0 else 0

    r1, r2, r3 = st.columns(3)
    r1.metric("Population at risk", f"{at_risk_pop:,.0f}")
    r2.metric("Total population",   f"{total_pop_slr:,.0f}")
    r3.metric("% at risk",          f"{pct_at_risk:.1f}%")
    st.caption(f"Population at risk is {_risk_source}.")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — Infrastructure
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    st.subheader("Florida Infrastructure Layers")

    infra_map_col, infra_ctrl_col = st.columns([3, 1])

    with infra_ctrl_col:
        infra_area = st.selectbox("County / Statewide", county_options, key="infra_area")
        _infra_bmap_opts = {
            "Streets (OpenStreetMap)": "open-street-map",
            "Light (Carto)":           "carto-positron",
            "Dark (Carto)":            "carto-darkmatter",
        }
        _infra_bmap_keys = list(_infra_bmap_opts.keys())
        _infra_bmap_default = _infra_bmap_keys.index("Streets (OpenStreetMap)")
        infra_bmap_style = st.selectbox(
            "Basemap", _infra_bmap_keys,
            index=_infra_bmap_default, key="infra_bmap",
        )
        show_infra_dem = st.toggle("Elevation (DEM)", value=True, key="infra_show_dem")
        infra_dem_unit = st.radio("DEM unit", ["Feet (ft)", "Metric (m)"],
                                  horizontal=True, key="infra_dem_unit")
        _infra_dem_unit_k = "Feet" if infra_dem_unit == "Feet (ft)" else "Metric"

        st.markdown("---")

        # Layer checkboxes grouped by category
        _layer_groups = {}
        for _ln, _lcfg in INFRA_LAYERS.items():
            _layer_groups.setdefault(_lcfg["group"], []).append(_ln)

        active_infra_layers = []
        for _grp, _lnames in _layer_groups.items():
            _expanded = _grp in ("Transportation", "Emergency Facilities")
            with st.expander(f"**{_grp}**", expanded=_expanded):
                for _ln in _lnames:
                    _lcfg = INFRA_LAYERS[_ln]
                    _checked = st.checkbox(
                        _ln,
                        key=f"infra_{_ln.replace(' ', '_')}",
                    )
                    if _checked:
                        active_infra_layers.append(_ln)

    with infra_map_col:
        # Map viewport
        if infra_area == "Florida (Statewide)":
            _ic = {"lat": 27.8, "lon": -81.5}
            _iz = 5.5
            _cf = None
            _cb = None
            _ifeats = []
        else:
            _igid = df_all[
                (df_all["Scope"] == "County") & (df_all["County_Name"] == infra_area)
            ]["County_GEOID"]
            _igid = _igid.iloc[0] if not _igid.empty else None
            _ifeats = [f for f in fl_geojson["features"]
                       if f["properties"]["GEOID10"] == _igid] if (_igid and fl_geojson) else []
            if _ifeats:
                _igeom = shape(_ifeats[0]["geometry"])
                _ic = {"lat": _igeom.centroid.y, "lon": _igeom.centroid.x}
                _ibx, _iby, _ibxx, _ibyy = _igeom.bounds
                _iz = max(6, min(10, round(8.0 - max(_ibxx - _ibx, _ibyy - _iby) * 6)))
                _cf = infra_area
                _cb = (_ibx, _iby, _ibxx, _ibyy)
            else:
                _ic = {"lat": 27.8, "lon": -81.5}
                _iz = 5.5
                _cf = infra_area
                _cb = None

        # DEM overlay for selected area
        _infra_dem_img = _infra_dem_bounds = None
        if show_infra_dem and os.path.exists(DEM_PATH):
            _dem_wkt_infra = None
            if infra_area == "Florida (Statewide)":
                _dem_wkt_infra = load_state_geometry_wkt()
            elif _ifeats:
                _dem_wkt_infra = _igeom.wkt
            if _dem_wkt_infra:
                try:
                    _infra_dem_img, _infra_dem_bounds, _ = get_dem_overlay(_dem_wkt_infra, _infra_dem_unit_k)
                except Exception:
                    _infra_dem_img = _infra_dem_bounds = None

        fig_infra = go.Figure()

        # State boundary outline
        for _bl, _bla in state_rings:
            fig_infra.add_trace(ScatterMapTrace(
                lon=_bl, lat=_bla, mode="lines",
                line=dict(color="black", width=1),
                hoverinfo="skip", showlegend=False,
            ))

        # County boundary highlight (thicker gold outline)
        if infra_area != "Florida (Statewide)" and _ifeats:
            if _igeom.geom_type == "MultiPolygon":
                _cb_lons, _cb_lats = [], []
                for _poly in _igeom.geoms:
                    _cc = list(_poly.exterior.coords)
                    _cb_lons += [c[0] for c in _cc] + [None]
                    _cb_lats += [c[1] for c in _cc] + [None]
            else:
                _cc = list(_igeom.exterior.coords)
                _cb_lons = [c[0] for c in _cc]
                _cb_lats = [c[1] for c in _cc]
            fig_infra.add_trace(ScatterMapTrace(
                lon=_cb_lons, lat=_cb_lats, mode="lines",
                line=dict(color="gold", width=3),
                hoverinfo="skip", showlegend=False,
            ))

        _summary_rows = []

        for _ln in active_infra_layers:
            _lcfg  = INFRA_LAYERS[_ln]
            _simp  = _lcfg.get("simplify", 0.0)
            _gdf, _err = load_infra_layer(_resolve_layer_path(_lcfg), simplify_tol=_simp)

            if _gdf is None:
                if _err and not _lcfg.get("optional"):
                    st.warning(f"**{_ln}**: {_err}")
                continue
            if _gdf.empty:
                continue

            # County filter — clip to exact county polygon, fall back to bbox
            _fgdf = _gdf
            if _cf:
                if _ifeats:
                    try:
                        _fgdf = gpd.clip(_gdf, _igeom)
                    except Exception:
                        _fgdf = _gdf.cx[_cb[0]:_cb[2], _cb[1]:_cb[3]] if _cb else _gdf
                elif _cb:
                    _fgdf = _gdf.cx[_cb[0]:_cb[2], _cb[1]:_cb[3]]

            if _fgdf.empty:
                _summary_rows.append({"Layer": _ln, "Features": 0})
                continue

            if _lcfg.get("is_line"):
                # Line geometry → render as Scattermapbox lines
                _all_lons, _all_lats = [], []
                for _geom in _fgdf.geometry:
                    if _geom is None or _geom.is_empty:
                        continue
                    _segs = _geom.geoms if _geom.geom_type.startswith("Multi") else [_geom]
                    for _seg in _segs:
                        try:
                            _coords = list(_seg.coords)
                            _all_lons.extend([c[0] for c in _coords] + [None])
                            _all_lats.extend([c[1] for c in _coords] + [None])
                        except Exception:
                            pass
                if _all_lons:
                    fig_infra.add_trace(ScatterMapTrace(
                        lon=_all_lons, lat=_all_lats, mode="lines",
                        line=dict(color=_lcfg["color"], width=1.5),
                        name=_ln,
                        showlegend=True, hoverinfo="skip",
                    ))
                _summary_rows.append({"Layer": _ln, "Features": len(_fgdf)})

            else:
                # Point / polygon → use centroid for marker position
                _pts = _fgdf.copy()
                _pts["_lon"] = _pts.geometry.apply(lambda g: g.centroid.x if g and not g.is_empty else None)
                _pts["_lat"] = _pts.geometry.apply(lambda g: g.centroid.y if g and not g.is_empty else None)
                _pts = _pts.dropna(subset=["_lon", "_lat"])
                if _pts.empty:
                    continue

                _htexts = _infra_hover_texts(_pts)
                fig_infra.add_trace(ScatterMapTrace(
                    lon=_pts["_lon"].tolist(),
                    lat=_pts["_lat"].tolist(),
                    mode="markers",
                    marker=dict(size=8, color=_lcfg["color"], opacity=0.85),
                    text=_htexts,
                    hovertemplate="%{text}<extra></extra>",
                    name=_ln,
                    showlegend=True,
                ))
                _summary_rows.append({"Layer": _ln, "Features": len(_pts)})

        _infra_mapbox_layers = []
        if _infra_dem_img is not None:
            _dw, _ds, _de, _dn = _infra_dem_bounds
            _infra_mapbox_layers = [{
                "sourcetype": "image",
                "source": _infra_dem_img,
                "coordinates": [[_dw, _dn], [_de, _dn], [_de, _ds], [_dw, _ds]],
                "opacity": 0.65,
                "below": "traces",
            }]

        fig_infra.update_layout(
            **_map_layout(
                style=_infra_bmap_opts[infra_bmap_style],
                zoom=_iz,
                center=_ic,
                layers=_infra_mapbox_layers,
            ),
            height=680,
            margin={"r": 0, "t": 10, "l": 0, "b": 0},
            legend=dict(
                yanchor="top", y=0.98, xanchor="left", x=0.01,
                bgcolor="rgba(255,255,255,0.82)",
                font=dict(size=12),
            ),
            uirevision=f"infra_{infra_area}",
        )
        st.plotly_chart(fig_infra, use_container_width=True, config={"scrollZoom": True})

        if _summary_rows:
            st.markdown(f"**Visible layers — feature counts ({infra_area})**")
            st.dataframe(
                pd.DataFrame(_summary_rows),
                use_container_width=False, hide_index=True,
            )
        elif not active_infra_layers:
            st.info("Select one or more layers from the panel on the right to display them on the map.")

        if _infra_dem_img is not None:
            st.markdown(_dem_legend_html(_infra_dem_unit_k), unsafe_allow_html=True)

        # Note about optional layers that need local data
        _missing_optional = [
            _ln
            for _ln in active_infra_layers
            if INFRA_LAYERS[_ln].get("optional") and not os.path.exists(INFRA_LAYERS[_ln]["path"])
        ]
        if _missing_optional:
            st.caption(
                f"⚠ Not available without local data: {', '.join(_missing_optional)}. "
                "These layers require the E: drive dataset."
            )

    # ── Elevation profile — full-width below map columns ───────────────────────
    # Include ALL active layers (line layers use feature centroids for elevation)
    if active_infra_layers and os.path.exists(DEM_PATH):
        st.markdown("---")
        st.subheader("Features by Elevation Band")

        _use_ft     = _infra_dem_unit_k == "Feet"
        _e_band_ord = BAND_ORDER_FT  if _use_ft else BAND_ORDER_M
        _e_band_col = BAND_COLORS_FT if _use_ft else BAND_COLORS_M
        _e_axis_lbl = "elevation above MSL (ft)" if _use_ft else "elevation above MSL (m)"

        _bbox_tuple = tuple(_cb) if _cb else None
        _county_wkt_elev = _igeom.wkt if _ifeats else None
        _elev_rows  = []

        for _ln in active_infra_layers:
            _lcfg = INFRA_LAYERS[_ln]
            _edf  = _infra_elev_bands(_resolve_layer_path(_lcfg), _lcfg.get("simplify", 0.0),
                                      _county_wkt_elev, _bbox_tuple)
            if _edf is None or _edf.empty:
                continue
            _edf = _edf.copy()
            if _use_ft:
                _edf["_band"] = _edf["_band"].map(BAND_MAP_M_TO_FT)
            for _bnd, _cnt in _edf["_band"].value_counts().items():
                _elev_rows.append({"Layer": _ln, "Elev_Band": _bnd,
                                   "Count": int(_cnt), "_color": _lcfg["color"]})

        if _elev_rows:
            _elev_df    = pd.DataFrame(_elev_rows)
            _lyr_colors = {r["Layer"]: r["_color"] for r in _elev_rows}
            _elev_df["Elev_Band"] = pd.Categorical(
                _elev_df["Elev_Band"], categories=_e_band_ord, ordered=True)
            _elev_df = _elev_df.sort_values("Elev_Band")
            _unique_layers = list(dict.fromkeys(r["Layer"] for r in _elev_rows))

            if len(_unique_layers) == 1:
                # Single layer — color bars by elevation band
                fig_elev = px.bar(
                    _elev_df, x="Elev_Band", y="Count",
                    color="Elev_Band", color_discrete_map=_e_band_col,
                    labels={"Elev_Band": _e_axis_lbl, "Count": "Feature count"},
                    category_orders={"Elev_Band": _e_band_ord},
                )
                fig_elev.update_layout(height=400, showlegend=False,
                                       margin={"t": 20, "b": 10})
                st.plotly_chart(fig_elev, use_container_width=True)
            else:
                # Multiple layers — grouped bars, one color per layer
                fig_elev = px.bar(
                    _elev_df, x="Elev_Band", y="Count",
                    color="Layer", color_discrete_map=_lyr_colors,
                    barmode="group",
                    labels={"Elev_Band": _e_axis_lbl, "Count": "Feature count"},
                    category_orders={"Elev_Band": _e_band_ord},
                )
                fig_elev.update_layout(
                    height=420, margin={"t": 20, "b": 10},
                    legend=dict(orientation="h", yanchor="bottom", y=1.02,
                                xanchor="right", x=1),
                )
                st.plotly_chart(fig_elev, use_container_width=True)

            # Summary table
            _pivot = _elev_df.pivot_table(
                index="Layer", columns="Elev_Band",
                values="Count", aggfunc="sum", fill_value=0,
            )
            _pivot.columns.name = None
            _pivot.index.name   = "Layer"
            _pivot = _pivot.reindex(columns=[b for b in _e_band_ord if b in _pivot.columns])
            _pivot["Total"] = _pivot.sum(axis=1)
            st.dataframe(_pivot, use_container_width=True)
        else:
            st.info("No elevation data available for the selected layers.")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 — Economic Activity (Florida F10 Gross Sales)
# ─────────────────────────────────────────────────────────────────────────────
with tab5:
    st.subheader("Florida Gross Sales Activity (2010–2025)")

    fin_df = load_finance_data()

    if fin_df.empty:
        st.warning(f"Finance data not found at: `{FINANCE_DIR}`")
    else:
        # Pre-build county list so map clicks can update the selectbox via session state
        fin_county_opts = ["Florida (Statewide)"] + sorted(
            c for c in fin_df["county"].unique() if c != "Statewide"
        )
        if "fin_area_sel" not in st.session_state:
            st.session_state["fin_area_sel"] = "Florida (Statewide)"

        fin_ctrl_col, fin_map_col = st.columns([1, 3])

        with fin_ctrl_col:
            # Area — index driven by session state so map clicks update the dropdown
            _fa_idx = (
                fin_county_opts.index(st.session_state["fin_area_sel"])
                if st.session_state["fin_area_sel"] in fin_county_opts else 0
            )
            fin_area = st.selectbox(
                "County / Statewide  *(click map to select)*",
                fin_county_opts, index=_fa_idx, key="fin_area_dd",
            )
            st.session_state["fin_area_sel"] = fin_area

            # Year
            fin_years = sorted(fin_df["year"].unique().tolist())
            fin_year  = st.selectbox("Year", ["All Years"] + fin_years, key="fin_year")

            # Month
            fin_month = st.selectbox(
                "Month",
                ["All Months"] + list(MONTH_NAMES.values()),
                key="fin_month",
            )

            # Kind Code — single select, only codes with data for current year/area
            _kc_src = fin_df.copy()
            if fin_year != "All Years":
                _kc_src = _kc_src[_kc_src["year"] == int(fin_year)]
            if fin_area != "Florida (Statewide)":
                _kc_src = _kc_src[_kc_src["county"] == fin_area]
            kc_ref = (
                _kc_src.sort_values("date")
                .drop_duplicates(subset=["kind_code"], keep="last")
                [["kind_code", "kind_name"]]
                .sort_values("kind_code")
            )
            kc_options = [
                f"{int(r.kind_code)} — {r.kind_name}" for _, r in kc_ref.iterrows()
            ]
            _kc_default_idx = next(
                (i + 1 for i, k in enumerate(kc_options) if k.startswith("111 ")), 0
            )
            fin_kc_sel = st.selectbox(
                "Kind Code (business type)",
                ["All Kind Codes"] + kc_options,
                index=_kc_default_idx,
                key="fin_kc",
            )
            selected_kc = (
                int(fin_kc_sel.split(" — ")[0]) if fin_kc_sel != "All Kind Codes" else None
            )

            fin_line_color = "#9d174d"  # dark pink, matches map palette

        # ── Choropleth map ────────────────────────────────────────────────────
        map_df = fin_df[fin_df["county"] != "Statewide"].copy()
        if fin_year != "All Years":
            map_df = map_df[map_df["year"] == int(fin_year)]
        if fin_month != "All Months":
            map_df = map_df[map_df["month"] == MONTH_NUM[fin_month]]
        if selected_kc is not None:
            map_df = map_df[map_df["kind_code"] == selected_kc]

        county_sales = map_df.groupby("county", as_index=False)["gross_sales"].sum()

        # Join to GEOID10 for choropleth
        if county_meta is not None:
            _name_geoid = dict(zip(county_meta["NAME10"], county_meta["GEOID10"]))
            county_sales["GEOID"] = county_sales["county"].map(_name_geoid)
            county_sales = county_sales.dropna(subset=["GEOID"])

        # Scale to millions for readable colorbar tick labels
        county_sales["gross_sales_M"] = county_sales["gross_sales"] / 1e6

        yr_lbl  = str(fin_year)
        mo_lbl  = fin_month
        kc_lbl  = fin_kc_sel

        with fin_map_col:
            if county_sales.empty or "GEOID" not in county_sales.columns:
                st.info("No map data for this selection.")
            else:
                fig_fin = px.choropleth(
                    county_sales,
                    geojson=fl_geojson,
                    locations="GEOID",
                    featureidkey="properties.GEOID10",
                    color="gross_sales_M",
                    hover_name="county",
                    hover_data={
                        "gross_sales": ":$,.0f",
                        "gross_sales_M": False,
                        "GEOID": False,
                    },
                    color_continuous_scale=[
                        [0.00, "#fde8f0"],
                        [0.18, "#f9c0d8"],
                        [0.38, "#d5e9c0"],
                        [0.55, "#8bc34a"],
                        [0.68, "#f06292"],
                        [0.84, "#e91e8c"],
                        [1.00, "#880e4f"],
                    ],
                    labels={
                        "gross_sales_M": "Gross Sales ($M)",
                        "gross_sales": "Gross Sales",
                    },
                    title=f"Gross Sales by County — {yr_lbl} / {mo_lbl} / {kc_lbl}",
                )
                for _i, (_lons, _lats) in enumerate(state_rings):
                    fig_fin.add_scattergeo(
                        lon=_lons, lat=_lats, mode="lines",
                        line=dict(color="black", width=1.5),
                        showlegend=False, hoverinfo="skip",
                        name=f"_fin_boundary_{_i}",
                    )
                # Gold boundary for selected county
                if fin_area != "Florida (Statewide)" and county_meta is not None:
                    _sel_geoid_list = county_sales[county_sales["county"] == fin_area]["GEOID"].tolist()
                    if _sel_geoid_list:
                        fig_fin.add_choropleth(
                            geojson=fl_geojson,
                            locations=_sel_geoid_list,
                            featureidkey="properties.GEOID10",
                            z=[1],
                            colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
                            showscale=False,
                            marker=dict(line=dict(color="gold", width=3)),
                            hoverinfo="skip",
                            name="selected",
                        )
                fig_fin.update_geos(fitbounds="locations", visible=False)
                fig_fin.update_layout(
                    height=500,
                    margin={"r": 0, "t": 40, "l": 0, "b": 0},
                    coloraxis_colorbar=dict(
                        title="Gross Sales<br>($M = millions)",
                        tickprefix="$",
                        ticksuffix="M",
                        tickformat=",.0f",
                    ),
                )
                _fin_event = st.plotly_chart(
                    fig_fin, use_container_width=True,
                    on_select="rerun", selection_mode="points",
                    key="fin_choropleth",
                )

                # Handle map click → update county dropdown
                if (_fin_event and _fin_event.selection
                        and _fin_event.selection.get("points")
                        and county_meta is not None):
                    _clicked_loc = _fin_event.selection["points"][0].get("location")
                    if _clicked_loc:
                        _geoid_to_name = dict(zip(county_meta["GEOID10"], county_meta["NAME10"]))
                        _clicked_name = _geoid_to_name.get(_clicked_loc, "")
                        if (_clicked_name
                                and _clicked_name in fin_county_opts
                                and _clicked_name != st.session_state.get("fin_area_sel")):
                            st.session_state["fin_area_sel"] = _clicked_name
                            st.rerun()

        # ── Time series chart ─────────────────────────────────────────────────
        st.markdown("---")

        # ── Extreme event marker controls ────────────────────────────────────
        _hz_df_fin = load_hazards_data()
        _has_event_dates = (
            _hz_df_fin is not None
            and "BEGIN_DATETIME" in _hz_df_fin.columns
            and _hz_df_fin["BEGIN_DATETIME"].notna().any()
        )
        _ev_ctrl1, _ev_ctrl2, _ev_ctrl3 = st.columns([1, 2, 1])
        show_fin_events = _ev_ctrl1.toggle(
            "Show extreme events", value=True, key="fin_show_events",
        )
        _EXTREME_DEFAULTS = ["Hurricane (Tropical Cyclone)", "Tropical Storm"]
        _avail_ev_fin = (
            sorted(_hz_df_fin["EVENT_TYPE"].dropna().unique())
            if _hz_df_fin is not None else []
        )
        _def_ev_fin = [t for t in _EXTREME_DEFAULTS if t in _avail_ev_fin]
        fin_ev_types = (
            _ev_ctrl2.multiselect(
                "Event types to overlay",
                _avail_ev_fin,
                default=_def_ev_fin,
                key="fin_ev_types",
            )
            if (show_fin_events and _has_event_dates) else []
        )
        fin_ev_min_dmg = (
            _ev_ctrl3.number_input(
                "Min. damage ($M)", min_value=0.0, value=0.0, step=1.0,
                key="fin_ev_min_dmg",
            )
            if (show_fin_events and _has_event_dates) else 0.0
        ) * 1_000_000

        if fin_area == "Florida (Statewide)":
            ts_df = fin_df[fin_df["county"] == "Statewide"].copy()
        else:
            ts_df = fin_df[fin_df["county"] == fin_area].copy()

        # Apply all active filters to the time series
        if fin_year != "All Years":
            ts_df = ts_df[ts_df["year"] == int(fin_year)]
        if fin_month != "All Months":
            ts_df = ts_df[ts_df["month"] == MONTH_NUM[fin_month]]
        if selected_kc is not None:
            ts_df = ts_df[ts_df["kind_code"] == selected_kc]

        ts_title = f"Monthly Gross Sales — {fin_area}"
        if fin_year != "All Years":
            ts_title += f"  |  {fin_year}"
        if fin_month != "All Months":
            ts_title += f"  |  {fin_month}"
        if selected_kc is not None:
            _kc_display = fin_kc_sel.split(" — ", 1)[-1] if " — " in fin_kc_sel else fin_kc_sel
            ts_title += f"  |  {_kc_display}"

        if ts_df.empty:
            st.info("No time series data for this selection.")
        else:
            # Aggregate all selected months/kind code into one total line per date
            ts_agg = ts_df.groupby("date", as_index=False)["gross_sales"].sum()
            # Insert NaN for missing months so Plotly shows gaps instead of connecting lines
            if not ts_agg.empty and fin_month == "All Months":
                _full_range = pd.DataFrame({
                    "date": pd.date_range(ts_agg["date"].min(), ts_agg["date"].max(), freq="MS")
                })
                ts_agg = _full_range.merge(ts_agg, on="date", how="left")
            # Scale to millions so y-axis shows readable numbers (avoids Plotly's "G" for billions)
            ts_agg["gross_sales_M"] = ts_agg["gross_sales"] / 1e6
            fig_ts = px.line(
                ts_agg.sort_values("date"),
                x="date", y="gross_sales_M",
                title=ts_title,
                labels={"date": "Date", "gross_sales_M": "Gross Sales ($M)"},
            )
            fig_ts.update_traces(
                line_color=fin_line_color, line_width=2,
                mode="lines+markers",
                marker=dict(size=4, color=fin_line_color),
                connectgaps=False,
            )

            # When a single year is selected show every month; otherwise every 6 months
            if fin_year != "All Years":
                fig_ts.update_xaxes(dtick="M1", tickformat="%b %Y", tickangle=-45)
            else:
                fig_ts.update_xaxes(dtick="M6", tickformat="%b %Y", tickangle=-45)
            fig_ts.update_yaxes(tickformat="$,.0f", ticksuffix="M")
            fig_ts.update_xaxes(title_text="Date")
            fig_ts.update_layout(
                height=420,
                plot_bgcolor="#f8f9fa",
                hovermode="closest",
                margin={"t": 60, "b": 40, "l": 80, "r": 20},
            )

            # ── Add extreme event markers to chart ──────────────────────────
            _EV_COLORS = {
                "Hurricane (Tropical Cyclone)": "#c0392b",
                "Tropical Storm":               "#e74c3c",
                "Storm Surge/Tide":             "#2980b9",
                "Coastal Flood":                "#27ae60",
                "Tornado":                      "#8e44ad",
                "Flash Flood":                  "#16a085",
                "Rip Current":                  "#f39c12",
            }
            if show_fin_events and _has_event_dates and fin_ev_types:
                _ev_src = _hz_df_fin[
                    _hz_df_fin["EVENT_TYPE"].isin(fin_ev_types)
                    & _hz_df_fin["BEGIN_DATETIME"].notna()
                    & (_hz_df_fin["ADJ_DAMAGE_PROPERTY"] >= fin_ev_min_dmg)
                ].copy()
                # County filter — loose first-word match on CZ_NAME
                if fin_area != "Florida (Statewide)":
                    _area_key = fin_area.upper().split()[0].replace("-", "")
                    _matched = (
                        _ev_src["CZ_NAME"].fillna("")
                        .str.upper().str.replace("-", "", regex=False)
                        .str.replace(" ", "", regex=False)
                        .str.contains(_area_key, na=False)
                    )
                    if _matched.any():
                        _ev_src = _ev_src[_matched]
                # Round event dates to month-start for alignment with monthly axis
                _ev_src["_ev_month"] = (
                    _ev_src["BEGIN_DATETIME"].dt.to_period("M").dt.to_timestamp()
                )
                # Restrict to the visible date range
                if not ts_agg.empty:
                    _ev_src = _ev_src[
                        (_ev_src["_ev_month"] >= ts_agg["date"].min())
                        & (_ev_src["_ev_month"] <= ts_agg["date"].max())
                    ]
                # One marker per (month, EVENT_TYPE) — pick highest-damage record
                _ev_uniq = (
                    _ev_src.sort_values("ADJ_DAMAGE_PROPERTY", ascending=False)
                    .drop_duplicates(subset=["_ev_month", "EVENT_TYPE"])
                    .sort_values("_ev_month")
                )
                for _, _ev_row in _ev_uniq.iterrows():
                    _ev_color = _EV_COLORS.get(_ev_row["EVENT_TYPE"], "#7f8c8d")
                    _ev_label = (
                        _ev_row["EVENT_TYPE"]
                        .replace(" (Tropical Cyclone)", "")
                        .replace("Storm Surge/Tide", "Surge")
                    )
                    _ev_date_str = _ev_row["_ev_month"].strftime("%b %Y")
                    fig_ts.add_vline(
                        x=_ev_row["_ev_month"].strftime("%Y-%m-%d"),
                        line_width=1.5,
                        line_dash="dash",
                        line_color=_ev_color,
                        annotation=dict(
                            text=f"{_ev_label}<br>{_ev_date_str}",
                            textangle=-90,
                            font=dict(size=8, color=_ev_color),
                            bgcolor="rgba(255,255,255,0.75)",
                            bordercolor=_ev_color,
                            borderwidth=1,
                            borderpad=3,
                            xanchor="left",
                            yanchor="top",
                        ),
                    )

            st.plotly_chart(fig_ts, use_container_width=True)


            # Annual summary table
            ann = (
                ts_df.groupby("year", as_index=False)["gross_sales"]
                .sum()
                .rename(columns={"year": "Year", "gross_sales": "Gross Sales ($)"})
                [["Year", "Gross Sales ($)"]]
            )
            st.markdown(f"**Annual totals — {fin_area}**")
            st.dataframe(
                ann.set_index("Year").style.format({"Gross Sales ($)": "${:,.0f}"}),
                use_container_width=False, hide_index=False,
            )

            # ── Download section ──────────────────────────────────────────────
            st.markdown("---")
            st.markdown("**Download**")
            _dl1, _dl2, _dl3 = st.columns(3)

            _mo_slug   = fin_month.replace(" ", "") if fin_month != "All Months" else "AllMonths"
            _area_slug = fin_area.replace(" ", "_")

            # ── 1. CSV — raw data ─────────────────────────────────────────────
            _csv_ts = ts_df[["county", "year", "month", "kind_code", "kind_name",
                              "gross_sales", "date"]].copy()
            _csv_ts = _csv_ts.rename(columns={
                "date": "Date", "county": "County", "year": "Year",
                "month": "Month", "kind_code": "Kind Code",
                "kind_name": "Kind Name", "gross_sales": "Gross Sales ($)",
            })
            _dl1.download_button(
                label="Download data (CSV)",
                data=_csv_ts.to_csv(index=False).encode("utf-8"),
                file_name=f"gross_sales_{_area_slug}_{fin_year}_{_mo_slug}.csv",
                mime="text/csv",
                use_container_width=True,
            )

            # ── 2. HTML Report — map + chart + table (no kaleido needed) ─────
            # Embeds interactive Plotly figures; opens in any browser
            _fig_map_html = ""
            try:
                _fig_map_html = fig_fin.to_html(
                    include_plotlyjs="cdn", full_html=False,
                    config={"responsive": True},
                )
            except Exception:
                _fig_map_html = "<p><em>Map not available for this selection.</em></p>"

            _fig_ts_html = fig_ts.to_html(
                include_plotlyjs=False, full_html=False,
                config={"responsive": True},
            )
            _ann_html = ann.to_html(index=True, border=0, classes="dt")

            _html_report = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Florida Gross Sales — {fin_area} {fin_year}</title>
<style>
  body{{font-family:Arial,sans-serif;max-width:1400px;margin:0 auto;padding:24px;color:#222}}
  h1{{color:#880e4f;margin-bottom:4px}}
  .meta{{background:#fde8f0;border-radius:6px;padding:12px 20px;margin:12px 0 24px 0;font-size:.95rem;line-height:1.9}}
  h2{{color:#880e4f;margin-top:36px;border-bottom:2px solid #fde8f0;padding-bottom:6px}}
  .dt{{border-collapse:collapse;font-size:.9rem;margin-top:8px}}
  .dt th,.dt td{{border:1px solid #ddd;padding:6px 16px;text-align:right}}
  .dt th{{background:#fde8f0;color:#880e4f}}
  footer{{margin-top:40px;color:#999;font-size:.8rem;border-top:1px solid #eee;padding-top:12px}}
</style>
</head>
<body>
<h1>Florida Gross Sales Report</h1>
<div class="meta">
  <b>Area:</b> {fin_area} &nbsp;&nbsp;
  <b>Year:</b> {fin_year} &nbsp;&nbsp;
  <b>Month(s):</b> {mo_lbl} &nbsp;&nbsp;
  <b>Kind Code:</b> {kc_lbl}
</div>
<h2>Gross Sales Map by County</h2>
{_fig_map_html}
<h2>Monthly Gross Sales Chart</h2>
{_fig_ts_html}
<h2>Annual Totals</h2>
{_ann_html}
<footer>University of Central Florida (UCF) &nbsp;|&nbsp; Florida Gross Sales Activity 2010–2025 &nbsp;|&nbsp; Author: Bellah Harandi</footer>
</body>
</html>"""

            _dl2.download_button(
                label="Download report (HTML)",
                data=_html_report.encode("utf-8"),
                file_name=f"gross_sales_report_{_area_slug}_{fin_year}_{_mo_slug}.html",
                mime="text/html",
                use_container_width=True,
                help="Opens in any browser — includes interactive map, chart, and table. No extra software needed.",
            )

            # ── 3. PDF Report (map + chart + table, requires kaleido) ───────────
            try:
                _W = 1400
                # Metadata header image
                _hdr = Image.new("RGB", (_W, 160), "#fde8f0")
                _d = ImageDraw.Draw(_hdr)
                _d.text((30, 18),  "Florida Gross Sales Report",                      fill="#880e4f")
                _d.text((30, 55),  f"Area: {fin_area}     Year: {fin_year}     Month(s): {mo_lbl}", fill="#333333")
                _d.text((30, 85),  f"Kind Code: {kc_lbl}",                            fill="#333333")
                _d.line([(30, 118), (_W - 30, 118)], fill="#e0b0c0", width=1)
                _d.text((30, 126), "University of Central Florida (UCF)  |  Author: Bellah Harandi  |  2026", fill="#888888")

                _map_pil = Image.open(io.BytesIO(
                    fig_fin.to_image(format="png", width=_W, height=700, scale=1)
                )).convert("RGB")
                _ts_pil = Image.open(io.BytesIO(
                    fig_ts.to_image(format="png", width=_W, height=480, scale=1)
                )).convert("RGB")

                # Annual totals table image
                _tbl_rows = [("Year", "Gross Sales")] + [
                    (str(int(r["Year"])), f"${r['Gross Sales ($)']:,.0f}")
                    for _, r in ann.iterrows()
                ]
                _row_h, _tbl_pad = 28, 48
                _tbl_h = _tbl_pad + len(_tbl_rows) * _row_h
                _tbl_img = Image.new("RGB", (_W, _tbl_h), "white")
                _td = ImageDraw.Draw(_tbl_img)
                _td.text((30, 12), "Annual Totals", fill="#880e4f")
                for _ri, (_yr_v, _gs_v) in enumerate(_tbl_rows):
                    _y = _tbl_pad + _ri * _row_h
                    _bg = "#fde8f0" if _ri == 0 else ("#f9f0f4" if _ri % 2 == 0 else "white")
                    _td.rectangle([(0, _y), (_W, _y + _row_h - 1)], fill=_bg)
                    _clr = "#880e4f" if _ri == 0 else "#222222"
                    _td.text((40, _y + 6), _yr_v, fill=_clr)
                    _td.text((200, _y + 6), _gs_v, fill=_clr)

                # Stack all images vertically into one PDF page
                _total_h = 160 + _map_pil.height + _ts_pil.height + _tbl_h
                _canvas = Image.new("RGB", (_W, _total_h), "white")
                _canvas.paste(_hdr,    (0, 0))
                _canvas.paste(_map_pil,(0, 160))
                _canvas.paste(_ts_pil, (0, 160 + _map_pil.height))
                _canvas.paste(_tbl_img,(0, 160 + _map_pil.height + _ts_pil.height))

                _pdf_buf = io.BytesIO()
                _canvas.save(_pdf_buf, format="PDF")
                _dl3.download_button(
                    label="Download report (PDF)",
                    data=_pdf_buf.getvalue(),
                    file_name=f"gross_sales_report_{_area_slug}_{fin_year}_{_mo_slug}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    help="PDF with map, chart, and annual totals. Requires kaleido.",
                )
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# TAB 6 — Hazards (NCEI Storm Events 1996–2024, Florida)
# ─────────────────────────────────────────────────────────────────────────────
with tab6:
    st.subheader("Florida Hazard Events — NCEI Storm Database (1996–2024)")

    df_hz = load_hazards_data()
    if df_hz is None:
        st.error(f"Hazards file not found:\n`{HAZARDS_PATH}`")
    else:
        # ── Sidebar-style filters (top row) ───────────────────────────────────
        hz_f1, hz_f2, hz_f3, hz_f4 = st.columns([1, 1, 2, 2])

        hz_yr_min, hz_yr_max = int(df_hz["start_year"].min()), int(df_hz["start_year"].max())
        with hz_f1:
            hz_year_range = st.slider(
                "Year range", hz_yr_min, hz_yr_max,
                (hz_yr_min, hz_yr_max), key="hz_year_range",
            )
        with hz_f2:
            hz_metric = st.radio(
                "Measure", ["Events", "Property Damage ($)", "Deaths", "Injuries"],
                key="hz_metric",
            )
        with hz_f3:
            all_event_types = sorted(df_hz["EVENT_TYPE"].dropna().unique())
            hz_event_types = st.multiselect(
                "Event type", all_event_types, default=all_event_types, key="hz_hazards",
            )
        with hz_f4:
            hz_county_opts = ["All counties"] + sorted(df_hz["CZ_NAME"].dropna().unique())
            hz_county = st.selectbox("County / Zone", hz_county_opts, key="hz_county")

        st.markdown("---")

        # ── Apply filters ─────────────────────────────────────────────────────
        dff = df_hz[
            (df_hz["start_year"] >= hz_year_range[0]) &
            (df_hz["start_year"] <= hz_year_range[1]) &
            (df_hz["EVENT_TYPE"].isin(hz_event_types))
        ].copy()
        if hz_county != "All counties":
            dff = dff[dff["CZ_NAME"] == hz_county]

        metric_col = {
            "Events":               None,
            "Property Damage ($)":  "ADJ_DAMAGE_PROPERTY",
            "Deaths":               "TOTAL_DEATHS",
            "Injuries":             "TOTAL_INJURIES",
        }[hz_metric]

        # ── KPI row ───────────────────────────────────────────────────────────
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Total events",      f"{len(dff):,}")
        kpi2.metric("Property damage",   f"${dff['ADJ_DAMAGE_PROPERTY'].sum()/1e6:.1f} M")
        kpi3.metric("Deaths",            f"{int(dff['TOTAL_DEATHS'].sum()):,}")
        kpi4.metric("Injuries",          f"{int(dff['TOTAL_INJURIES'].sum()):,}")

        st.markdown("---")

        # ── Single clickable choropleth map ───────────────────────────────────
        geo_json_hz, county_df_hz = load_county_geojson()

        if metric_col is None:
            county_agg = dff.groupby("GEOID").size().reset_index(name="value")
            choro_label = "# Events"
        else:
            county_agg = dff.groupby("GEOID")[metric_col].sum().reset_index(name="value")
            choro_label = hz_metric

        if county_df_hz is not None:
            county_agg = county_agg.merge(
                county_df_hz.rename(columns={"GEOID10": "GEOID", "NAME10": "County"}),
                on="GEOID", how="left",
            )
            # Build CZ_NAME → GEOID lookup (case-insensitive)
            _czname_upper = {
                str(v).upper(): k
                for k, v in zip(county_df_hz["GEOID10"], county_df_hz["NAME10"])
            }

        if geo_json_hz is not None and not county_agg.empty:
            fig_choro = _choropleth_map_fn(
                county_agg,
                geojson=geo_json_hz,
                locations="GEOID",
                featureidkey="properties.GEOID10",
                color="value",
                color_continuous_scale="Reds",
                hover_name="County",
                hover_data={"value": ":,.0f", "GEOID": False},
                labels={"value": choro_label},
                zoom=5.5,
                center={"lat": 27.8, "lon": -81.5},
                title=f"{hz_metric} by county — click a county for details",
                height=500,
                **{_MAP_STYLE_KWARG: "carto-positron"},
            )
            fig_choro.update_layout(
                margin={"r": 0, "t": 40, "l": 0, "b": 0},
                coloraxis_colorbar=dict(title=choro_label),
            )
            _choro_event = st.plotly_chart(
                fig_choro, use_container_width=True,
                on_select="rerun", selection_mode="points",
                key="hz_choro_map",
            )
        else:
            st.info("County shapefile not available.")
            _choro_event = None

        # ── County detail panel (shown on click) ──────────────────────────────
        _clicked_geoid = None
        if (_choro_event and _choro_event.selection
                and _choro_event.selection.get("points")):
            _clicked_geoid = _choro_event.selection["points"][0].get("location")

        if _clicked_geoid and county_df_hz is not None:
            _geoid_to_name = dict(zip(county_df_hz["GEOID10"], county_df_hz["NAME10"]))
            _clicked_name  = _geoid_to_name.get(_clicked_geoid, "")
            # Match CZ_NAME case-insensitively
            dff_county = dff[dff["CZ_NAME"].str.upper() == _clicked_name.upper()]

            st.markdown(f"### {_clicked_name} County")
            _ck1, _ck2, _ck3, _ck4 = st.columns(4)
            _ck1.metric("Events",          f"{len(dff_county):,}")
            _ck2.metric("Property damage", f"${dff_county['ADJ_DAMAGE_PROPERTY'].sum()/1e6:.1f} M")
            _ck3.metric("Deaths",          f"{int(dff_county['TOTAL_DEATHS'].sum()):,}")
            _ck4.metric("Injuries",        f"{int(dff_county['TOTAL_INJURIES'].sum()):,}")

            _det1, _det2 = st.columns(2)

            with _det1:
                _top_types = (
                    dff_county.groupby("EVENT_TYPE").size()
                    .reset_index(name="Count")
                    .sort_values("Count", ascending=False)
                    .head(10)
                )
                fig_det_bar = px.bar(
                    _top_types, x="EVENT_TYPE", y="Count",
                    title="Event types",
                    labels={"EVENT_TYPE": "Event type", "Count": "# Events"},
                    color="Count", color_continuous_scale="Reds",
                )
                fig_det_bar.update_layout(
                    height=360, showlegend=False,
                    coloraxis_showscale=False,
                    margin={"t": 40, "b": 80},
                    xaxis=dict(tickangle=-35),
                )
                st.plotly_chart(fig_det_bar, use_container_width=True)

            with _det2:
                _ts_county = (
                    dff_county.groupby(["start_year", "EVENT_TYPE"]).size()
                    .reset_index(name="Count")
                )
                fig_det_ts = px.line(
                    _ts_county, x="start_year", y="Count", color="EVENT_TYPE",
                    title="Events per year by type",
                    labels={"start_year": "Year", "Count": "# Events", "EVENT_TYPE": "Event type"},
                    markers=True,
                )
                fig_det_ts.update_traces(line_width=2, marker=dict(size=5))
                fig_det_ts.update_layout(
                    height=360, plot_bgcolor="#f8f9fa",
                    margin={"t": 40, "b": 10},
                    legend=dict(font=dict(size=10), title="Event type"),
                )
                st.plotly_chart(fig_det_ts, use_container_width=True)

        else:
            st.caption("Click a county on the map to see its hazard breakdown.")

        # ── Download ──────────────────────────────────────────────────────────
        st.markdown("---")
        dl_hz = dff[["start_year", "EVENT_TYPE", "HAZARD", "CZ_NAME",
                      "ADJ_DAMAGE_PROPERTY", "TOTAL_DEATHS", "TOTAL_INJURIES"]].rename(columns={
            "start_year": "Year", "CZ_NAME": "County",
            "ADJ_DAMAGE_PROPERTY": "Damage_USD",
        })
        st.download_button(
            label="Download filtered hazards data (CSV)",
            data=dl_hz.to_csv(index=False).encode("utf-8"),
            file_name=f"florida_hazards_{hz_year_range[0]}_{hz_year_range[1]}.csv",
            mime="text/csv",
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 7 — Waste Facilities (sea level rise exposure)
# ─────────────────────────────────────────────────────────────────────────────
_WASTE_DEFAULT_STATUSES = [
    "Active", "Authorized To Operate", "Registered", "Licensed",
    "Pre-Authorized", "Exempt From Sw Permitting/Registration",
    "Under Solid Waste Permit",
]

with tab7:
    st.subheader("Solid Waste Facilities — Sea Level Rise Exposure")
    st.caption(
        "FDEP-permitted/registered solid waste facilities (landfills, transfer "
        "stations, recycling/materials-recovery, waste tire, composting, disaster "
        "debris sites, and more), checked against the same hydro-connectivity "
        "flood raster used in the Sea Level Rise tab."
    )

    _waste_gdf, _waste_err = get_waste_facilities_with_threshold()

    if _waste_gdf is None:
        st.warning(f"Waste facilities data not available: {_waste_err}")
    else:
        waste_map_col, waste_ctrl_col = st.columns([3, 1])

        with waste_ctrl_col:
            waste_counties = ["Florida (Statewide)"] + sorted(
                _waste_gdf["COUNTY"].dropna().unique().tolist()
            )
            waste_area = st.selectbox("County / Statewide", waste_counties, key="waste_area")

            esl_df  = load_esl_data()
            tide_df = load_tide_datums()
            esl_available = esl_df is not None and tide_df is not None

            _waste_tide_available = tide_df is not None
            _waste_mode_options   = []
            if _waste_tide_available:
                _waste_mode_options += ["MHHW (Mean Higher High Water)", "MHW (Mean High Water)", "MSL (Mean Sea Level)"]
            if esl_available:
                _waste_mode_options.append("Extreme sea level (tide + storm surge)")
            _waste_mode_options.append("Custom level (m NAVD88)")
            waste_mode = st.radio("Flood scenario", _waste_mode_options, key="waste_mode")
            if not _waste_tide_available:
                st.caption("Tide data not found — only custom level available.")

            waste_use_feet = st.toggle("Feet (off = meters)", value=True, key="waste_unit_toggle")

            waste_extra_m = 0.0   # additional rise on top of tidal datum (metres)

            if waste_mode == "Custom level (m NAVD88)":
                if waste_use_feet:
                    waste_slr_ft = st.slider("Flood level (ft NAVD88)", 0.0, 65.0, 3.0, 0.5, key="waste_slr_ft")
                    waste_slr_m  = waste_slr_ft / 3.28084
                else:
                    waste_slr_m = st.slider("Flood level (m NAVD88)", 0.0, 20.0, 1.0, 0.1, key="waste_slr_m")
                waste_slr_label = f"{waste_slr_m * 3.28084:.1f} ft / {waste_slr_m:.2f} m NAVD88"
            else:
                if waste_mode == "Extreme sea level (tide + storm surge)":
                    waste_esl_method_label = st.selectbox(
                        "Storm-tide method", list(ESL_METHODS.keys()), index=2, key="waste_esl_method",
                    )
                    waste_esl_stat_label = st.selectbox(
                        "Estimate", list(ESL_STATS.keys()), index=0, key="waste_esl_stat",
                    )
                    waste_esl_rp = st.slider(
                        "Return period (years)", 2, 1000, 100, key="waste_esl_rp",
                        help="How often a storm tide of this height is expected to occur, on average.",
                    )
                else:
                    # MHHW, MHW, or MSL — extra rise slider
                    _w_datum_short = "MHHW" if "MHHW" in waste_mode else ("MSL" if "MSL" in waste_mode else "MHW")
                    if waste_use_feet:
                        _w_extra_ft   = st.slider(
                            f"SLR above {_w_datum_short} (ft)", 0.0, 10.0, 0.0, 0.5,
                            key="waste_extra_ft",
                            help=f"Additional sea level rise on top of the {_w_datum_short} tidal datum.",
                        )
                        waste_extra_m = _w_extra_ft / 3.28084
                    else:
                        waste_extra_m = st.slider(
                            f"SLR above {_w_datum_short} (m)", 0.0, 3.0, 0.0, 0.1,
                            key="waste_extra_m",
                            help=f"Additional sea level rise on top of the {_w_datum_short} tidal datum.",
                        )
                waste_slr_m, waste_slr_label = None, None  # resolved after area centroid is known

            st.markdown("---")
            _status_options = sorted(_waste_gdf["FACILITY_STATUS"].dropna().unique().tolist())
            waste_status_filter = st.multiselect(
                "Facility status", options=_status_options,
                default=[s for s in _WASTE_DEFAULT_STATUSES if s in _status_options],
                key="waste_status",
                help="Defaults to statuses that represent a currently-permitted/operating "
                     "facility — add back closed/complaint/proposed statuses if needed.",
            )
            _class_options = sorted(_waste_gdf["CLASS"].dropna().unique().tolist())
            waste_class_filter = st.multiselect(
                "Facility class", options=_class_options, default=_class_options, key="waste_class",
            )

        # ── Resolve area centroid — used for the ESL tide-station lookup and, when
        # a county is selected, for centering the map ──────────────────────────────
        if waste_area == "Florida (Statewide)":
            _waste_center = {"lat": 27.8, "lon": -81.5}
        else:
            _wgid = df_all[
                (df_all["Scope"] == "County") & (df_all["County_Name"] == waste_area)
            ]["County_GEOID"]
            _wgid = _wgid.iloc[0] if not _wgid.empty else None
            _wfeat = [f for f in fl_geojson["features"]
                      if f["properties"]["GEOID10"] == _wgid] if (_wgid and fl_geojson) else []
            if _wfeat:
                _wgeom = shape(_wfeat[0]["geometry"])
                _waste_center = {"lat": _wgeom.centroid.y, "lon": _wgeom.centroid.x}
            else:
                _waste_center = {"lat": 27.8, "lon": -81.5}

        waste_station_info = None
        _waste_baseline_m = 0.0   # lower bound for "at risk"; set to datum for tidal modes
        _waste_datum_zero_warning = None
        if waste_slr_m is None:
            _nearest_station = _nearest_row(tide_df, "Lat", "Lon", _waste_center["lat"], _waste_center["lon"])
            _msl_navd88  = float(_nearest_station["MSL"])
            _waste_dist  = _haversine_km(_waste_center["lat"], _waste_center["lon"],
                                          _nearest_station["Lat"], _nearest_station["Lon"])

            if waste_mode == "MHHW (Mean Higher High Water)":
                _w_datum_m = float(_nearest_station["MHHW"])
                if not np.isfinite(_w_datum_m) or _w_datum_m == 0.0:
                    waste_slr_m = 0.0
                    waste_slr_label = "MHHW datum is 0 / missing — no risk overlay"
                    _waste_datum_zero_warning = "MHHW"
                else:
                    _waste_baseline_m = _w_datum_m
                    waste_slr_m = _w_datum_m + waste_extra_m
                    _w_extra_ft = waste_extra_m * 3.28084
                    if waste_extra_m > 0:
                        waste_slr_label = (
                            f"MHHW + {_w_extra_ft:.1f} ft SLR — {waste_slr_m:.2f} m / {waste_slr_m * 3.28084:.1f} ft NAVD88"
                            if waste_use_feet else
                            f"MHHW + {waste_extra_m:.2f} m SLR — {waste_slr_m:.2f} m / {waste_slr_m * 3.28084:.1f} ft NAVD88"
                        )
                    else:
                        waste_slr_label = f"MHHW — {waste_slr_m:.2f} m / {waste_slr_m * 3.28084:.1f} ft NAVD88"
            elif waste_mode == "MHW (Mean High Water)":
                _w_datum_m = float(_nearest_station["MHW"])
                if not np.isfinite(_w_datum_m) or _w_datum_m == 0.0:
                    waste_slr_m = 0.0
                    waste_slr_label = "MHW datum is 0 / missing — no risk overlay"
                    _waste_datum_zero_warning = "MHW"
                else:
                    _waste_baseline_m = _w_datum_m
                    waste_slr_m = _w_datum_m + waste_extra_m
                    _w_extra_ft = waste_extra_m * 3.28084
                    if waste_extra_m > 0:
                        waste_slr_label = (
                            f"MHW + {_w_extra_ft:.1f} ft SLR — {waste_slr_m:.2f} m / {waste_slr_m * 3.28084:.1f} ft NAVD88"
                            if waste_use_feet else
                            f"MHW + {waste_extra_m:.2f} m SLR — {waste_slr_m:.2f} m / {waste_slr_m * 3.28084:.1f} ft NAVD88"
                        )
                    else:
                        waste_slr_label = f"MHW — {waste_slr_m:.2f} m / {waste_slr_m * 3.28084:.1f} ft NAVD88"
            elif waste_mode == "MSL (Mean Sea Level)":
                _w_datum_m = float(_nearest_station["MSL"])
                if not np.isfinite(_w_datum_m) or _w_datum_m == 0.0:
                    waste_slr_m = 0.0
                    waste_slr_label = "MSL datum is 0 / missing — no risk overlay"
                    _waste_datum_zero_warning = "MSL"
                else:
                    _waste_baseline_m = _w_datum_m
                    waste_slr_m = _w_datum_m + waste_extra_m
                    _w_extra_ft = waste_extra_m * 3.28084
                    if waste_extra_m > 0:
                        waste_slr_label = (
                            f"MSL + {_w_extra_ft:.1f} ft SLR — {waste_slr_m:.2f} m / {waste_slr_m * 3.28084:.1f} ft NAVD88"
                            if waste_use_feet else
                            f"MSL + {waste_extra_m:.2f} m SLR — {waste_slr_m:.2f} m / {waste_slr_m * 3.28084:.1f} ft NAVD88"
                        )
                    else:
                        waste_slr_label = f"MSL — {waste_slr_m:.2f} m / {waste_slr_m * 3.28084:.1f} ft NAVD88"
            elif waste_mode == "Extreme sea level (tide + storm surge)":
                _esl_method    = ESL_METHODS[waste_esl_method_label]
                _esl_stat      = ESL_STATS[waste_esl_stat_label]
                _esl_col       = f"esl_{_esl_method}_{_esl_stat}"
                _esl_rows      = esl_df[esl_df["return_period"] == waste_esl_rp]
                _nearest_site  = _nearest_row(_esl_rows, "lat", "lon", _waste_center["lat"], _waste_center["lon"])
                _esl_above_msl = float(_nearest_site[_esl_col])
                waste_slr_m    = _esl_above_msl + _msl_navd88
                waste_slr_label = (
                    f"{waste_esl_rp}-yr {waste_esl_method_label} ({waste_esl_stat_label}) — "
                    f"{waste_slr_m:.2f} m / {waste_slr_m * 3.28084:.1f} ft NAVD88"
                )
            waste_station_info = {
                "name":    _nearest_station["StationName"],
                "dist_km": _waste_dist,
            }
        if waste_slr_m is None:
            waste_slr_m, waste_slr_label = 0.0, "0.0 m (no station data available)"

        with waste_map_col:
            _wdf = _waste_gdf
            if waste_area != "Florida (Statewide)":
                _wdf = _wdf[_wdf["COUNTY"] == waste_area]
            if waste_status_filter:
                _wdf = _wdf[_wdf["FACILITY_STATUS"].isin(waste_status_filter)]
            if waste_class_filter:
                _wdf = _wdf[_wdf["CLASS"].isin(waste_class_filter)]

            if _waste_datum_zero_warning:
                st.warning(
                    f"The nearest tide station reports **{_waste_datum_zero_warning} = 0 m** "
                    f"(datum likely missing). No facilities are marked at risk."
                )
            if _wdf.empty:
                st.info("No facilities match the current filters.")
            else:
                _at_risk = (
                    _wdf["_hydro_threshold_m"].notna() &
                    (_wdf["_hydro_threshold_m"] > _waste_baseline_m) &
                    (_wdf["_hydro_threshold_m"] <= waste_slr_m)
                )

                fig_waste = go.Figure()
                for _bl, _bla in state_rings:
                    fig_waste.add_trace(ScatterMapTrace(
                        lon=_bl, lat=_bla, mode="lines",
                        line=dict(color="black", width=1),
                        hoverinfo="skip", showlegend=False,
                    ))

                _hover = [
                    f"<b>{n}</b><br>{c}<br>Status: {s}<br>County: {co}"
                    + (
                        f"<br>Elevation: {e * 3.28084:.1f} ft NAVD88"
                        if waste_use_feet and pd.notna(e) else
                        f"<br>Elevation: {e:.2f} m NAVD88"
                        if pd.notna(e) else ""
                    )
                    for n, c, s, co, e in zip(
                        _wdf["FACILITY_NAME"].fillna("—"), _wdf["CLASS"],
                        _wdf["FACILITY_STATUS"].fillna("—"), _wdf["COUNTY"].fillna("—"),
                        _wdf["_elev_m"],
                    )
                ]
                fig_waste.add_trace(ScatterMapTrace(
                    lon=_wdf.geometry.x[~_at_risk].tolist(),
                    lat=_wdf.geometry.y[~_at_risk].tolist(),
                    mode="markers", marker=dict(size=7, color="#4575b4", opacity=0.75),
                    text=[t for t, r in zip(_hover, _at_risk) if not r],
                    hovertemplate="%{text}<extra></extra>",
                    name="Not at risk", showlegend=True,
                ))
                fig_waste.add_trace(ScatterMapTrace(
                    lon=_wdf.geometry.x[_at_risk].tolist(),
                    lat=_wdf.geometry.y[_at_risk].tolist(),
                    mode="markers", marker=dict(size=9, color="#d62728", opacity=0.9),
                    text=[t for t, r in zip(_hover, _at_risk) if r],
                    hovertemplate="%{text}<extra></extra>",
                    name=f"At risk at {waste_slr_label}", showlegend=True,
                ))

                if waste_area == "Florida (Statewide)":
                    _wc, _wz = {"lat": 27.8, "lon": -81.5}, 5.5
                else:
                    _wc = {"lat": float(_wdf.geometry.y.mean()), "lon": float(_wdf.geometry.x.mean())}
                    _wz = 8.5

                fig_waste.update_layout(
                    **_map_layout(style="open-street-map", zoom=_wz, center=_wc),
                    height=680,
                    margin={"r": 0, "t": 10, "l": 0, "b": 0},
                    legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.01,
                                bgcolor="rgba(255,255,255,0.82)", font=dict(size=12)),
                    uirevision=f"waste_{waste_area}",
                )
                st.plotly_chart(fig_waste, use_container_width=True, config={"scrollZoom": True})

                _n_total, _n_risk = len(_wdf), int(_at_risk.sum())
                m1, m2, m3 = st.columns(3)
                m1.metric("Facilities shown", f"{_n_total:,}")
                m2.metric(f"At risk at {waste_slr_label}", f"{_n_risk:,}")
                m3.metric("% at risk", f"{100 * _n_risk / _n_total:.1f}%" if _n_total else "—")

                st.markdown(f"**At-risk facilities at {waste_slr_label} sea level rise**")
                _elev_col  = "Elevation (ft NAVD88)" if waste_use_feet else "Elevation (m NAVD88)"
                _elev_vals = (
                    (_wdf[_at_risk]["_elev_m"] * 3.28084).round(1)
                    if waste_use_feet else
                    _wdf[_at_risk]["_elev_m"].round(2)
                )
                _risk_table = (
                    _wdf[_at_risk][["FACILITY_NAME", "CLASS", "FACILITY_STATUS", "COUNTY",
                                     "ADDRESS", "OWNERSHIP", "_hydro_threshold_m"]]
                    .rename(columns={
                        "FACILITY_NAME": "Name", "CLASS": "Class", "FACILITY_STATUS": "Status",
                        "COUNTY": "County", "ADDRESS": "Address", "OWNERSHIP": "Ownership",
                        "_hydro_threshold_m": "Connects at (m NAVD88)",
                    })
                    .assign(**{_elev_col: _elev_vals.values})
                    .sort_values("Connects at (m NAVD88)")
                )
                st.dataframe(_risk_table, use_container_width=True, hide_index=True)
                st.download_button(
                    label="Download at-risk facilities (CSV)",
                    data=_risk_table.to_csv(index=False).encode("utf-8"),
                    file_name=f"waste_facilities_at_risk_{waste_slr_label.replace(' ', '')}.csv",
                    mime="text/csv",
                )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 8 — Rainfall (Atlas 14 current + future via change factors)
# ─────────────────────────────────────────────────────────────────────────────
with tab8:
    st.subheader("Precipitation Frequency — Current & Future Rainfall")
    st.caption(
        "NOAA Atlas 14 historical baseline (depth-duration-frequency) multiplied by "
        "Florida Flood Hub change factors (LOCA2 downscaling, SSP2-4.5 / SSP3-7.0 / SSP5-8.5). "
        "Durations covered: 24-hr, 3-day, 7-day.  Return periods: 5 to 500-yr."
    )

    rf_df = load_rainfall_data()

    if rf_df is None:
        st.warning(
            "Future rainfall file not found. "
            "Run **`download_atlas14_stations.ipynb`** then **`apply_change_factors.ipynb`** "
            "in `E:\\2026\\Future-Rainfall\\` to generate it."
        )
    else:
        # ── Filters ───────────────────────────────────────────────────────────
        rf_c1, rf_c2, rf_c3, rf_c4 = st.columns(4)
        with rf_c1:
            rf_duration = st.selectbox(
                "Duration",
                sorted(rf_df["duration"].unique()),
                index=list(sorted(rf_df["duration"].unique())).index("24-hr")
                      if "24-hr" in rf_df["duration"].unique() else 0,
                key="rf_duration",
            )
        with rf_c2:
            rf_rp = st.selectbox(
                "Return period",
                sorted(rf_df["return_period"].unique(),
                       key=lambda x: int(x.replace("-yr", ""))),
                index=list(sorted(rf_df["return_period"].unique(),
                       key=lambda x: int(x.replace("-yr", "")))).index("100-yr")
                      if "100-yr" in rf_df["return_period"].unique() else 0,
                key="rf_rp",
            )
        with rf_c3:
            rf_horizon = st.selectbox(
                "Planning horizon",
                sorted(rf_df["horizon"].unique()),
                index=1,   # default 2050
                key="rf_horizon",
            )
        with rf_c4:
            rf_ssp = st.selectbox(
                "SSP scenario",
                sorted(rf_df["SSP"].unique()),
                key="rf_ssp",
            )

        rf_view = st.radio(
            "Map shows",
            ["Future depth (inches)", "Current depth / baseline (inches)", "Change (%)"],
            horizontal=True,
            key="rf_view",
        )

        rf_spatial = st.radio(
            "Spatial display",
            ["Station Dots", "Voronoi Fill", "Interpolated Raster"],
            horizontal=True,
            key="rf_spatial",
        )

        st.markdown("---")

        # ── Filter data ───────────────────────────────────────────────────────
        rf_sel = rf_df[
            (rf_df["duration"]      == rf_duration) &
            (rf_df["return_period"] == rf_rp) &
            (rf_df["horizon"]       == rf_horizon) &
            (rf_df["SSP"]           == rf_ssp)
        ].drop_duplicates(subset=["station_name", "lat", "lon"])

        if rf_sel.empty:
            st.info("No data for this filter combination.")
        else:
            # ── KPI metrics ───────────────────────────────────────────────────
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Stations", f"{len(rf_sel):,}")
            k2.metric("Avg current depth",
                      f"{rf_sel['depth_in'].mean():.2f} in")
            k3.metric(f"Avg future depth ({rf_horizon})",
                      f"{rf_sel['future_depth_in'].mean():.2f} in")
            k4.metric("Avg increase",
                      f"+{rf_sel['change_pct'].mean():.1f}%")

            st.markdown("---")

            map_col, detail_col = st.columns([3, 1])

            # Decide which column drives the colour scale
            if rf_view == "Future depth (inches)":
                color_col   = "future_depth_in"
                color_label = f"Future depth (in) — {rf_horizon} {rf_ssp}"
                color_scale = "Blues"
            elif rf_view == "Current depth / baseline (inches)":
                color_col   = "depth_in"
                color_label = "Current depth (in) — Atlas 14 baseline"
                color_scale = "Blues"
            else:
                color_col   = "change_pct"
                color_label = f"Change % ({rf_horizon})"
                color_scale = "RdYlGn"

            # Color range: symmetric around 0 for Change%, data range for depth
            if color_col == "change_pct":
                _abs_max = max(abs(float(rf_sel[color_col].min())),
                               abs(float(rf_sel[color_col].max())), 1.0)
                _zmin, _zmax = -_abs_max, _abs_max
            else:
                _zmin = float(rf_sel[color_col].min())
                _zmax = float(rf_sel[color_col].max())

            # ── Map ───────────────────────────────────────────────────────────
            with map_col:
                fig_rf = go.Figure()

                # State boundary (always shown)
                for _lons, _lats in state_rings:
                    fig_rf.add_trace(ScatterMapTrace(
                        lon=_lons, lat=_lats, mode="lines",
                        line=dict(color="black", width=1.2),
                        hoverinfo="skip", showlegend=False,
                    ))

                if rf_spatial == "Station Dots":
                    fig_rf.add_trace(ScatterMapTrace(
                        lon=rf_sel["lon"].tolist(),
                        lat=rf_sel["lat"].tolist(),
                        mode="markers",
                        marker=dict(
                            size=9,
                            color=rf_sel[color_col].tolist(),
                            colorscale=color_scale,
                            showscale=True,
                            colorbar=dict(title=color_label, thickness=14, len=0.7, tickformat=".1f"),
                            opacity=0.85,
                        ),
                        text=[
                            f"<b>{n}</b><br>"
                            f"Current: {d:.2f} in<br>"
                            f"Future ({rf_horizon}): {fd:.2f} in<br>"
                            f"Change: +{cp:.1f}%<br>"
                            f"CF (median): {cf:.3f}"
                            for n, d, fd, cp, cf in zip(
                                rf_sel["station_name"],
                                rf_sel["depth_in"],
                                rf_sel["future_depth_in"],
                                rf_sel["change_pct"],
                                rf_sel["cf_median"],
                            )
                        ],
                        hovertemplate="%{text}<extra></extra>",
                        name="Stations",
                    ))

                elif rf_spatial == "Voronoi Fill":
                    geojson_v, ids_v, vals_v, err_v = _build_voronoi_geojson(
                        tuple(rf_sel["lon"].tolist()),
                        tuple(rf_sel["lat"].tolist()),
                        tuple(rf_sel[color_col].tolist()),
                    )
                    if ids_v:
                        fig_rf.add_trace(ChoroplethMapTrace(
                            geojson=geojson_v,
                            locations=ids_v,
                            z=vals_v,
                            featureidkey="properties.id",
                            colorscale=color_scale,
                            zmin=_zmin,
                            zmax=_zmax,
                            marker_opacity=0.75,
                            marker_line_width=0.3,
                            marker_line_color="white",
                            colorbar=dict(title=color_label, thickness=14, len=0.7, tickformat=".1f"),
                            showscale=True,
                            name="Voronoi",
                            hovertemplate="Value: %{z:.2f}<extra></extra>",
                        ))
                    elif err_v:
                        st.error(f"Voronoi error: {err_v}")
                    else:
                        st.warning("Voronoi returned no polygons.")

                else:  # Interpolated Raster — filled 0.1° grid cells
                    geojson_r, ids_r, vals_r, err_r = _build_interp_raster(
                        tuple(rf_sel["lon"].tolist()),
                        tuple(rf_sel["lat"].tolist()),
                        tuple(rf_sel[color_col].tolist()),
                    )
                    if ids_r:
                        fig_rf.add_trace(ChoroplethMapTrace(
                            geojson=geojson_r,
                            locations=ids_r,
                            z=vals_r,
                            featureidkey="properties.id",
                            colorscale=color_scale,
                            zmin=_zmin,
                            zmax=_zmax,
                            marker_opacity=0.80,
                            marker_line_width=0,
                            colorbar=dict(title=color_label, thickness=14, len=0.7, tickformat=".1f"),
                            showscale=True,
                            name="Raster",
                            hovertemplate="Value: %{z:.2f} in<extra></extra>",
                        ))
                    elif err_r:
                        st.error(f"Interpolation error: {err_r}")
                    else:
                        st.warning("Interpolation returned no grid cells.")


                fig_rf.update_layout(
                    **_map_layout(
                        style="carto-positron",
                        zoom=5.5,
                        center={"lat": 27.8, "lon": -81.5},
                    ),
                    height=580,
                    margin={"r": 0, "t": 10, "l": 0, "b": 0},
                    uirevision=f"rf_{rf_duration}_{rf_rp}_{rf_horizon}_{rf_ssp}_{rf_spatial}",
                )
                st.plotly_chart(fig_rf, use_container_width=True,
                                config={"scrollZoom": True},
                                key="rf_map")

            # ── Right panel: station selector + time-series chart ────────────
            with detail_col:
                st.markdown("**Station detail**")
                station_names = sorted(rf_sel["station_name"].unique())
                selected_station = st.selectbox(
                    "Select station", station_names, key="rf_station"
                )

                # Pull all horizons + SSPs for this station / duration / return period
                stn_data = rf_df[
                    (rf_df["station_name"]  == selected_station) &
                    (rf_df["duration"]      == rf_duration) &
                    (rf_df["return_period"] == rf_rp)
                ]

                if not stn_data.empty:
                    baseline = stn_data["depth_in"].iloc[0]
                    st.metric("Atlas 14 baseline", f"{baseline:.2f} in")

                    # One line per SSP across horizons
                    fig_ts = go.Figure()
                    for ssp_val in sorted(stn_data["SSP"].unique()):
                        ssp_rows = stn_data[stn_data["SSP"] == ssp_val].sort_values("horizon")
                        fig_ts.add_trace(go.Scatter(
                            x=ssp_rows["horizon"].tolist(),
                            y=ssp_rows["future_depth_in"].tolist(),
                            mode="lines+markers",
                            name=f"SSP{ssp_val}",
                            line=dict(width=2),
                            marker=dict(size=7),
                            error_y=dict(
                                type="data",
                                array=(ssp_rows["future_depth_high_in"]
                                       - ssp_rows["future_depth_in"]).tolist(),
                                arrayminus=(ssp_rows["future_depth_in"]
                                            - ssp_rows["future_depth_low_in"]).tolist(),
                                visible=True,
                                thickness=1.5,
                            ),
                        ))
                    # Baseline horizontal line
                    fig_ts.add_hline(
                        y=baseline, line_dash="dot",
                        line_color="gray", line_width=1.5,
                        annotation_text="baseline",
                        annotation_position="bottom right",
                    )
                    fig_ts.update_layout(
                        title=dict(
                            text=f"{selected_station}<br>"
                                 f"<sup>{rf_duration} / {rf_rp}</sup>",
                            font=dict(size=13),
                        ),
                        xaxis_title="Planning horizon",
                        yaxis_title="Depth (inches)",
                        height=320,
                        plot_bgcolor="#f8f9fa",
                        legend=dict(font=dict(size=10)),
                        margin={"r": 5, "t": 55, "l": 5, "b": 40},
                    )
                    st.plotly_chart(fig_ts, use_container_width=True)

            # ── Summary table + download ──────────────────────────────────────
            st.markdown("---")
            st.markdown(
                f"**All stations — {rf_duration} / {rf_rp} / {rf_horizon} / SSP{rf_ssp}**"
            )
            rf_display = (
                rf_sel[[
                    "station_name", "station_id", "lat", "lon", "elevation_ft",
                    "depth_in", "future_depth_in", "future_depth_low_in",
                    "future_depth_high_in", "change_in", "change_pct", "cf_median",
                ]]
                .rename(columns={
                    "station_name":        "Station",
                    "station_id":          "ID",
                    "elevation_ft":        "Elev (ft)",
                    "depth_in":            "Current (in)",
                    "future_depth_in":     f"Future {rf_horizon} (in)",
                    "future_depth_low_in": "Low (in)",
                    "future_depth_high_in":"High (in)",
                    "change_in":           "Change (in)",
                    "change_pct":          "Change (%)",
                    "cf_median":           "CF",
                })
                .sort_values(f"Future {rf_horizon} (in)", ascending=False)
                .reset_index(drop=True)
            )
            st.dataframe(rf_display, use_container_width=True, hide_index=True)
            st.download_button(
                label="Download filtered data (CSV)",
                data=rf_sel.to_csv(index=False).encode("utf-8"),
                file_name=(
                    f"future_rainfall_{rf_duration}_{rf_rp}"
                    f"_{rf_horizon}_SSP{rf_ssp}.csv"
                ),
                mime="text/csv",
            )


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Florida Population by Elevation (2010–2025)  |  "
    "Author: Bellah Harandi  |  "
    "Supervisors: Ivan David Haigh, Thomas Wahl, Christopher Emrich  |  "
    "University of Central Florida (UCF)  |  2026  |  "
    f"Data: WorldPop 100 m rasters + {DEM_LABEL}"
)
