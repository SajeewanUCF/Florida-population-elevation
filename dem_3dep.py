"""
USGS 3DEP seamless DEM for Florida — ~30 m (1 arc-second) or ~10 m (1/3 arc-second).

The dashboard used data/dem_florida_100m.tif (3 arc-second, ~90 m). This module
gives it a finer DEM without committing gigabytes to GitHub:

  * build_vrt()      — writes a tiny GDAL VRT (a few KB) that mosaics the USGS
                       3DEP 1°×1° tiles straight from the public USGS bucket
                       (Cloud-Optimized GeoTIFFs, read on demand over HTTP range
                       requests via /vsicurl/). Works on Streamlit Cloud.
  * download_mosaic() — optional: downloads the same tiles into one local,
                       tiled, compressed GeoTIFF with overviews (fast, offline;
                       several hundred MB at 30 m, so keep it out of git).

Source: USGS 3D Elevation Program (3DEP) seamless DEMs, "current" release.
  https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/current/n28w082/USGS_1_n28w082.tif
CRS EPSG:4269 (NAD83, geographic), vertical datum NAVD88 (metres), float32,
nodata -999999. Each tile is 1°×1° plus a 6-pixel overlap on every side and is
named after its north-west corner. Open ocean is nodata (unlike the old 100 m
DEM, which filled the sea with 0.0).

Usage (from the repo root):
    python dem_3dep.py vrt                  # data/dem_florida_30m.vrt  (commit this)
    python dem_3dep.py vrt --product 13     # data/dem_florida_10m.vrt
    python dem_3dep.py download             # data/dem_florida_30m.tif  (local only)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from xml.sax.saxutils import escape

# GDAL network settings for reading COGs over HTTP. Must be set before rasterio
# opens anything remote; setdefault so deployers can override.
for _k, _v in {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",       # don't list the bucket
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff,.vrt",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "VSI_CACHE": "TRUE",
    "VSI_CACHE_SIZE": str(64 * 1024 * 1024),
    "GDAL_CACHEMAX": "512",
}.items():
    os.environ.setdefault(_k, _v)

import numpy as np
import rasterio
from rasterio.windows import Window

USGS_BASE = os.environ.get(
    "USGS_3DEP_BASE", "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation"
)

# product code -> (label, nominal resolution in metres, output stem)
PRODUCTS = {
    "1":  ("USGS 3DEP 1 arc-second (~30 m)",   30, "dem_florida_30m"),
    "13": ("USGS 3DEP 1/3 arc-second (~10 m)", 10, "dem_florida_10m"),
}

# Florida extent incl. the Keys and the western Panhandle (lon/lat, NAD83).
FL_BOUNDS = (-87.64, 24.39, -79.97, 31.01)

NODATA = -999999.0

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_BASE_DIR, "data")


def tile_url(product: str, lat_n: int, lon_w: int) -> str:
    """URL of the 3DEP tile whose north-west corner is (lat_n °N, lon_w °W)."""
    name = f"n{lat_n:02d}w{lon_w:03d}"
    return f"{USGS_BASE}/{product}/TIFF/current/{name}/USGS_{product}_{name}.tif"


def candidate_tiles(product: str, bounds=FL_BOUNDS):
    """All 1° tile URLs that intersect `bounds` (some are open ocean and don't exist)."""
    west, south, east, north = bounds
    urls = []
    for lat_n in range(math.floor(south) + 1, math.ceil(north) + 1):
        for lon in range(math.floor(west), math.ceil(east)):
            urls.append(tile_url(product, lat_n, -lon))   # lon is negative (°W)
    return urls


def _gdal_path(url: str) -> str:
    return url if not url.startswith("http") else "/vsicurl/" + url


def _probe(url: str):
    """Open a tile header; return its metadata or None if the tile doesn't exist."""
    try:
        with rasterio.open(_gdal_path(url)) as src:
            bx, by = src.block_shapes[0]
            return {
                "path": _gdal_path(url),
                "width": src.width, "height": src.height,
                "transform": src.transform,
                "crs_wkt": src.crs.to_wkt() if src.crs else None,
                "nodata": src.nodata if src.nodata is not None else NODATA,
                "block": (by, bx),
            }
    except Exception:
        return None


def list_tiles(product: str = "1", bounds=FL_BOUNDS, workers: int = 16):
    """Probe every candidate tile in parallel; return metadata for those that exist."""
    urls = candidate_tiles(product, bounds)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        found = [t for t in pool.map(_probe, urls) if t is not None]
    if not found:
        raise RuntimeError(
            "No USGS 3DEP tiles could be opened. Check internet access to "
            f"{USGS_BASE} (or set USGS_3DEP_BASE)."
        )
    return found


def vrt_xml(tiles) -> str:
    """Build a VRT mosaic of 3DEP tiles. All tiles share one pixel grid."""
    res_x = tiles[0]["transform"].a
    res_y = -tiles[0]["transform"].e
    left = min(t["transform"].c for t in tiles)
    top = max(t["transform"].f for t in tiles)
    right = max(t["transform"].c + t["width"] * res_x for t in tiles)
    bottom = min(t["transform"].f - t["height"] * res_y for t in tiles)
    width = int(round((right - left) / res_x))
    height = int(round((top - bottom) / res_y))
    crs_wkt = next((t["crs_wkt"] for t in tiles if t["crs_wkt"]), None) or \
        rasterio.crs.CRS.from_epsg(4269).to_wkt()

    # Sort so tiles are listed north→south, west→east (deterministic file).
    tiles = sorted(tiles, key=lambda t: (-t["transform"].f, t["transform"].c))
    parts = [
        f'<VRTDataset rasterXSize="{width}" rasterYSize="{height}">',
        f'  <SRS dataAxisToSRSAxisMapping="2,1">{escape(crs_wkt)}</SRS>',
        f"  <GeoTransform>{left!r}, {res_x!r}, 0.0, {top!r}, 0.0, {-res_y!r}</GeoTransform>",
        '  <VRTRasterBand dataType="Float32" band="1">',
        f"    <NoDataValue>{NODATA:.0f}</NoDataValue>",
    ]
    for t in tiles:
        xoff = int(round((t["transform"].c - left) / res_x))
        yoff = int(round((top - t["transform"].f) / res_y))
        by, bx = t["block"]
        parts += [
            "    <ComplexSource>",
            f'      <SourceFilename relativeToVRT="0">{escape(t["path"])}</SourceFilename>',
            "      <SourceBand>1</SourceBand>",
            f'      <SourceProperties RasterXSize="{t["width"]}" RasterYSize="{t["height"]}" '
            f'DataType="Float32" BlockXSize="{bx}" BlockYSize="{by}" />',
            f'      <SrcRect xOff="0" yOff="0" xSize="{t["width"]}" ySize="{t["height"]}" />',
            f'      <DstRect xOff="{xoff}" yOff="{yoff}" xSize="{t["width"]}" ySize="{t["height"]}" />',
            f'      <NODATA>{t["nodata"]:.0f}</NODATA>',
            "    </ComplexSource>",
        ]
    parts += ["  </VRTRasterBand>", "</VRTDataset>", ""]
    return "\n".join(parts)


def default_path(product: str, ext: str) -> str:
    return os.path.join(DATA_DIR, PRODUCTS[product][2] + ext)


def build_vrt(product: str = "1", out_path: str | None = None, bounds=FL_BOUNDS) -> str:
    out_path = out_path or default_path(product, ".vrt")
    tiles = list_tiles(product, bounds)
    xml = vrt_xml(tiles)
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        f.write(xml)
    os.replace(tmp, out_path)           # atomic — a half-written VRT never appears
    print(f"Wrote {out_path}: {len(tiles)} tiles, {PRODUCTS[product][0]}")
    return out_path


def download_mosaic(product: str = "1", out_path: str | None = None,
                    bounds=FL_BOUNDS, strip_rows: int = 2048) -> str:
    """Copy the VRT mosaic, clipped to `bounds`, into one local tiled GeoTIFF."""
    out_path = out_path or default_path(product, ".tif")
    vrt_path = default_path(product, ".vrt")
    if not os.path.exists(vrt_path):
        build_vrt(product, vrt_path, bounds)

    from rasterio.windows import from_bounds
    from rasterio.enums import Resampling

    with rasterio.open(vrt_path) as src:
        win = from_bounds(*bounds, transform=src.transform)
        win = win.round_offsets().round_lengths().intersection(
            Window(0, 0, src.width, src.height))
        profile = dict(
            driver="GTiff", dtype="float32", count=1, crs=src.crs,
            width=int(win.width), height=int(win.height),
            transform=src.window_transform(win), nodata=NODATA,
            tiled=True, blockxsize=512, blockysize=512,
            compress="deflate", predictor=3, zlevel=6, BIGTIFF="IF_SAFER",
        )
        tmp = out_path + ".tmp.tif"
        with rasterio.open(tmp, "w", **profile) as dst:
            for r0 in range(0, int(win.height), strip_rows):
                n = min(strip_rows, int(win.height) - r0)
                rw = Window(win.col_off, win.row_off + r0, win.width, n)
                arr = src.read(1, window=rw)
                dst.write(arr, 1, window=Window(0, r0, win.width, n))
                print(f"  rows {r0 + n:,}/{int(win.height):,}", end="\r", flush=True)
            print()
            dst.build_overviews([2, 4, 8, 16, 32], Resampling.average)
            dst.update_tags(ns="rio_overview", resampling="average")
            dst.update_tags(SOURCE=PRODUCTS[product][0], VERTICAL_DATUM="NAVD88 (m)")
    os.replace(tmp, out_path)
    print(f"Wrote {out_path} ({os.path.getsize(out_path) / 1e6:.0f} MB)")
    return out_path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["vrt", "download", "list"])
    p.add_argument("--product", choices=sorted(PRODUCTS), default="1",
                   help="1 = 1 arc-second (~30 m, default); 13 = 1/3 arc-second (~10 m)")
    p.add_argument("--out", default=None, help="output path (default: data/dem_florida_<res>.<ext>)")
    a = p.parse_args(argv)
    if a.action == "list":
        for t in list_tiles(a.product):
            print(t["path"])
    elif a.action == "vrt":
        build_vrt(a.product, a.out)
    else:
        download_mosaic(a.product, a.out)


if __name__ == "__main__":
    sys.exit(main())
