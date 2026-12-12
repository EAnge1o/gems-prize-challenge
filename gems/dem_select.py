"""Select which 1m DEM tiles (from tnm_items.json) intersect the GEMS valid area.

Reads only raster HEADERS via GDAL /vsicurl (a few KB each) — no bulk download.
Output: gems/outputs/dem_tiles.json with intersecting tile URLs + coverage stats.
"""

import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform_bounds

sys.path.insert(0, str(Path(__file__).parent))
DATA = Path(__file__).parent.parent / "gems-prize-reference-solution" / "data"
OUT = Path(__file__).parent / "outputs" / "dem_tiles.json"


def probe_one(url: str, aoi_wgs):
    """Header-only read of one tile; returns (entry, error). Retries on throttling."""
    import time

    last = None
    for attempt in range(3):
        try:
            with rasterio.open(f"/vsicurl/{url}") as t:  # header-only read
                b = t.bounds
                crs = t.crs
            if crs is None or crs.to_epsg() != 4326:
                b = rasterio.coords.BoundingBox(
                    *transform_bounds(crs, "EPSG:4326", *b, densify_pts=21)
                )
            hit = (
                b.left < aoi_wgs.right
                and b.right > aoi_wgs.left
                and b.bottom < aoi_wgs.top
                and b.top > aoi_wgs.bottom
            )
            if hit:
                return {"url": url, "bounds_wgs84": [round(v, 6) for v in b]}, None
            return None, None
        except Exception as e:  # transient S3 throttling -> backoff and retry
            last = f"{type(e).__name__}: {str(e)[:150]}"
            time.sleep(2 * (attempt + 1))
    return None, last


def main():
    urls = json.load(open(DATA / "tnm_items.json", encoding="utf-8-sig"))
    print(f"{len(urls)} tile URLs")

    with rasterio.open(DATA / "numeric_features.tif") as src:
        aoi = src.bounds  # EPSG:32611
        aoi_pad = rasterio.coords.BoundingBox(
            aoi.left - 5000, aoi.bottom - 5000, aoi.right + 5000, aoi.top + 5000
        )
    aoi_wgs = rasterio.coords.BoundingBox(
        *transform_bounds("EPSG:32611", "EPSG:4326", *aoi_pad, densify_pts=21)
    )
    print(f"AOI (UTM11N): {aoi}")
    print(f"AOI (WGS84):  {tuple(round(v, 4) for v in aoi_wgs)}")

    from concurrent.futures import ThreadPoolExecutor

    hits, fails = [], {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for i, (url, (entry, err)) in enumerate(zip(urls, ex.map(lambda u: probe_one(u, aoi_wgs), urls))):
            if entry:
                hits.append(entry)
            if err:
                fails[url] = err
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(urls)} probed, {len(hits)} intersect, {len(fails)} failed", flush=True)
                if fails:
                    k, v = next(iter(fails.items()))
                    print(f"    e.g. {k[-60:]} -> {v[:160]}", flush=True)

    print(f"\n{len(hits)} tiles intersect the padded AOI ({len(fails)} failed)")
    OUT.parent.mkdir(exist_ok=True, parents=True)
    json.dump({"aoi_wgs84": list(aoi_wgs), "hits": hits, "fails": fails}, open(OUT, "w"), indent=1)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
