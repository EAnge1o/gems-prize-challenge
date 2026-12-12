"""Build 20m lidar-derivative channels from USGS 3DEP 10m DEM (20 one-degree tiles).

Top-5 competitor recipe (forum): 20m lidar-derivative U-Net ensembles — scarp
signal lives at 10-30m scale; 100m aggregation destroys it (measured AUC 0.52).

Per tile: reproject 10m DEM to a 10m working window -> slope + 4 hillshades at
10m -> 2x max-pool to 20m -> quantize uint8 -> write window into per-channel
tiled GeoTIFFs aligned to the features grid. Checkpoint per tile.

Channels: slope10, tpi_w20, hill_315, hill_45, hill_135, hill_225  (uint8 0-255)
Output: gems/outputs/dem20m/ch_{name}.tif + a 20m transform json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
DATA = Path(__file__).parent.parent / "gems-prize-reference-solution" / "data"
OUT = Path(__file__).parent / "outputs" / "dem20m"
PROG = OUT / "progress10.json"

BASE = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current"
TILES = [f"n{lat}{lon}" for lat in (40, 39, 38, 37) for lon in ("w117", "w118", "w119", "w120", "w121")]
CH_NAMES = ["slope10", "tpi_w20", "hill_315", "hill_45", "hill_135", "hill_225"]
# uint8 scales
S_SLOPE, S_TPI, S_HILL = 2.5, 40.0, 1.2


def grid():
    with rasterio.open(DATA / "numeric_features.tif") as src:
        return src.crs, src.transform, src.width, src.height


def hillshade(dem, az_deg, alt_deg=45.0):
    gy, gx = np.gradient(dem)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az = np.radians(360.0 - az_deg + 90.0)
    return np.sin(np.radians(alt_deg)) * slope + np.cos(np.radians(alt_deg)) * np.cos(az - aspect) * np.cos(slope)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    crs, tf, W, H = grid()
    F = 2  # 10m -> 20m
    tf20 = rasterio.Affine(tf.a / 5, 0, tf.c, 0, tf.e / 5, tf.f)  # 100m / 5 = 20m
    H20, W20 = H * 5, W * 5
    done = set(json.load(open(PROG))["done"]) if PROG.exists() else set()
    if len(done):
        print(f"resuming with {len(done)} tiles done", flush=True)

    t00 = time.time()
    for k, tile in enumerate(TILES):
        if tile in done:
            continue
        t0 = time.time()
        try:
            url = f"/vsicurl/{BASE}/{tile}/USGS_13_{tile}.tif"
            with rasterio.open(url) as t:
                tb = rasterio.coords.BoundingBox(
                    *transform_bounds(t.crs, crs, *t.bounds, densify_pts=21)
                )
                inv = ~tf
                (cf, rf) = inv * (tb.left, tb.top)
                (cr, rr) = inv * (tb.right, tb.bottom)
                r0 = max(int(min(rf, rr)) - 1, 0)
                r1 = min(int(max(rf, rr)) + 2, H)
                c0 = max(int(min(cf, cr)) - 1, 0)
                c1 = min(int(max(cf, cr)) + 2, W)
                if r1 <= r0 or c1 <= c0:
                    print(f"{tile}: outside grid, skipped")
                    done.add(tile)
                    continue
                # 10m working window (multiple of 2 for pooling)
                R10 = ((r1 - r0) * 5) // 2 * 2
                C10 = ((c1 - c0) * 5) // 2 * 2
                dem = np.full((R10, C10), np.nan, np.float32)
                tf10 = rasterio.Affine(tf.a / 5, 0, tf.c + c0 * tf.a, 0, tf.e / 5, tf.f + r0 * tf.e)
                reproject(rasterio.band(t, 1), dem, dst_transform=tf10, dst_crs=crs,
                          dst_nodata=np.nan, resampling=Resampling.bilinear, num_threads=4)
            ok = np.isfinite(dem)
            if not ok.any():
                print(f"{tile}: no valid px")
                done.add(tile)
                continue
            gz = np.where(ok, dem, 0.0)
            hs = [hillshade(gz, a) for a in (315, 45, 135, 225)]
            sl = np.hypot(*np.gradient(gz))
            # 2x max-pool to 20m
            def pool2(a, how="max"):
                hh = (a.shape[0] // 2) * 2
                ww = (a.shape[1] // 2) * 2
                b = a[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2)
                return b.max(axis=(1, 3)) if how == "max" else b.mean(axis=(1, 3))

            has = pool2(ok.astype(np.float32), "max") > 0
            dm = pool2(np.where(ok, dem, 0.0), "mean")
            nb = ndimage.uniform_filter(np.where(has, dm, 0.0), size=11) / np.maximum(
                ndimage.uniform_filter(has.astype(np.float32), size=11), 1e-6
            )
            tpi = np.where(has, dm - nb, np.nan)
            chans = [
                pool2(np.where(ok, sl, -1e9), "max"),
                tpi,
                *[pool2(np.where(ok, h, -1e9), "max") for h in hs],
            ]
            # quantize uint8
            quants = [
                np.clip(chans[0] / S_SLOPE * 255, 0, 255),
                np.clip((chans[1] + S_TPI) / (2 * S_TPI) * 255, 0, 255),
                *[np.clip(c / S_HILL * 255, 0, 255) for c in chans[2:]],
            ]
            R20, C20 = has.shape
            hr = min(R20, H20 - r0 * 5)
            hc = min(C20, W20 - c0 * 5)
            for j, name in enumerate(CH_NAMES):
                pth = OUT / f"ch_{name}.tif"
                prof = dict(driver="GTiff", height=H20, width=W20, count=1, dtype="uint8",
                            crs=crs, transform=tf20, nodata=255, tiled=True,
                            blockxsize=512, blockysize=512, compress="deflate")
                if not pth.exists():
                    with rasterio.open(pth, "w", **prof) as d0:
                        pass
                with rasterio.open(pth, "r+") as d0:
                    win = rasterio.windows.Window(c0 * 5, r0 * 5, hc, hr)
                    cur = d0.read(1, window=win)
                    v = quants[j][:hr, :hc].astype(np.uint8)
                    v[~has[:hr, :hc]] = 255  # nodata
                    newv = np.where(cur == 255, v, np.fmax(cur, v))  # merge: keep max
                    d0.write(newv, 1, window=win)
            done.add(tile)
            json.dump({"done": sorted(done)}, open(PROG, "w"))
            print(f"{tile}: {hr}x{hc} cells, {time.time() - t0:.0f}s ({len(done)}/{len(TILES)}) total {time.time()-t00:.0f}s", flush=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"{tile}: FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(5)

    print(f"done: {len(done)}/{len(TILES)} -> {OUT}")


if __name__ == "__main__":
    main()
