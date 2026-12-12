"""Build 100m DEM-derived channels from USGS 3DEP 1/3-arc-second (~10m) DEM.

Streams 20 one-degree tiles over /vsicurl (no disk usage). Per tile, reprojects
ONLY the tile's footprint window to a 10m working grid (~400MB peak), computes
10m slope, aggregates to 100m cells, accumulates into the full grid. TPI is
computed once at the end on the accumulated 100m grid.

Channels: dem_mean, dem_std(roughness), slope_mean, slope_max, tpi.
Checkpoint per tile. Output: gems/outputs/dem_channels.npy (H, W, 5).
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
OUT = Path(__file__).parent / "outputs"
PROG = OUT / "dem_channels_progress.json"

BASE = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current"
TILES = [f"n{lat}{lon}" for lat in (40, 39, 38, 37) for lon in ("w117", "w118", "w119", "w120", "w121")]
N_CELL = 10  # subcells per 100m cell


def tile_window(bounds_utm, grid_transform, H, W):
    """100m-grid [r0:r1, c0:c1] window covered by a UTM bbox (clamped, padded 1 cell)."""
    inv = ~grid_transform
    cols_f, rows_f = inv * (bounds_utm.left, bounds_utm.top)
    cols_r, rows_r = inv * (bounds_utm.right, bounds_utm.bottom)
    r0 = max(int(min(rows_f, rows_r)) - 1, 0)
    r1 = min(int(max(rows_f, rows_r)) + 2, H)
    c0 = max(int(min(cols_f, cols_r)) - 1, 0)
    c1 = min(int(max(cols_f, cols_r)) + 2, W)
    return r0, r1, c0, c1


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    with rasterio.open(DATA / "numeric_features.tif") as src:
        G = {"crs": src.crs, "transform": src.transform, "width": src.width, "height": src.height}
        H, W = src.height, src.width
    fine_tf = rasterio.Affine(
        G["transform"].a / N_CELL, 0, G["transform"].c,
        0, G["transform"].e / N_CELL, G["transform"].f,
    )
    done = set(json.load(open(PROG))["done"]) if PROG.exists() else set()
    acc = np.zeros((4, H, W), np.float64)
    cnt = np.zeros((H, W), np.int16)
    if (OUT / "dem_channels_acc.npz").exists():
        z = np.load(OUT / "dem_channels_acc.npz")
        acc, cnt = z["acc"], z["cnt"]
        print(f"resumed with {len(done)} tiles done", flush=True)

    for k, tile in enumerate(TILES):
        if tile in done:
            continue
        t0 = time.time()
        try:
            url = f"/vsicurl/{BASE}/{tile}/USGS_13_{tile}.tif"
            with rasterio.open(url) as t:
                tb = rasterio.coords.BoundingBox(
                    *transform_bounds(t.crs, G["crs"], *t.bounds, densify_pts=21)
                )
                r0, r1, c0, c1 = tile_window(tb, G["transform"], H, W)
                if r1 <= r0 or c1 <= c0:
                    print(f"{tile}: outside grid, skipped")
                    done.add(tile)
                    continue
                fh, fw = (r1 - r0) * N_CELL, (c1 - c0) * N_CELL
                dem = np.full((fh, fw), np.nan, np.float32)
                band_tf = rasterio.Affine(
                    fine_tf.a, 0, fine_tf.c + c0 * G["transform"].a,
                    0, fine_tf.e, fine_tf.f + (r0 * N_CELL) * fine_tf.e,
                )
                reproject(
                    rasterio.band(t, 1), dem,
                    dst_transform=band_tf, dst_crs=G["crs"],
                    dst_nodata=np.nan, resampling=Resampling.bilinear, num_threads=4,
                )
            valid = np.isfinite(dem)
            if not valid.any():
                print(f"{tile}: no valid pixels in window")
                done.add(tile)
                continue
            px = abs(fine_tf.a)
            gz = np.where(valid, dem, 0.0)
            gy, gx = np.gradient(gz)
            slope = np.hypot(gx / px, gy / px)
            slope[~valid] = np.nan

            def blocksum(a):
                hh = (fh // N_CELL) * N_CELL
                ww = (fw // N_CELL) * N_CELL
                return a[:hh, :ww].reshape(hh // N_CELL, N_CELL, ww // N_CELL, N_CELL).sum(axis=(1, 3))

            def blockmax(a):
                hh = (fh // N_CELL) * N_CELL
                ww = (fw // N_CELL) * N_CELL
                return a[:hh, :ww].reshape(hh // N_CELL, N_CELL, ww // N_CELL, N_CELL).max(axis=(1, 3))

            nsub = blocksum(valid.astype(np.float32))
            has = (nsub > 0).astype(np.float64)
            mean = blocksum(np.where(valid, dem, 0.0)) / np.maximum(nsub, 1)
            var = np.maximum(blocksum(np.where(valid, dem, 0.0) ** 2) / np.maximum(nsub, 1) - mean**2, 0)
            ch = np.stack(
                [
                    mean,
                    np.sqrt(var),
                    blocksum(np.nan_to_num(slope) * valid) / np.maximum(nsub, 1),
                    np.maximum(blockmax(np.where(np.isfinite(slope), slope, -1.0)), 0),
                ]
            )
            hr, hc = has.shape
            acc[:, r0 : r0 + hr, c0 : c0 + hc] += ch * has[None]
            cnt[r0 : r0 + hr, c0 : c0 + hc] += has.astype(np.int16)
            done.add(tile)
            np.savez_compressed(OUT / "dem_channels_acc.npz", acc=acc, cnt=cnt)
            json.dump({"done": sorted(done)}, open(PROG, "w"))
            print(f"{tile}: {hr}x{hc} cells, {time.time() - t0:.0f}s ({len(done)}/{len(TILES)})", flush=True)
        except Exception as e:
            print(f"{tile}: FAILED {type(e).__name__}: {str(e)[:150]}", flush=True)
            time.sleep(5)

    with np.errstate(invalid="ignore", divide="ignore"):
        dem_mean = np.where(cnt > 0, acc[0] / np.maximum(cnt, 1), np.nan).astype(np.float32)
        chans = np.stack(
            [
                dem_mean,
                (acc[1] / np.maximum(cnt, 1)).astype(np.float32),
                (acc[2] / np.maximum(cnt, 1)).astype(np.float32),
                acc[3].astype(np.float32),
            ]
        )
    # TPI: 100m cell mean minus 5x5-cell neighborhood mean (valid-mask aware)
    has = (cnt > 0).astype(np.float32)
    nb = ndimage.uniform_filter(np.where(cnt > 0, dem_mean, 0.0), size=5) / np.maximum(
        ndimage.uniform_filter(has, size=5), 1e-6
    )
    tpi = np.where(cnt > 0, dem_mean - nb, np.nan).astype(np.float32)
    chans = np.concatenate([chans, tpi[None]], axis=0).astype(np.float32)
    np.save(OUT / "dem_channels.npy", np.moveaxis(chans, 0, -1))
    print(f"saved {OUT / 'dem_channels.npy'}  coverage: {(cnt > 0).mean():.1%}")


if __name__ == "__main__":
    main()
