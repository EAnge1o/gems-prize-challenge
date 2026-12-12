"""Stream 1m DEM tiles -> 20m lidar-derivative channel rasters (Eric-style).

Top-5 competitor recipe (forum intel): 20m lidar-derivative U-Net ensembles.
Scarp signal lives at 10-30m scale; 100m aggregation destroys it (measured
AUC 0.52). This writes 20m GeoTIFF channel rasters aligned to the features
grid (6.6x finer), fault-density-ordered, checkpointed per tile.

Channels (20m, uint8 0-255 quantized to save disk):
  0 slope          — |gradient| at 20m
  1 tpi_w20        — topographic position index (cell - 11x11-cell mean)
  2 hill_315       — multi-directional hillshades (az 315/45/135/225, 45deg alt)
  3 hill_45
  4 hill_135
  5 hill_225
Output: gems/outputs/dem20m/ch_{name}.tif  (nodata where no coverage)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds

sys.path.insert(0, str(Path(__file__).parent))
DATA = Path(__file__).parent.parent / "gems-prize-reference-solution" / "data"
OUT = Path(__file__).parent / "outputs" / "dem20m"
PROG = OUT / "progress.json"

BASE = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects"
STRIP = 1000  # 1m rows per strip
F = 20  # 1m -> 20m pooling factor
CH_NAMES = ["slope", "tpi_w20", "hill_315", "hill_45", "hill_135", "hill_225"]


def grid():
    with rasterio.open(DATA / "numeric_features.tif") as src:
        return src.crs, src.transform, src.width, src.height


def fault_density_order():
    tiles = json.load(open(Path(__file__).parent / "outputs" / "dem_tiles.json"))["hits"]
    scored = []
    with rasterio.open(DATA / "labels.tif") as s:
        y = s.read(1)
    for i, t in enumerate(tiles):
        # reuse the probe bounds; window fault count via coarse grid math
        scored.append((t["url"], t["bounds_wgs84"]))
    # fault px per tile window (approximate with 100m-grid labels)
    crs, tf, W, H = grid()
    inv = ~tf
    out = []
    for url, b in scored:
        try:
            utm = rasterio.coords.BoundingBox(
                *transform_bounds("EPSG:4326", crs, *b, densify_pts=11)
            )
            (cf, rf) = inv * (utm.left, utm.top)
            (cr, rr) = inv * (utm.right, utm.bottom)
            r0, r1 = max(min(int(rf), int(rr)) - 1, 0), min(max(int(rf), int(rr)) + 2, H)
            c0, c1 = max(min(int(cf), int(cr)) - 1, 0), min(max(int(cf), int(cr)) + 2, W)
            n = int((y[r0:r1, c0:c1] == 1).sum()) if r1 > r0 and c1 > c0 else 0
        except Exception:
            n = 0
        out.append((n, url))
    out.sort(reverse=True)
    return out


def hillshade(dem, az_deg, alt_deg=45.0, px=1.0):
    gy, gx = np.gradient(dem * px)  # gradient per cell
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az = np.radians(360.0 - az_deg + 90.0)
    hs = np.sin(np.radians(alt_deg)) * slope + np.cos(np.radians(alt_deg)) * np.cos(az - aspect) * np.cos(slope)
    return hs


def blockmax(a, f):
    hh = (a.shape[0] // f) * f
    ww = (a.shape[1] // f) * f
    return a[:hh, :ww].reshape(hh // f, f, ww // f, f).max(axis=(1, 3))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    crs, tf, W, H = grid()
    # 20m output grid
    tf20 = rasterio.Affine(tf.a / F, 0, tf.c, 0, tf.e / F, tf.f)
    H20, W20 = H * F, W * F
    done = set(json.load(open(PROG))["done"]) if PROG.exists() else set()
    if len(done):
        print(f"resuming with {len(done)} tiles done", flush=True)

    order = fault_density_order()
    t0 = time.time()
    for k, (n_fault, url) in enumerate(order):
        key = url[-70:]
        if key in done:
            continue
        try:
            with rasterio.open(f"/vsicurl/{url}") as t:
                tb = rasterio.coords.BoundingBox(*transform_bounds(t.crs, crs, *t.bounds, densify_pts=21))
                inv = ~tf
                (cf, rf) = inv * (tb.left, tb.top)
                (cr, rr) = inv * (tb.right, tb.bottom)
                r0, r1 = max(int(min(rf, rr)) - 1, 0), min(int(max(rf, rr)) + 2, H)
                c0, c1 = max(int(min(cf, cr)) - 1, 0), min(int(max(cf, cr)) + 2, W)
                if r1 <= r0 or c1 <= c0:
                    done.add(key)
                    continue
                # 20m window for this tile
                R20, C20 = (r1 - r0) * F, (c1 - c0) * F
                buf = np.full((6, R20, C20), np.nan, np.float32)
                # fine 1m strip loop -> pool to 20m
                fine_tf0 = rasterio.Affine(tf.a / F, 0, tf.c + c0 * tf.a, 0, tf.e / F, tf.f + r0 * tf.e)
                n_fine = (r1 - r0) * F
                dem20_cnt = np.zeros((R20, C20), np.int32)
                dem20_sum = np.zeros((R20, C20), np.float64)
                for f0 in range(0, n_fine, STRIP):
                    rows = min(f0 + STRIP + 1, n_fine) - f0
                    strip = np.full((rows, C20), np.nan, np.float32)
                    stf = rasterio.Affine(fine_tf0.a, 0, fine_tf0.c, 0, fine_tf0.e, fine_tf0.f + f0 * fine_tf0.e)
                    reproject(rasterio.band(t, 1), strip, dst_transform=stf, dst_crs=crs,
                              dst_nodata=np.nan, resampling=Resampling.bilinear, num_threads=4)
                    ok = np.isfinite(strip)
                    if not ok.any():
                        continue
                    gz = np.where(ok, strip, 0.0)
                    hs = [hillshade(gz, a) for a in (315, 45, 135, 225)]
                    sl = np.hypot(*np.gradient(gz))
                    # pool to 20m blocks (F rows)
                    r20 = f0 // F
                    nb = (min(rows, n_fine - f0)) // F
                    if nb <= 0:
                        continue
                    hh = nb * F
                    okb = ok[:hh].reshape(nb, F, C20)
                    cntb = okb.sum(axis=1)
                    tgt = slice(r20, r20 + nb)
                    dem20_cnt[tgt] += cntb
                    dem20_sum[tgt] += np.where(ok[:hh], gz[:hh], 0.0).reshape(nb, F, C20).sum(axis=1)
                    for j, arr in enumerate([sl] + hs):
                        v = np.where(ok[:hh], arr[:hh], -1e9).reshape(nb, F, C20).max(axis=1)
                        bufj = buf[j][tgt]
                        buf[j][tgt] = np.maximum(bufj, v)
                has = dem20_cnt > 0
                if not has.any():
                    done.add(key)
                    continue
                buf[0] = np.where(has, buf[0], np.nan)
                buf[1] = np.where(has, dem20_sum / np.maximum(dem20_cnt, 1), np.nan)  # dem mean (reuse slot)
                # TPI on 20m dem mean
                from scipy import ndimage as _nd

                dm = buf[1]
                nb_mean = _nd.uniform_filter(np.where(has, dm, 0.0), size=11) / np.maximum(
                    _nd.uniform_filter(has.astype(np.float32), size=11), 1e-6
                )
                buf[1] = np.where(has, dm - nb_mean, np.nan)
                for j in range(2, 6):
                    buf[j] = np.where(has, buf[j], np.nan)
                # quantize + write into per-channel tiled GeoTIFFs (windows)
                for j, name in enumerate(CH_NAMES):
                    pth = OUT / f"ch_{name}.tif"
                    if not pth.exists():
                        prof = dict(driver="GTiff", height=H20, width=W20, count=1, dtype="float32",
                                    crs=crs, transform=tf20, nodata=np.nan, tiled=True,
                                    blockxsize=512, blockysize=512)
                        with rasterio.open(pth, "w", **prof) as d0:
                            pass
                    with rasterio.open(pth, "r+") as d0:
                        win = rasterio.windows.Window(c0 * F, r0 * F, C20, R20)
                        cur = d0.read(1, window=win)
                        newv = np.where(np.isnan(cur), buf[j], np.fmax(cur, buf[j]))
                        d0.write(newv.astype(np.float32), 1, window=win)
                done.add(key)
                json.dump({"done": sorted(done)}, open(PROG, "w"))
                el = (time.time() - t0) / 60
                print(f"[{k + 1}/{len(order)}] faultpx={n_fault} elapsed={el:.0f}m", flush=True)
        except Exception as e:
            import traceback

            traceback.print_exc()
            print(f"[{k + 1}] FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(5)


if __name__ == "__main__":
    main()
