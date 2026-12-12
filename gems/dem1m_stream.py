"""Stream ALL 894 organizer-provided 1m DEM tiles -> 100m scarp-lineament channels.

Memory-safe strip pipeline (no disk for sources, /vsicurl streams bytes):
  per tile: 1m strips (500 rows) -> 10m slope+dem via max/mean pooling
            -> 100m cells -> global accumulators (checkpointed)
Tile order: known-fault pixel count per tile footprint (descending), so the
most valuable tiles finish first; the job can be stopped/evaluated anytime.

Channels: slope1m_max, slope1m_mean, dem1m_mean, tpi100 (computed at the end).
Output: gems/outputs/dem1m_channels.npy  (H, W, 4)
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
PROG = OUT / "dem1m_progress.json"
STRIP = 500  # 1m rows per strip (multiple of 10)
SUB = 10  # 1m -> 10m pooling factor


def grid():
    with rasterio.open(DATA / "numeric_features.tif") as src:
        return src.crs, src.transform, src.width, src.height


def fault_density_order():
    """Order tile URLs by number of known-fault px in their footprint (desc)."""
    import json as _json

    crs, tf, W, H = grid()
    with rasterio.open(DATA / "labels.tif") as s:
        y = s.read(1)
    inv = ~tf
    scored = []
    tiles = _json.load(open(OUT / "dem_tiles.json"))["hits"]
    for i, t in enumerate(tiles):
        b = t["bounds_wgs84"]
        try:
            utm = transform_bounds("EPSG:4326", crs, *b, densify_pts=11)
        except Exception:
            scored.append((0, i, t["url"]))
            continue
        bb = rasterio.coords.BoundingBox(*utm)
        (cf, rf) = inv * (bb.left, bb.top)
        (cr, rr) = inv * (bb.right, bb.bottom)
        r0, r1 = max(min(int(rf), int(rr)) - 1, 0), min(max(int(rf), int(rr)) + 2, H)
        c0, c1 = max(min(int(cf), int(cr)) - 1, 0), min(max(int(cf), int(cr)) + 2, W)
        n = int((y[r0:r1, c0:c1] == 1).sum()) if r1 > r0 and c1 > c0 else 0
        scored.append((n, i, t["url"]))
    scored.sort(reverse=True)
    return scored


def process_tile(url: str, crs, tf, W: int, H: int, acc: np.ndarray, cnt: np.ndarray):
    with rasterio.open(f"/vsicurl/{url}") as t:
        tb = rasterio.coords.BoundingBox(*transform_bounds(t.crs, crs, *t.bounds, densify_pts=21))
        inv = ~tf
        (cf, rf) = inv * (tb.left, tb.top)
        (cr, rr) = inv * (tb.right, tb.bottom)
        r0 = max(int(min(rf, rr)) - 1, 0)
        r1 = min(int(max(rf, rr)) + 2, H)
        c0 = max(int(min(cf, cr)) - 1, 0)
        c1 = min(int(max(cf, cr)) + 2, W)
        if r1 <= r0 or c1 <= c0:
            return 0
        R, C = r1 - r0, c1 - c0
        buf10 = np.zeros((3, R * SUB, C * SUB), np.float32)  # slope_max, slope_sum, dem_sum
        n10 = np.zeros((R * SUB, C * SUB), np.int32)

        fine_tf = rasterio.Affine(tf.a / SUB, 0, tf.c + c0 * tf.a, 0, tf.e / SUB, tf.f + r0 * tf.e)
        n_fine_rows = R * SUB
        px = abs(tf.a) / SUB
        for f0 in range(0, n_fine_rows, STRIP):
            halo0 = max(f0 - 1, 0)
            rows = min(f0 + STRIP + 1, n_fine_rows) - halo0
            strip = np.full((rows, C * SUB), np.nan, np.float32)
            strip_tf = rasterio.Affine(fine_tf.a, 0, fine_tf.c, 0, fine_tf.e, fine_tf.f + halo0 * fine_tf.e)
            reproject(
                rasterio.band(t, 1), strip,
                dst_transform=strip_tf, dst_crs=crs,
                dst_nodata=np.nan, resampling=Resampling.bilinear, num_threads=4,
            )
            ok = np.isfinite(strip)
            if not ok.any():
                continue
            gz = np.where(ok, strip, 0.0)
            gy, gx = np.gradient(gz)
            slope = np.hypot(gx / px, gy / px)
            slope[~ok] = np.nan
            # interior rows only (gradient edge effects); f0 is a multiple of SUB
            i0 = f0 - halo0  # index of global f0 within strip
            seg = slice(i0, min(i0 + STRIP, rows))
            nblk_rows = seg.stop - seg.start
            if nblk_rows < SUB:
                continue
            hh = (nblk_rows // SUB) * SUB
            sl = slope[seg.start : seg.start + hh]
            dz = strip[seg.start : seg.start + hh]
            valid = np.isfinite(sl) & np.isfinite(dz)
            if not valid.any():
                continue
            r10 = f0 // SUB  # global 10m row of this strip's first block
            b_max = np.where(valid, sl, -1.0).reshape(hh // SUB, SUB, C * SUB).max(axis=1)
            b_ss = (np.nan_to_num(sl, nan=0.0) * valid).reshape(hh // SUB, SUB, C * SUB).sum(axis=1)
            b_dz = (np.nan_to_num(dz, nan=0.0) * valid).reshape(hh // SUB, SUB, C * SUB).sum(axis=1)
            b_n = valid.reshape(hh // SUB, SUB, C * SUB).sum(axis=1)
            tgt = slice(r10, r10 + hh // SUB)
            buf10[0, tgt] = np.maximum(buf10[0, tgt], b_max)
            buf10[1, tgt] += b_ss
            buf10[2, tgt] += b_dz
            n10[tgt] += b_n
        has = (n10 > 0).astype(np.float32)
        if not has.any():
            return 0
        # 10m -> 100m cells
        Rb, Cb = (R * SUB) // SUB, (C * SUB) // SUB  # = R, C in 10m units

        def pool(a, how="sum"):
            hh = a.shape[0] // SUB * SUB
            ww = a.shape[1] // SUB * SUB
            b = a[:hh, :ww].reshape(hh // SUB, SUB, ww // SUB, SUB)
            return b.max(axis=(1, 3)) if how == "max" else b.sum(axis=(1, 3))

        h100 = pool(has, "max") > 0
        n100 = pool(n10.astype(np.float64), "sum")
        s_max = pool(np.where(n10 > 0, buf10[0], -1).astype(np.float64), "max")
        s_mean = pool(buf10[1].astype(np.float64), "sum") / np.maximum(n100, 1)
        d_mean = pool(buf10[2].astype(np.float64), "sum") / np.maximum(n100, 1)
        hr, hc = h100.shape
        acc[0, r0 : r0 + hr, c0 : c0 + hc] += np.where(h100, s_max, 0) * h100
        acc[1, r0 : r0 + hr, c0 : c0 + hc] += np.where(h100, s_mean, 0) * h100
        acc[2, r0 : r0 + hr, c0 : c0 + hc] += np.where(h100, d_mean, 0) * h100
        cnt[r0 : r0 + hr, c0 : c0 + hc] += h100.astype(np.int16)
        return hr * hc


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    crs, tf, W, H = grid()
    done = set(json.load(open(PROG))["done"]) if PROG.exists() else set()
    acc = np.zeros((3, H, W), np.float64)
    cnt = np.zeros((H, W), np.int16)
    if (OUT / "dem1m_acc.npz").exists():
        z = np.load(OUT / "dem1m_acc.npz")
        acc, cnt, done = z["acc"], z["cnt"], set(json.load(open(PROG))["done"])
        print(f"resumed: {len(done)} tiles done", flush=True)

    order = fault_density_order()
    t0 = time.time()
    for k, (n_fault, i, url) in enumerate(order):
        key = url[-60:]
        if key in done:
            continue
        try:
            cells = process_tile(url, crs, tf, W, H, acc, cnt)
            done.add(key)
            json.dump({"done": sorted(done)}, open(PROG, "w"))
            np.savez_compressed(OUT / "dem1m_acc.npz", acc=acc, cnt=cnt)
            el = time.time() - t0
            print(f"[{k + 1}/{len(order)}] faultpx={n_fault} cells={cells} elapsed={el / 60:.0f}m", flush=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[{k + 1}] FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(10)

    with np.errstate(invalid="ignore", divide="ignore"):
        s_max = np.where(cnt > 0, acc[0] / np.maximum(cnt, 1), np.nan).astype(np.float32)
        s_mean = np.where(cnt > 0, acc[1] / np.maximum(cnt, 1), np.nan).astype(np.float32)
        d_mean = np.where(cnt > 0, acc[2] / np.maximum(cnt, 1), np.nan).astype(np.float32)
    has = (cnt > 0).astype(np.float32)
    nb = ndimage.uniform_filter(np.where(cnt > 0, d_mean, 0.0), size=5) / np.maximum(
        ndimage.uniform_filter(has, size=5), 1e-6
    )
    tpi = np.where(cnt > 0, d_mean - nb, np.nan).astype(np.float32)
    chans = np.stack([s_max, s_mean, d_mean, tpi], axis=-1).astype(np.float32)
    np.save(OUT / "dem1m_channels.npy", chans)
    print(f"saved {OUT / 'dem1m_channels.npy'}  coverage {(cnt > 0).mean():.1%}")


if __name__ == "__main__":
    main()
