"""Rank feature bands by discriminative power for fault pixels (AUC), plus
gradient-magnitude AUC (traces often show as edges in geophysical rasters)."""

import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
DATA = Path(__file__).parent.parent / "gems-prize-reference-solution" / "data"


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC, oriented so >0.5 means pos tends to be larger."""
    s = np.concatenate([pos, neg])
    lab = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[lab == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    with rasterio.open(DATA / "numeric_features.tif") as src:
        X = src.read().astype(np.float32)
    with rasterio.open(DATA / "labels.tif") as src:
        y = src.read(1)
    valid = y >= 0
    fault = (y == 1) & valid

    rng = np.random.default_rng(0)
    neg_all = np.argwhere(valid & ~fault)
    neg = neg_all[rng.random(len(neg_all)) < 0.05]
    pos = np.argwhere(fault)
    print(f"{len(pos)} pos px, {len(neg)} sampled neg px")

    print("band | desc-key | AUC(value) | AUC(|grad|)")
    for b in range(X.shape[0]):
        band = X[b].copy()
        band[band < -1e38] = np.nan
        pv = band[pos[:, 0], pos[:, 1]]
        nv = band[neg[:, 0], neg[:, 1]]
        pv, nv = pv[np.isfinite(pv)], nv[np.isfinite(nv)]
        a_val = auc(pv, nv) if min(len(pv), len(nv)) > 100 else np.nan

        sm = np.nan_to_num(band, nan=0.0)
        g = np.hypot(ndimage.sobel(sm, 0), ndimage.sobel(sm, 1))
        pg = g[pos[:, 0], pos[:, 1]]
        ng = g[neg[:, 0], neg[:, 1]]
        a_grad = auc(pg, ng) if len(pg) > 100 else np.nan

        name = {1: "mag_anom", 2: "mag_rtp", 3: "mag_hgrad", 4: "strain_inv2", 5: "grav_slope",
                6: "mag_tilt", 7: "strain_shear", 8: "strain_dilat", 9: "mag_vgrad", 10: "eq_dist",
                11: "grav_vgrad", 12: "elev_detrend", 13: "grav_anom", 14: "mag_tmi", 15: "depth_base",
                16: "eq_intensity", 17: "conductivity", 18: "grav_hgrad", 19: "elev_slope"}.get(b + 1, "?")
        print(f"{b+1:2d} | {name:14s} | {max(a_val, 1 - a_val):.3f} | {max(a_grad, 1 - a_grad):.3f}")


if __name__ == "__main__":
    main()
