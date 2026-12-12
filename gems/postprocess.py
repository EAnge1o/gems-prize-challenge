"""Metric-aware post-processing for GEMS fault probability rasters.

Pipeline: raw model probability p  ->
    1. Gaussian smoothing (sigma)
    2. threshold + rescale to [0, 1]  ((p - t) / (hi - t))
    3. exploration layer: add q * dilated-core proximity, where cores are
       pixels with p >= core_thresh, dilated by `dilate_px`, proximity decays
       linearly from 1 at the core to 0 at `dilate_px` away
    4. clip to [0, 1]

Parameters (sigma, t, hi, q, core_thresh, dilate_px) are tuned by coordinate
ascent against the local DTI scorer on held-out data.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from scorer import dti_score

DEFAULT_PARAMS = {
    "sigma": 1.0,
    "t": 0.10,  # threshold: probabilities below t are zeroed
    "hi": 0.90,  # probabilities above hi are saturated to 1
    "q": 0.10,  # exploration layer strength
    "core_thresh": 0.60,  # what counts as a confident core
    "dilate_px": 4,  # exploration band half-width (px)
}

# search grid per parameter for coordinate ascent
GRID = {
    "sigma": [0.0, 0.75, 1.0, 1.5, 2.0],
    "t": [0.0, 0.05, 0.10, 0.20, 0.30],
    "hi": [0.85, 0.90, 0.95, 1.01],
    "q": [0.0, 0.05, 0.10, 0.20, 0.30],
    "core_thresh": [0.4, 0.5, 0.6, 0.7],
    "dilate_px": [2, 3, 4, 6, 8],
}


def postprocess(p: np.ndarray, params: dict | None = None) -> np.ndarray:
    prm = {**DEFAULT_PARAMS, **(params or {})}
    p = np.nan_to_num(np.asarray(p, dtype=np.float32), nan=0.0)

    if prm["sigma"] > 0:
        p = ndimage.gaussian_filter(p, prm["sigma"])

    # threshold + rescale
    lo, hi = prm["t"], prm["hi"]
    out = np.clip((p - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

    # exploration band around confident cores
    q, dil = prm["q"], prm["dilate_px"]
    if q > 0 and dil > 0:
        core = out >= prm["core_thresh"]
        if core.any():
            # distance from any core pixel, in px
            dist = ndimage.distance_transform_edt(~core)
            band = np.clip(1.0 - dist / dil, 0.0, 1.0)
            out = np.maximum(out, q * band)

    return out.astype(np.float32)


def optimize_postprocess(
    pred: np.ndarray,
    gt: np.ndarray,
    params: dict | None = None,
    rounds: int = 3,
    verbose: bool = True,
):
    """Coordinate ascent on DTI. Returns (best_params, best_score)."""
    best = {**DEFAULT_PARAMS, **(params or {})}
    best_score = dti_score(postprocess(pred, best), gt)
    for r in range(rounds):
        improved = False
        for key, values in GRID.items():
            for v in values:
                trial = {**best, key: v}
                s = dti_score(postprocess(pred, trial), gt)
                if s > best_score + 1e-9:
                    best, best_score, improved = trial, s, True
                    if verbose:
                        print(f"  round {r}: {key}={v} -> DTI {s:.4f}")
        if not improved:
            break
    return best, best_score


if __name__ == "__main__":
    # synthetic smoke test: a blurred, noisy fault trace
    rng = np.random.default_rng(0)
    gt = np.zeros((300, 300), dtype=np.int32)
    for y0, x0, y1, x1 in [(60, 40, 120, 90), (180, 200, 260, 150)]:
        ys = np.linspace(y0, y1, 200).astype(int)
        xs = np.linspace(x0, x1, 200).astype(int)
        gt[ys, xs] = 1
    raw = np.clip(
        0.9 * ndimage.gaussian_filter(gt.astype(float), 1.2)
        + 0.15 * rng.random(gt.shape)
        + 0.3 * ndimage.gaussian_filter(rng.random(gt.shape), 6),
        0, 1,
    ).astype(np.float32)

    s_raw = dti_score(raw, gt)
    best, s_opt = optimize_postprocess(raw, gt, rounds=2)
    print(f"raw DTI {s_raw:.4f} -> postprocessed DTI {s_opt:.4f}")
    print("best params:", {k: best[k] for k in ("t", "hi", "q", "dilate_px")})
    assert s_opt >= s_raw - 1e-6
    print("POSTPROCESS SMOKE TEST PASSED")
