"""Local implementation of the GEMS Prize distance-weighted Tversky index (DTI).

Metric (from the competition problem description):
    k(d) = max(1 - d/R, 0),  R = 300 m = 3 pixels at 100 m resolution
    TP_w = sum over GT pixels g of  max_{x: d(x,g) <= R} p(x) * k(d(x,g))
    FP_w = sum over predicted pixels x of p(x) * (1 - max_g k(d(x,g)))
    FN_w = sum over GT pixels g of  (1 - max_{x: d(x,g) <= R} p(x) * k(d(x,g)))
    DTI  = TP_w / (TP_w + alpha*FP_w + beta*FN_w + eps),  alpha=0.2, beta=0.8

Simplification used here: FN_w = N_gt - TP_w, so
    DTI = TP_w / ((1-beta)*TP_w + alpha*FP_w + beta*N_gt + eps)
        = TP_w / (0.2*TP_w + 0.2*FP_w + 0.8*N_gt + eps)

Distances are Euclidean, in pixel units (1 px = 100 m). NaN in predictions is
treated as 0 probability. NaN/invalid GT pixels are excluded.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

R_PX = 3.0  # kernel radius in pixels (300 m at 100 m resolution)
ALPHA = 0.2  # FP weight
BETA = 0.8  # FN weight
EPS = 1e-6  # numerical floor in the denominator


def disc_offsets(radius: float = R_PX) -> tuple[np.ndarray, np.ndarray]:
    """All integer pixel offsets (dy, dx) with Euclidean distance <= radius."""
    r = int(np.ceil(radius))
    dy, dx = np.mgrid[-r : r + 1, -r : r + 1]
    d = np.hypot(dy, dx)
    m = d <= radius
    return np.stack([dy[m], dx[m]], axis=1), d[m]


def _shift(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift arr by (dy, dx), zero-filling the vacated edge.

    out[y, x] = arr[y - dy, x - dx]  (value of the pixel displaced by (dy, dx))
    """
    out = np.zeros_like(arr)
    h, w = arr.shape
    ys_src = slice(max(0, -dy), h - max(0, dy))
    ys_dst = slice(max(0, dy), h - max(0, -dy))
    xs_src = slice(max(0, -dx), w - max(0, dx))
    xs_dst = slice(max(0, dx), w - max(0, -dx))
    out[ys_dst, xs_dst] = arr[ys_src, xs_src]
    return out


def tp_map(pred: np.ndarray, radius: float = R_PX) -> np.ndarray:
    """Per-GT-pixel max over the disc of p(x) * k(d(x, g)).

    Returns an array the same shape as pred; meaningful at GT pixels.
    """
    pred = np.nan_to_num(pred, nan=0.0).astype(np.float64)
    offsets, dists = disc_offsets(radius)
    kernel = 1.0 - dists / radius
    out = np.zeros(pred.shape, dtype=np.float64)
    for (dy, dx), w in zip(offsets, kernel):
        if w <= 0:
            continue
        np.maximum(out, _shift(pred, dy, dx) * w, out=out)
    return out


def dti_score(
    pred: np.ndarray,
    gt: np.ndarray,
    radius: float = R_PX,
    alpha: float = ALPHA,
    beta: float = BETA,
    eps: float = EPS,
    return_parts: bool = False,
    known_mask: np.ndarray | None = None,
    mask_p_for_tp: bool = False,
):
    """Distance-weighted Tversky index between a probability raster and GT labels.

    pred : 2D float array of fault probabilities in [0, 1]; NaN treated as 0.
    gt   : 2D array, nonzero = fault pixel. NaN pixels are excluded.
    known_mask : 2D bool array of *known* fault pixels (e.g. USGS training
        labels). Per official scoring (forum, chrisk-dd 2026-09-21), these are
        excluded pixel-exactly from evaluation: they are not GT and contribute
        no FP. Their probability still serves as a TP source unless
        mask_p_for_tp is set.
    """
    pred = np.nan_to_num(pred, nan=0.0).astype(np.float64)
    gt = np.nan_to_num(np.asarray(gt), nan=0.0) > 0

    p_tp = pred.copy()
    if known_mask is not None and mask_p_for_tp:
        p_tp[known_mask] = 0.0
    tp_m = tp_map(p_tp, radius)
    tp_w = float(tp_m[gt].sum())

    # distance (px) from every pixel to the nearest GT pixel
    dist_to_gt = ndimage.distance_transform_edt(~gt)
    fp_raster = pred * np.minimum(dist_to_gt / radius, 1.0)
    if known_mask is not None:  # masked pixels contribute no FP
        fp_raster = np.where(known_mask, 0.0, fp_raster)
    fp_w = float(fp_raster.sum())

    n_gt = int(gt.sum())
    fn_w = n_gt - tp_w
    denom = tp_w + alpha * fp_w + beta * fn_w + eps
    score = tp_w / denom
    if return_parts:
        return score, {"tp_w": tp_w, "fp_w": fp_w, "fn_w": fn_w, "n_gt": n_gt}
    return score


def dti_bruteforce(
    pred: np.ndarray,
    gt: np.ndarray,
    radius: float = R_PX,
    alpha: float = ALPHA,
    beta: float = BETA,
    eps: float = EPS,
) -> float:
    """O(N * N_gt) reference implementation for validating dti_score."""
    pred = np.nan_to_num(pred, nan=0.0).astype(np.float64)
    gt_idx = np.argwhere(np.nan_to_num(np.asarray(gt), nan=0.0) > 0)
    pred_idx = np.argwhere(pred > 0)

    tp_w = 0.0
    for g in gt_idx:
        d = np.hypot(*(pred_idx - g).T) if len(pred_idx) else np.array([np.inf])
        m = d <= radius
        if m.any():
            vals = pred[tuple(pred_idx[m].T)]
            tp_w += float((vals * (1.0 - d[m] / radius)).max())

    fp_w = 0.0
    for x in pred_idx:
        d = np.hypot(*(gt_idx - x).T) if len(gt_idx) else np.array([np.inf])
        k = max(1.0 - d.min() / radius, 0.0) if len(gt_idx) else 0.0
        fp_w += float(pred[x[0], x[1]] * (1.0 - k))

    n_gt = len(gt_idx)
    fn_w = n_gt - tp_w
    return tp_w / (tp_w + alpha * fp_w + beta * fn_w + eps)
