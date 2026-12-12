"""Compose the final GEMS submission from the two complementary models.

  - run5 (corridor model, trained on ALL traces, dilated labels): covers known
    corridors and their 1px rings — captures "correction/modification" GT that
    officials say lives near known traces (predictions ON known pixels are
    masked/score-neutral, so corridor overfitting is free).
  - run3 (early-stopped generalization model): the only source of signal for
    truly new faults away from corridors.
  - along-strike extensions: short moderate-confidence segments continuing
    known traces past their endpoints (targeted exploration, not a carpet).

Weight w and postprocess params are tuned under OFFICIAL mask semantics
(GT=hidden CV traces, mask=known labels) for generalization, then corridor
shape is tuned against known labels. Output passes submit.py format checks.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from postprocess import postprocess, optimize_postprocess
from scorer import dti_score
from train import load_rasters, holdout_traces

DATA = Path(__file__).parent.parent / "gems-prize-reference-solution" / "data"


def trace_endpoints_and_directions(y: np.ndarray):
    """Endpoints of each 1px trace skeleton + local strike direction (unit vec)."""
    skel = y > 0
    nb = np.ones((3, 3))
    neighbors = ndimage.convolve(skel.astype(np.float32), nb, mode="constant") - skel
    endpoints = skel & (neighbors <= 1.01)  # cells with 0 or 1 neighbors
    ys, xs = np.argwhere(endpoints).T
    out = []
    for ey, ex in zip(ys, xs):
        win = skel[max(0, ey - 5) : ey + 6, max(0, ex - 5) : ex + 6]
        pts = np.argwhere(win)
        if len(pts) < 3:
            continue
        pts = pts - pts.mean(0)
        # PCA principal direction
        cov = pts.T @ pts / len(pts)
        evals, evecs = np.linalg.eigh(cov)
        d = evecs[:, -1]  # (dy, dx) principal
        # point AWAY from the trace body: sign such that dot with (endpoint - centroid) > 0
        c = np.array([ey - (max(0, ey - 5) + pts[:, 0].mean()), ex - (max(0, ex - 5) + pts[:, 1].mean())])
        # simpler: centroid of window pixels relative to endpoint
        cpts = np.argwhere(skel[max(0, ey - 5) : ey + 6, max(0, ex - 5) : ex + 6])
        cen = cpts.mean(0) + np.array([max(0, ey - 5), max(0, ex - 5)])
        away = np.array([ey, ex]) - cen
        if d @ away < 0:
            d = -d
        out.append((ey, ex, d))
    return out


def along_strike_layer(y: np.ndarray, length: int = 6, prob: float = 0.5, n_per_trace: int = 2):
    """Moderate-confidence continuation segments past trace endpoints."""
    layer = np.zeros_like(y, dtype=np.float32)
    eps = trace_endpoints_and_directions(y)
    # keep the two endpoints per component with the strongest alignment
    for ey, ex, (dy, dx) in eps:
        for t in range(1, length + 1):
            yy, xx = int(round(ey + dy * t)), int(round(ex + dx * t))
            if 0 <= yy < y.shape[0] and 0 <= xx < y.shape[1] and y[yy, xx] == 0:
                layer[yy, xx] = max(layer[yy, xx], prob * (1 - t / (length + 2)))
    return ndimage.grey_dilation(layer, 1)  # 1px thicken


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corridor", type=Path, default=Path("outputs/run5/pred.tif"))
    ap.add_argument("--general", type=Path, default=Path("outputs/run3/pred.tif"))
    ap.add_argument("--strike-prob", type=float, default=0.5)
    ap.add_argument("--strike-len", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("outputs/final_submission.tif"))
    args = ap.parse_args()

    X, y0, outside, profile = load_rasters(DATA)
    valid = ~outside
    ytr, hidden = holdout_traces(y0, fraction=0.2)  # local CV split (seed 0, same as training)

    with rasterio.open(args.corridor) as s:
        corr = s.read(1).astype(np.float32)
    with rasterio.open(args.general) as s:
        gen = s.read(1).astype(np.float32)
    for a in (corr, gen):
        a[~valid] = 0.0
        np.clip(a, 0, 1, out=a)

    strike = along_strike_layer((y0 > 0), length=args.strike_len, prob=args.strike_prob)
    strike[~valid] = 0.0

    # --- weight search under official semantics (hidden GT, known mask) ---
    print("weight search (hidden-GT / known-mask DTI):")
    best_w, best_s = 0.5, -1
    for w in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        ens = np.maximum(w * corr + (1 - w) * gen, strike)
        s_new = dti_score(ens, hidden.astype(np.float32), known_mask=ytr > 0)
        s_known = dti_score(ens, ytr)
        print(f"  w={w:.1f}: new-only={s_new:.4f}  known={s_known:.4f}")
        if s_new > best_s:
            best_w, best_s = w, s_new
    print(f"chosen w={best_w} (new-only {best_s:.4f})")

    ens = np.maximum(best_w * corr + (1 - best_w) * gen, strike)

    # --- shape postprocess against known labels (corridor sharpness) ---
    params, s_known = optimize_postprocess(ens, y0, rounds=2, verbose=False)
    print(f"postprocess vs known labels: DTI {s_known:.4f}  params={params}")
    final = postprocess(ens, params)
    final[~valid] = 0.0

    # --- save with official NaN convention ---
    final = final.astype(np.float32)
    final[y0 == -1] = np.nan
    with rasterio.open(
        args.out, "w", driver="GTiff", height=profile["height"], width=profile["width"],
        count=1, dtype="float32", crs=profile["crs"], transform=profile["transform"], nodata=np.nan,
    ) as dst:
        dst.write(final, 1)
    print(f"saved {args.out}")

    # final sanity via submit.validate
    import submit as sub

    issues = sub.validate(args.out, DATA / "labels.tif")
    print("format issues:", issues if issues else "none — OK")


if __name__ == "__main__":
    main()
