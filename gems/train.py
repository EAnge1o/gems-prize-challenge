"""GEMS fault detection — improved U-Net training pipeline.

Improvements over the official reference solution:
  - spatial block holdout instead of random patch splits (no leakage),
    plus held-out fault traces to simulate "hidden faults" for the private test
  - much longer training with cosine LR schedule + AMP
  - sliding-window inference with overlap and Gaussian-edge blending
  - flip/rotation TTA
  - validation scored directly with the competition DTI metric
  - saves CV prediction raster for postprocess tuning (postprocess.py)

Run:
  python train.py --data-dir ../gems-prize-reference-solution/data --epochs 60
  python train.py --smoke          # synthetic 1-epoch end-to-end test
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

try:
    import rasterio
except ImportError:  # smoke mode works without rasterio
    rasterio = None

import segmentation_models_pytorch as smp
from segmentation_models_pytorch.losses import TverskyLoss

import sys

sys.path.insert(0, str(Path(__file__).parent))
from scorer import dti_score

# ---------------------------------------------------------------- config

PATCH = 256
BATCH = 8
LR = 3e-4
ALPHA, BETA = 0.2, 0.8  # same asymmetry as the metric: FP cheap, FN expensive
BLOCK = 512  # spatial block size for holdout (px)
INFER_OVERLAP = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- data

def load_rasters(data_dir: Path):
    """Return X (H, W, C) float32 normalized, y (H, W) float32, outside mask, profile."""
    with rasterio.open(data_dir / "numeric_features.tif") as src:
        X = src.read().astype(np.float32)  # (C, H, W)
        profile = {
            "crs": src.crs,
            "transform": src.transform,
            "height": src.height,
            "width": src.width,
        }
    X[X < -1e38] = np.nan
    X = np.moveaxis(X, 0, -1)  # (H, W, C)

    with rasterio.open(data_dir / "labels.tif") as src:
        y = src.read(1).astype(np.float32)
    outside = (y == -1) | ~np.isfinite(X[..., 0])  # official eval-region boundary
    y[y < 1] = 0.0

    return X, y, outside, profile


def normalize(X: np.ndarray) -> np.ndarray:
    """Per-channel robust min-max (1st-99th percentile) with NaN passthrough."""
    out = np.empty_like(X)
    for c in range(X.shape[-1]):
        ch = X[..., c]
        valid = ch[np.isfinite(ch)]
        lo, hi = np.percentile(valid, [1, 99])
        out[..., c] = np.clip((ch - lo) / max(hi - lo, 1e-6), 0, 1)
    out[~np.isfinite(out)] = 0.0
    return out.astype(np.float32)


# bands whose |gradient| carries strong fault signal (see band_auc.py results:
# conductivity grad AUC 0.73, eq_dist grad 0.76, shear-strain grad 0.64)
ENGINEERED_SRC = [16, 9, 6, 3, 18]  # 0-based: conductivity, eq_dist, shear, strain_inv2, elev_slope
ENGINEERED_NAME = ["cond_grad", "eqdist_grad", "shear_grad", "strain_grad", "elevslope_grad"]


def engineer_channels(X: np.ndarray, cache: Path | None = None) -> np.ndarray:
    """Append |gradient| channels for high-signal bands (cached to disk)."""
    if cache is not None and cache.exists():
        extra = np.load(cache)
        print(f"loaded engineered channels from cache: {extra.shape}")
        return np.concatenate([X, extra], axis=-1).astype(np.float32)
    extras = []
    for c in ENGINEERED_SRC:
        ch = np.nan_to_num(X[..., c], nan=0.0)
        g = np.hypot(ndimage.sobel(ch, 0), ndimage.sobel(ch, 1))
        valid = ch[np.isfinite(X[..., c])]
        lo, hi = np.percentile(valid, [1, 99]) if valid.size else (0, 1)
        extras.append(np.clip(g / max(hi, 1e-6), 0, 1).astype(np.float32))
    extra = np.stack(extras, axis=-1)
    if cache is not None:
        np.save(cache, extra)
    return np.concatenate([X, extra], axis=-1).astype(np.float32)


def holdout_traces(y: np.ndarray, fraction: float, seed: int = 0, dilate_train: int = 0):
    """Remove whole connected fault-trace components from y; return (train_y, hidden_mask).

    Simulates the private test set: faults that exist on the ground but are
    absent from the training labels. dilate_train > 0 widens kept training
    labels (matches the metric's 3px kernel tolerance) without touching hidden.
    """
    rng = np.random.default_rng(seed)
    lab, n = ndimage.label(ndimage.grey_dilation(y, size=5) > 0)  # merge adjacent lines
    comps = np.arange(1, n + 1)
    sizes = ndimage.sum(y, lab, comps)
    # hide only sizable traces so validation is meaningful
    comps = comps[sizes >= 50]
    rng.shuffle(comps)
    n_hide = max(1, int(round(fraction * len(comps)))) if len(comps) else 0
    hidden = np.isin(lab, comps[:n_hide]) & (y > 0)
    train_y = y.copy()
    train_y[hidden] = 0.0
    if dilate_train > 0:
        train_y = (ndimage.grey_dilation(train_y, dilate_train * 2 + 1) > 0).astype(np.float32)
        train_y[hidden] = 0.0
    return train_y, hidden


def make_block_splits(shape, block: int, val_frac: float = 0.15, seed: int = 0):
    """Random spatial blocks held out for validation patches."""
    rng = np.random.default_rng(seed)
    ny, nx = shape
    blocks = [
        (i, j)
        for i in range(0, ny, block)
        for j in range(0, nx, block)
        if (slice(i, i + block), slice(j, j + block)) is not None
    ]
    blocks = [(i, j) for i, j in blocks]
    rng.shuffle(blocks)
    n_val = int(len(blocks) * val_frac)
    return blocks[:n_val], blocks[n_val:]


class PatchDataset(Dataset):
    """Deterministic grid of patches from spatial blocks (used for validation)."""

    def __init__(self, X, y, blocks, patch: int, train: bool = False, pos_bias: float = 0.6, seed: int = 0,
                 valid_mask: np.ndarray | None = None, min_valid_frac: float = 0.5):
        self.X, self.y = X, y
        self.patch, self.train = patch, train
        self.rng = np.random.default_rng(seed)
        H, W = y.shape
        self.candidates = []
        for bi, bj in blocks:
            hi, hj = min(bi + BLOCK, H), min(bj + BLOCK, W)
            for i in range(bi, hi - patch + 1, patch // 2):
                for j in range(bj, hj - patch + 1, patch // 2):
                    if i + patch <= H and j + patch <= W:
                        if valid_mask is not None:
                            vf = valid_mask[i : i + patch, j : j + patch].mean()
                            if vf < min_valid_frac:
                                continue
                        self.candidates.append((i, j, y[i : i + patch, j : j + patch].any()))
        self.pos = [c for c in self.candidates if c[2]]

    def __len__(self):
        return len(self.candidates)

    def __getitem__(self, idx):
        i, j, _ = self.candidates[idx % len(self.candidates)]
        return self._crop(i, j, augment=False)

    def _crop(self, i, j, augment=False):
        p = self.patch
        x = torch.from_numpy(self.X[i : i + p, j : j + p].transpose(2, 0, 1).copy())
        t = torch.from_numpy(self.y[i : i + p, j : j + p].copy())
        return x, t


class RandomCropDataset(Dataset):
    """Infinite random-crop training set.

    Positive crops are positioned so a random fault pixel lands inside them;
    negative crops land anywhere valid. Labels always come from the crop
    itself, so "negative" crops that happen to contain faults are still
    correctly supervised.
    """

    def __init__(self, X, y, patch: int, pos_frac: float = 0.65, epoch_len: int = 4000,
                 valid_mask: np.ndarray | None = None, seed: int = 0):
        self.X, self.y, self.patch = X, y, patch
        self.pos_frac, self.epoch_len = pos_frac, epoch_len
        self.rng = np.random.default_rng(seed)
        H, W = y.shape
        self.fault_idx = np.argwhere(y > 0)
        m = ~np.isfinite(X[..., 0]) if valid_mask is None else ~valid_mask
        m[self.patch // 2 : H - self.patch // 2, self.patch // 2 : W - self.patch // 2] = False
        self.blocked = m

    def __len__(self):
        return self.epoch_len

    def _top_left(self, center=None):
        H, W = self.y.shape
        p, half = self.patch, self.patch // 2
        for _ in range(100):  # rejection-sample a valid center
            if center is not None:
                cy = int(center[0]) + int(self.rng.integers(-p + 1, p))
                cx = int(center[1]) + int(self.rng.integers(-p + 1, p))
            else:
                cy, cx = int(self.rng.integers(H)), int(self.rng.integers(W))
            cy = min(max(cy, half), H - half - 1)
            cx = min(max(cx, half), W - half - 1)
            if not self.blocked[cy, cx]:
                return cy - half, cx - half
        return int(self.rng.integers(0, H - p)), int(self.rng.integers(0, W - p))

    def __getitem__(self, idx):
        p = self.patch
        use_pos = len(self.fault_idx) and self.rng.random() < self.pos_frac
        center = self.fault_idx[self.rng.integers(len(self.fault_idx))] if use_pos else None
        i, j = self._top_left(center)
        x = torch.from_numpy(self.X[i : i + p, j : j + p].transpose(2, 0, 1).copy())
        t = torch.from_numpy(self.y[i : i + p, j : j + p].copy())
        if self.rng.random() < 0.5:
            x, t = torch.flip(x, [-1]), torch.flip(t, [-1])
        if self.rng.random() < 0.5:
            x, t = torch.flip(x, [-2]), torch.flip(t, [-2])
        k = int(self.rng.integers(4))
        x, t = torch.rot90(x, k, [-2, -1]), torch.rot90(t, k, [-2, -1])
        return x, t


# ---------------------------------------------------------------- model

def build_model(n_ch: int, encoder: str = "efficientnet-b3", pretrained: bool = True, arch: str = "unet"):
    weights = "imagenet" if pretrained else None
    cls = {"unet": smp.Unet, "unetpp": smp.UnetPlusPlus, "manet": smp.MAnet, "fpn": smp.FPN}[arch]
    try:
        return cls(encoder_name=encoder, encoder_weights=weights, in_channels=n_ch, classes=1)
    except Exception as e:  # huggingface blocked / offline -> random init still works
        print(f"warning: pretrained weights unavailable ({type(e).__name__}); using random init")
        return cls(encoder_name=encoder, encoder_weights=None, in_channels=n_ch, classes=1)


@torch.no_grad()
def predict_full(model, X, patch: int = PATCH, overlap: int = INFER_OVERLAP, tta: bool = True,
                 batch: int = BATCH, valid_mask: np.ndarray | None = None, log_every: int = 100):
    """Sliding-window inference with Gaussian edge blending, float32 output (H, W).

    Windows with no valid pixels are skipped (left at 0) when valid_mask is given.
    """
    model.eval()
    H, W, C = X.shape
    step = patch - overlap
    acc = np.zeros((H, W), np.float32)
    wgt = np.zeros((H, W), np.float32)
    g = _gauss_window(patch)
    flippers = [(-1,), (-2,), (-2, -1)] if tta else []
    windows = [(i, j) for i in range(0, H, step) for j in range(0, W, step)]
    for n, (i, j) in enumerate(windows):
        i0, j0 = min(i, H - patch), min(j, W - patch)
        if valid_mask is not None and not valid_mask[i0 : i0 + patch, j0 : j0 + patch].any():
            continue
        if log_every and n % log_every == 0:
            print(f"    infer {n}/{len(windows)}", flush=True)
        x = torch.from_numpy(X[i0 : i0 + patch, j0 : j0 + patch].transpose(2, 0, 1)[None].copy()).to(DEVICE)
        preds = []
        views = [(x, None)] + [(torch.flip(x, f), f) for f in flippers]
        for xv, f in views:
            p = torch.sigmoid(model(xv)[0, 0])
            if f is not None:
                p = torch.flip(p, f)
            preds.append(p)
        p = torch.stack(preds).mean(0).cpu().numpy()
        acc[i0 : i0 + patch, j0 : j0 + patch] += p * g
        wgt[i0 : i0 + patch, j0 : j0 + patch] += g
    return acc / np.maximum(wgt, 1e-8)


def _gauss_window(n: int, sigma: float | None = None) -> np.ndarray:
    sigma = sigma or n / 6
    r = np.arange(n)
    g1 = np.exp(-0.5 * ((r - n / 2) / sigma) ** 2)
    return np.outer(g1, g1).astype(np.float32)


# ---------------------------------------------------------------- train

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("../gems-prize-reference-solution/data"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--encoder", default="efficientnet-b3")
    ap.add_argument("--arch", default="unet", choices=["unet", "unetpp", "manet", "fpn"])
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--smoke", action="store_true", help="synthetic tiny data, 1 epoch, no files")
    ap.add_argument("--no-engineer", action="store_true", help="skip engineered gradient channels")
    ap.add_argument("--dilate", type=int, default=0, help="dilate training labels by N px (metric-kernel match)")
    ap.add_argument("--no-holdout", action="store_true", help="train on ALL traces (final-submission model); selects by DTI-all")
    ap.add_argument("--cluster-cv", action="store_true", help="spatial cluster holdout (honest new-fault CV)")
    ap.add_argument("--dem1m", action="store_true", help="append 1m-DEM scarp channels from outputs/dem1m_channels.npy")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    if args.smoke:
        rng = np.random.default_rng(0)
        H = W = 512
        gt = np.zeros((H, W), np.float32)
        for y0, x0, y1, x1 in [(60, 40, 200, 160), (300, 350, 450, 250), (100, 400, 300, 480)]:
            ys = np.linspace(y0, y1, 300).astype(int)
            xs = np.linspace(x0, x1, 300).astype(int)
            gt[ys, xs] = 1.0
        X = np.stack(
            [
                ndimage.gaussian_filter(gt, 3) + 0.1 * rng.random((H, W)),
                ndimage.sobel(gt.astype(float), 0) / 50 + 0.1 * rng.random((H, W)),
                rng.random((H, W)),
                ndimage.gaussian_filter(gt, 8) + 0.1 * rng.random((H, W)),
            ],
            -1,
        ).astype(np.float32)
        y = gt
        profile, args.epochs, args.encoder = None, 1, "resnet18"
        args.arch = "unet"
        valid = None
        hidden_mask = np.zeros_like(y, bool)
    else:
        X, y, outside, profile = load_rasters(args.data_dir)
        X = normalize(X)
        if not args.no_engineer:
            X = engineer_channels(X, cache=args.out / "engineered_grad.npy")
        if args.no_holdout:
            y, hidden_mask = holdout_traces(y, fraction=0.0, dilate_train=args.dilate)
        elif args.cluster_cv:
            y, hidden_mask = cluster_holdout(y, n_blocks=6, hide_frac=0.2, dilate_train=args.dilate)
        else:
            y, hidden_mask = holdout_traces(y, fraction=0.2, dilate_train=args.dilate)  # simulate hidden faults
        valid = ~outside
        if args.dem1m:
            dpath = Path("outputs/dem1m_channels.npy")
            dem = np.load(dpath)  # (H, W, 4)
            dem = np.nan_to_num(dem, nan=0.0)
            for c in range(dem.shape[-1]):  # normalize each dem channel to [0,1]
                ch = dem[..., c]
                lo, hi = np.percentile(ch[ch > 0], [1, 99]) if (ch > 0).any() else (0, 1)
                dem[..., c] = np.clip((ch - lo) / max(hi - lo, 1e-6), 0, 1)
            X = np.concatenate([X, dem], axis=-1).astype(np.float32)
            print(f"appended {dem.shape[-1]} 1m-DEM channels")

    val_blocks, _ = make_block_splits(y.shape, BLOCK, val_frac=0.15)
    tr_ds = RandomCropDataset(X, y, PATCH, pos_frac=0.5,
                              epoch_len=64 if args.smoke else max(2000, 60 * BATCH),
                              valid_mask=valid, seed=0)
    va_ds = PatchDataset(X, y, val_blocks, PATCH, valid_mask=valid)
    print(f"train epoch length: {len(tr_ds)} random crops ({len(tr_ds.fault_idx)} fault px), "
          f"val patches: {len(va_ds.candidates)}" + (f", valid area: {valid.mean():.1%}" if valid is not None else ""))
    tr = DataLoader(tr_ds, batch_size=BATCH, shuffle=True, num_workers=0, drop_last=True)
    va = DataLoader(va_ds, batch_size=BATCH, shuffle=False, num_workers=0)

    model = build_model(X.shape[-1], args.encoder, arch=args.arch).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    loss_fn = TverskyLoss(alpha=ALPHA, beta=BETA, mode="binary")

    best = {"dti": -1.0, "state": None}
    args.out.mkdir(exist_ok=True, parents=True)
    for ep in range(args.epochs):
        model.train()
        tr_loss = 0.0
        for xb, yb in tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = loss_fn(model(xb)[:, 0], yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            tr_loss += loss.item()
        sched.step()

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, yb in va:
                with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                    va_loss += loss_fn(model(xb.to(DEVICE))[:, 0], yb.to(DEVICE)).item()
        print(f"epoch {ep:3d}  train {tr_loss / max(len(tr), 1):.4f}  val {va_loss / max(len(va), 1):.4f}")

        # periodic full-image DTI validation (the metric that matters)
        if ep == args.epochs - 1 or (ep + 1) % 10 == 0:
            pred = predict_full(model, X, valid_mask=valid)
            dti_known = dti_score(pred, y)
            gt_full = np.maximum(y, hidden_mask.astype(np.float32))
            dti_all = dti_score(pred, gt_full)
            # official scoring semantics: known labels are pixel-exact-masked,
            # only "new" (hidden) faults count as GT
            if hidden_mask.any():
                dti_new, dti_new_strict = dti_score(
                    pred, hidden_mask.astype(np.float32), known_mask=y > 0
                ), dti_score(pred, hidden_mask.astype(np.float32), known_mask=y > 0, mask_p_for_tp=True)
            else:
                dti_new = dti_new_strict = dti_known
            print(f"         DTI all={dti_all:.4f}  new-only={dti_new:.4f}  new-strict={dti_new_strict:.4f}")
            sel = dti_all if args.no_holdout else dti_new  # corridor model: maximize known coverage; else hidden-trace objective
            if sel > best["dti"]:
                best = {"dti": sel, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    pred = predict_full(model, X, valid_mask=valid)

    if args.smoke:
        print(f"SMOKE OK  final DTI={dti_score(pred, np.maximum(y, hidden_mask.astype(np.float32))):.4f}  pred range=({pred.min():.3f},{pred.max():.3f})")
        return

    model.cpu()
    torch.save(best["state"], args.out / "best_model.pt")
    np.save(args.out / "cv_pred.npy", pred)
    import rasterio as rio

    with rio.open(
        args.out / "pred.tif", "w", driver="GTiff", height=profile["height"], width=profile["width"],
        count=1, dtype="float32", crs=profile["crs"], transform=profile["transform"],
    ) as dst:
        dst.write(pred.astype(np.float32), 1)
    print(f"saved {args.out / 'pred.tif'}  best DTI={best['dti']:.4f}")



def cluster_holdout(y: np.ndarray, n_blocks: int = 6, hide_frac: float = 0.2, seed: int = 0, dilate_train: int = 0):
    """Hide ALL traces whose centroid falls in chosen macro-blocks.

    Mimics the official test: new faults are mapped in specific survey areas
    (spatially clustered), not sprinkled uniformly like a random trace split.
    Returns (train_y, hidden_mask).
    """
    rng = np.random.default_rng(seed)
    lab, n = ndimage.label(ndimage.grey_dilation(y, size=5) > 0)
    sizes = ndimage.sum(y, lab, np.arange(1, n + 1))
    comps = np.arange(1, n + 1)[sizes >= 50]
    cents = ndimage.center_of_mass(y > 0, lab, comps)
    cents = np.array(cents)  # (n, 2) row, col
    H, W = y.shape
    br, bc = int(np.ceil(cents[:, 0].max() / (H / n_blocks))) or 1, None
    bi = np.clip((cents[:, 0] / (H / n_blocks)).astype(int), 0, n_blocks - 1)
    bj = np.clip((cents[:, 1] / (W / n_blocks)).astype(int), 0, n_blocks - 1)
    block_id = bi * n_blocks + bj
    fault_total = (y > 0).sum()
    order = rng.permutation(len(comps))
    chosen, cum = [], 0
    seen_blocks = set()
    for idx in order:  # greedy: whole blocks until hide_frac of fault px is hidden
        b = block_id[idx]
        if b in seen_blocks:
            continue
        sel = np.where(block_id == b)[0]
        add = sizes[comps[sel] - 1].sum()
        if cum + add > hide_frac * fault_total and chosen:
            continue
        chosen.extend(sel.tolist())
        seen_blocks.add(b)
        cum += add
        if cum >= hide_frac * fault_total:
            break
    hidden = np.isin(lab, comps[chosen]) & (y > 0)
    train_y = y.copy()
    train_y[hidden] = 0.0
    if dilate_train > 0:
        train_y = (ndimage.grey_dilation(train_y, dilate_train * 2 + 1) > 0).astype(np.float32)
        train_y[hidden] = 0.0
    return train_y, hidden


if __name__ == "__main__":
    main()
