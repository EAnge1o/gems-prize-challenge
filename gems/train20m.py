"""Train a 20m-resolution U-Net on the DEM-derivative channels (Eric-style).

  python train20m.py --epochs 30 --encoder resnet34

Inputs : outputs/dem20m/ch_*.tif  (6 uint8 20m channels, 255 = nodata)
Labels : 100m labels upsampled 5x nearest (traces become 5px wide at 20m)
CV     : spatial cluster holdout (same blocks as train.py, seed 0)
Output : outputs/run20m/{best_model.pt, pred20.tif, pred100.tif, cv_pred.npy}
         pred100.tif is the 5x max-pooled 100m prediction for submission use.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent))
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.losses import TverskyLoss

from scorer import dti_score
from train import cluster_holdout

DATA = Path(__file__).parent.parent / "gems-prize-reference-solution" / "data"
PATCH = 512
BATCH = 4
LR = 3e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_20m():
    """Return X20 (H,W,6) uint8/255 float32 with NaN where nodata, y20, valid20."""
    chans = []
    for name in ["slope10", "tpi_w20", "hill_315", "hill_45", "hill_135", "hill_225"]:
        with rasterio_open_ch(name) as src:
            chans.append(src.read(1))
    X = np.stack(chans, axis=-1)  # uint8, 255 = nodata
    with rasterio.open(DATA / "labels.tif") as src:
        y_raw = src.read(1)
        H, W = src.height, src.width
        transform = src.transform
    y = y_raw
    y20 = np.repeat(np.repeat(y, 5, axis=0), 5, axis=1)
    valid20 = (X[..., 0] < 255) & (y20 >= 0)
    X = np.where(valid20[..., None], X, 0).astype(np.uint8)
    y20 = np.where(y20 < 1, 0.0, 1.0).astype(np.float32)
    return X, y20, valid20, H * 5, W * 5, transform


def rasterio_open_ch(name):
    return rasterio.open(Path(__file__).parent / "outputs" / "dem20m" / f"ch_{name}.tif")


class Patches20(Dataset):
    def __init__(self, X, y, patch, pos_frac=0.6, epoch_len=3000, valid=None, seed=0, train=True):
        self.X, self.y, self.patch = X, y, patch
        self.train, self.rng = train, np.random.default_rng(seed)
        self.pos_idx = np.argwhere(y > 0)
        blocked = ~valid
        p = patch // 2
        blocked[:p, :] = True
        blocked[-p:, :] = True
        blocked[:, :p] = True
        blocked[:, -p:] = True
        self.blocked = blocked
        self.epoch_len = epoch_len
        self.pos_frac = pos_frac

    def __len__(self):
        return self.epoch_len

    def __getitem__(self, i):
        p, half = self.patch, self.patch // 2
        H, W = self.y.shape
        for _ in range(50):
            if len(self.pos_idx) and self.rng.random() < self.pos_frac:
                c = self.pos_idx[self.rng.integers(len(self.pos_idx))]
                cy = int(c[0]) + int(self.rng.integers(-p, p))
                cx = int(c[1]) + int(self.rng.integers(-p, p))
            else:
                cy, cx = int(self.rng.integers(H)), int(self.rng.integers(W))
            cy = min(max(cy, half), H - half - 1)
            cx = min(max(cx, half), W - half - 1)
            if not self.blocked[cy, cx]:
                break
        i0, j0 = cy - half, cx - half
        x = torch.from_numpy(
            (self.X[i0 : i0 + p, j0 : j0 + p].astype(np.float32) / 255.0).transpose(2, 0, 1).copy()
        )
        t = torch.from_numpy(self.y[i0 : i0 + p, j0 : j0 + p].copy())
        if self.train:
            if self.rng.random() < 0.5:
                x, t = torch.flip(x, [-1]), torch.flip(t, [-1])
            if self.rng.random() < 0.5:
                x, t = torch.flip(x, [-2]), torch.flip(t, [-2])
            k = int(self.rng.integers(4))
            x, t = torch.rot90(x, k, [-2, -1]), torch.rot90(t, k, [-2, -1])
        return x, t


@torch.no_grad()
def predict20(model, X, valid, patch=512, overlap=128, batch=4):
    model.eval()
    H, W, C = X.shape
    step = patch - overlap
    acc = np.zeros((H, W), np.float32)
    wgt = np.zeros((H, W), np.float32)
    r = np.arange(patch)
    g1 = np.exp(-0.5 * ((r - patch / 2) / (patch / 6)) ** 2)
    g = np.outer(g1, g1).astype(np.float32)
    xs, ys = [], []
    for i in range(0, H, step):
        for j in range(0, W, step):
            i0, j0 = min(i, H - patch), min(j, W - patch)
            if not valid[i0 : i0 + patch, j0 : j0 + patch].any():
                continue
            xs.append((i0, j0))
    for b0 in range(0, len(xs), batch):
        chunk = xs[b0 : b0 + batch]
        xb = torch.from_numpy(
            np.stack([(X[i0 : i0 + patch, j0 : j0 + patch].astype(np.float32) / 255.0).transpose(2, 0, 1)
                      for i0, j0 in chunk])
        ).to(DEVICE)
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            pb = torch.sigmoid(model(xb)[:, 0])
        for (i0, j0), p in zip(chunk, pb):
            p = p.cpu().numpy()
            acc[i0 : i0 + patch, j0 : j0 + patch] += p * g
            wgt[i0 : i0 + patch, j0 : j0 + patch] += g
    return acc / np.maximum(wgt, 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--out", type=Path, default=Path("outputs/run20m"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    import rasterio

    X, y20, valid, H20, W20, transform100 = load_20m()
    print(f"20m grid: {H20}x{W20}, valid {valid.mean():.1%}, fault px {(y20 > 0).sum():,}", flush=True)
    with rasterio.open(DATA / "labels.tif") as src:
        y100_raw = src.read(1)
    outside100 = y100_raw == -1
    y100 = np.where(y100_raw == 1, 1.0, 0.0).astype(np.float32)
    valid100 = ~outside100

    # cluster holdout at 20m (blocks scale with resolution)
    ytr20, hidden20 = cluster_holdout(y20, n_blocks=6, hide_frac=0.2, seed=0)
    print(f"hidden traces at 20m: {int(hidden20.sum()):,} px", flush=True)

    tr = DataLoader(Patches20(X, ytr20, PATCH, train=True, valid=valid, seed=0),
                    batch_size=BATCH, shuffle=True, num_workers=0, drop_last=True)
    va = DataLoader(Patches20(X, ytr20, PATCH, train=False, valid=valid, seed=1, epoch_len=200),
                    batch_size=BATCH, shuffle=False, num_workers=0)

    model = smp.Unet(encoder_name=args.encoder, encoder_weights="imagenet",
                     in_channels=X.shape[-1], classes=1).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    loss_fn = TverskyLoss(alpha=0.2, beta=0.8, mode="binary")

    best = {"dti": -1.0, "state": None}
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
        print(f"epoch {ep:3d} train {tr_loss / max(len(tr), 1):.4f} val {va_loss / max(len(va), 1):.4f}", flush=True)

        if ep == args.epochs - 1 or (ep + 1) % 5 == 0:
            pred20 = predict20(model, X, valid)
            # pool to 100m (5x max) and score with the official metric at 100m
            pred100 = ndimage.maximum_filter(pred20, size=5)[::5, ::5]
            gt_full = np.maximum(y100, ndimage.maximum_filter(hidden20, size=5)[::5, ::5].astype(np.float32))
            dti_all = dti_score(pred100, gt_full)
            dti_new = dti_score(pred100, ndimage.maximum_filter(hidden20, size=5)[::5, ::5].astype(np.float32),
                                known_mask=y100 > 0)
            print(f"         DTI all={dti_all:.4f}  new-only={dti_new:.4f}", flush=True)
            if dti_new > best["dti"]:
                best = {"dti": dti_new, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    pred20 = predict20(model, X, valid)
    torch.save(best["state"], args.out / "best_model.pt")
    np.save(args.out / "cv_pred20.npy", pred20.astype(np.float16))
    with rasterio.open(
        args.out / "pred100.tif", "w", driver="GTiff", height=y100.shape[0], width=y100.shape[1],
        count=1, dtype="float32", crs=rasterio.crs.CRS.from_epsg(32611),
        transform=transform100, nodata=np.nan,
    ) as dst:
        p100 = ndimage.maximum_filter(pred20, size=5)[::5, ::5].astype(np.float32)
        p100[outside100] = np.nan
        dst.write(p100, 1)
    print(f"saved {args.out / 'pred100.tif'} best new-only DTI={best['dti']:.4f}")


if __name__ == "__main__":
    main()
