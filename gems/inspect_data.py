"""First-look QC for the GEMS competition data, run right after download.

  python inspect_data.py --data-dir ../gems-prize-reference-solution/data

Reports: raster geometry, per-band stats, label morphology (trace count,
width, total fault pixels), NaN coverage, and saves a quick-look PNG.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage

import rasterio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("../gems-prize-reference-solution/data"))
    ap.add_argument("--fig", type=Path, default=Path("outputs/data_quicklook.png"))
    args = ap.parse_args()

    with rasterio.open(args.data_dir / "numeric_features.tif") as src:
        X = src.read().astype(np.float32)
        print(f"features: {src.width}x{src.height}, {src.count} bands, {src.dtypes[0]}, res={src.res}, crs={src.crs}")
        print(f"  transform={src.transform}")
        bands = []
        for i in range(1, src.count + 1):
            tags = src.tags(i)
            bands.append(tags.get("description", f"band_{i}"))
            b = X[i - 1]
            valid = b[np.isfinite(b) & (b > -1e38)]
            print(
                f"  band {i:2d}: {tags.get('description', '?')[:60]:60s} "
                f"min={valid.min():.4g} med={np.median(valid):.4g} max={valid.max():.4g} "
                f"nan%={100 * (b.size - valid.size) / b.size:.1f}"
            )

    with rasterio.open(args.data_dir / "labels.tif") as src:
        y = src.read(1)
        print(f"\nlabels: {src.width}x{src.height}, dtype={src.dtypes[0]}, nodata={src.nodata}, res={src.res}, crs={src.crs}")
        print(f"  unique values (top 10): {np.unique(y[~np.isnan(y)])[:10]}")
        yb = y > 0
        n_px = int(yb.sum())
        lab, n_tr = ndimage.label(ndimage.grey_dilation(yb, size=7) > 0)
        widths = []
        for c in range(1, n_tr + 1):
            m = (lab == c) & yb
            widths.append(m.sum() / max(ndimage.sum(ndimage.grey_dilation(yb, 3) > 0, lab, c), 1))
        print(f"  fault pixels: {n_px} ({100 * n_px / yb.size:.3f}% of raster)")
        print(f"  ~{n_tr} trace components (after 3px dilation merge)")
        print(f"  mean effective trace width ~ {np.nanmean(widths):.2f} px")

    # quick-look figure: 6 bands + labels
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        args.fig.parent.mkdir(exist_ok=True, parents=True)
        idx = np.linspace(0, X.shape[0] - 1, 6).astype(int)
        fig, ax = plt.subplots(2, 4, figsize=(18, 9))
        for a, i in zip(ax.flat[:6], idx):
            a.imshow(np.where(X[i] < -1e38, np.nan, X[i]), cmap="viridis")
            a.set_title(bands[i][:45], fontsize=8)
            a.axis("off")
        ax.flat[6].imshow(y, cmap="gray_r")
        ax.flat[6].set_title("known fault labels")
        ax.flat[7].axis("off")
        plt.tight_layout()
        plt.savefig(args.fig, dpi=110)
        print(f"\nquicklook -> {args.fig}")
    except Exception as e:
        print(f"figure skipped: {e}")


if __name__ == "__main__":
    main()
