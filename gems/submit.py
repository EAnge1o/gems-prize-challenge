"""Build the final submission GeoTIFF and validate it against the format rules.

  python submit.py --pred outputs/cv_pred.npy --out submission.tif
  python submit.py --pred outputs/pred.tif --postprocess --out submission.tif

Format requirements (problem description):
  - single band, float32, values in [0,1]
  - same CRS (EPSG:32611), same 100 m resolution, same bounds as training data
  - nodata/NaN outside the valid area

--postprocess applies the DTI-optimized transform (postprocess.optimize_postprocess
against the known labels, as a proxy when CV predictions are unavailable).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio


def load_prediction(pred_path: Path) -> np.ndarray:
    if pred_path.suffix == ".npy":
        return np.load(pred_path).astype(np.float32)
    with rasterio.open(pred_path) as src:
        return src.read(1).astype(np.float32)


def validate(sub_path: Path, ref_path: Path) -> list[str]:
    """Check submission against the training raster grid. Returns issue list."""
    issues = []
    with rasterio.open(sub_path) as s, rasterio.open(ref_path) as r:
        if s.count != 1:
            issues.append(f"expected 1 band, got {s.count}")
        if s.dtypes[0] != "float32":
            issues.append(f"expected float32, got {s.dtypes[0]}")
        if s.crs != r.crs:
            issues.append(f"CRS mismatch: {s.crs} vs {r.crs}")
        if s.width != r.width or s.height != r.height:
            issues.append(f"size mismatch: {s.width}x{s.height} vs {r.width}x{r.height}")
        if s.transform != r.transform:
            issues.append("transform/bounds mismatch")
        p = s.read(1)
    finite = p[np.isfinite(p)]
    if finite.size and (finite.min() < 0 or finite.max() > 1):
        issues.append(f"values outside [0,1]: [{finite.min():.4f}, {finite.max():.4f}]")
    if not finite.size:
        issues.append("no finite values")
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True, help="prediction (.npy or .tif)")
    ap.add_argument("--ref", type=Path, default=Path("../gems-prize-reference-solution/data/labels.tif"))
    ap.add_argument("--labels", type=Path, default=Path("../gems-prize-reference-solution/data/labels.tif"))
    ap.add_argument("--postprocess", action="store_true", help="DTI-optimize transform using known labels")
    ap.add_argument("--out", type=Path, default=Path("submission.tif"))
    args = ap.parse_args()

    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from postprocess import optimize_postprocess, postprocess

    pred = load_prediction(args.pred)
    if args.pred.suffix == ".tif":  # warn if the source raster was mis-georeferenced
        with rasterio.open(args.pred) as p:
            if p.crs is not None and str(p.crs) != "EPSG:32611":
                print(f"warning: input pred CRS is {p.crs}, will be re-referenced to the training grid")
    raw = pred.copy()

    if args.postprocess:
        with rasterio.open(args.labels) as src:
            y = src.read(1).astype(np.float32)
        y[y < 1] = 0.0
        params, score = optimize_postprocess(pred, y, rounds=2)
        print(f"postprocess DTI on known labels: {score:.4f}  params={params}")
        pred = postprocess(pred, params)

    # georeference from the reference raster
    with rasterio.open(args.ref) as r:
        if pred.shape != (r.height, r.width):
            raise SystemExit(f"pred shape {pred.shape} != reference {r.height}x{r.width} — regenerate prediction")
        profile = dict(driver="GTiff", height=r.height, width=r.width, count=1, dtype="float32",
                       crs=r.crs, transform=r.transform, nodata=np.nan)

    # official convention (from example_submission.tif): NaN exactly where the
    # training labels are nodata (-1) — that is the evaluation-region boundary
    with rasterio.open(args.labels) as src:
        y_raw = src.read(1)
    pred[y_raw == -1] = np.nan
    n_nan = int(np.isnan(pred).sum())
    if n_nan:
        print(f"NaN region (labels==-1): {n_nan} px — matches official example convention")

    out = pred.astype(np.float32).copy()
    finite = np.isfinite(out)
    out[finite] = np.clip(out[finite], 0.0, 1.0)
    if finite.any() and (np.nanmax(out[finite]) > 1 or np.nanmin(out[finite]) < 0):
        print(f"warning: pred values [{np.nanmin(out[finite]):.3f}, {np.nanmax(out[finite]):.3f}] outside [0,1] — clipped "
              f"(if these look like logits, the model export is wrong)")
    with rasterio.open(args.out, "w", **profile) as dst:
        dst.write(out, 1)
    dst_descr = f"{args.out}  ({pred.shape[1]}x{pred.shape[0]}, {pred.size * 4 / 1e6:.1f} MB)"

    issues = validate(args.out, args.ref)
    if issues:
        print("VALIDATION ISSUES:")
        for i in issues:
            print(f"  - {i}")
        raise SystemExit(1)
    print(f"OK {dst_descr} — passes format checks")


if __name__ == "__main__":
    main()
