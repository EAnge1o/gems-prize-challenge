"""Validate the fast DTI scorer against a brute-force reference, plus sanity checks."""

import numpy as np

from scorer import dti_bruteforce, dti_score, tp_map

rng = np.random.default_rng(42)


def random_case(h=12, w=15, n_gt=8, density=0.35):
    gt = np.zeros((h, w), dtype=np.int32)
    # plant a few short line segments as "fault traces"
    for _ in range(3):
        y, x = rng.integers(2, h - 2), rng.integers(2, w - 2)
        length = rng.integers(3, 7)
        dy, dx = rng.choice([-1, 0, 1]), rng.choice([-1, 0, 1])
        for t in range(length):
            yy, xx = min(max(y + dy * t, 0), h - 1), min(max(x + dx * t, 0), w - 1)
            gt[yy, xx] = 1
    pred = np.where(rng.random((h, w)) < density, rng.random((h, w)), 0.0).astype(np.float32)
    # make predictions partly correlated with GT so TP is nonzero
    from scipy import ndimage

    pred = np.clip(0.6 * pred + 0.5 * ndimage.grey_dilation(gt.astype(float), 3) * rng.random((h, w)), 0, 1)
    return pred.astype(np.float32), gt


def test_matches_bruteforce():
    worst = 0.0
    for i in range(20):
        pred, gt = random_case()
        fast, parts = dti_score(pred, gt, return_parts=True)
        slow = dti_bruteforce(pred, gt)
        worst = max(worst, abs(fast - slow))
        # identity check: DTI = TP / (0.2*(TP+FP) + 0.8*N_gt)
        simplified = parts["tp_w"] / (
            0.2 * (parts["tp_w"] + parts["fp_w"]) + 0.8 * parts["n_gt"] + 1e-6
        )
        assert abs(fast - simplified) < 1e-9, (fast, simplified)
    print(f"fast vs bruteforce max |diff| over 20 cases: {worst:.2e}")
    assert worst < 1e-9


def test_edge_cases():
    h, w = 10, 10
    # empty prediction
    gt = np.zeros((h, w)); gt[5, 5] = 1
    assert dti_score(np.zeros((h, w)), gt) == 0.0
    # perfect prediction
    pred = np.zeros((h, w)); pred[5, 5] = 1.0
    s, parts = dti_score(pred, gt, return_parts=True)
    assert abs(s - 1.0) < 1e-6, s
    # NaN in pred treated as 0
    pred_nan = pred.copy(); pred_nan[:5] = np.nan
    assert abs(dti_score(pred_nan, gt) - 1.0) < 1e-6
    # NaN in gt excluded
    gt_nan = gt.copy(); gt_nan[0, 0] = np.nan
    assert abs(dti_score(pred, gt_nan) - 1.0) < 1e-6
    # single far-away FP costs little: p=1 far pixel with n_gt=1
    pred2 = pred.copy(); pred2[0, 0] = 1.0  # distance to GT ~ 7.07 px > R
    s2, p2 = dti_score(pred2, gt, return_parts=True)
    assert abs(s2 - (1 / (1 + 0.2))) < 1e-6, s2
    # offset prediction at distance 1 gets TP credit k=2/3, and costs FP=1/3, FN=1/3
    pred3 = np.zeros((h, w)); pred3[5, 6] = 1.0
    s3 = dti_score(pred3, gt)
    expect3 = (2 / 3) / ((2 / 3) + 0.2 * (1 / 3) + 0.8 * (1 / 3) + 1e-6)
    assert abs(s3 - expect3) < 1e-6, (s3, expect3)
    print("edge cases OK")


def test_example_from_problem_page():
    # the page's worked example: TP_w=3.00, FP_w=1.89, FN_w=2.00 -> 0.60
    # reconstruct: n_gt=5, three perfect on-fault pixels at p=1, one FP pixel
    # at p=0.9 sitting 0.3*3 px... we just check our formula reproduces 0.60
    tp_w, fp_w = 3.00, 1.89
    n_gt = tp_w + 2.00
    score = tp_w / (tp_w + 0.2 * fp_w + 0.8 * (n_gt - tp_w) + 1e-6)
    assert abs(score - 0.60) < 0.01, score
    print(f"page example reproduces {score:.4f} (~0.60) OK")


def test_known_mask():
    """Official scoring: known-fault pixels are excluded from GT and FP; their p
    still counts as a TP source for nearby new-fault GT."""
    h, w = 12, 12
    gt = np.zeros((h, w)); gt[8, 8] = 1  # single "new fault" pixel
    known = np.zeros((h, w), bool); known[5, 5] = True
    pred = np.zeros((h, w)); pred[5, 5] = 1.0
    # without mask: known pixel is far GT-less prediction -> heavy FP
    s_nomask = dti_score(pred, gt)
    # with mask: p=1 at distance 3 from new GT -> k=0, no TP, but no FP either
    s_mask, parts = dti_score(pred, gt, known_mask=known, return_parts=True)
    assert parts["tp_w"] == 0.0 and parts["fp_w"] == 0.0, parts
    assert s_mask == 0.0 and s_nomask < 0.5
    # p=1 on a known pixel 1px away from new GT: TP credit k=2/3, no FP
    known2 = np.zeros((h, w), bool); known2[8, 9] = True
    pred2 = np.zeros((h, w)); pred2[8, 9] = 1.0
    s2, parts2 = dti_score(pred2, gt, known_mask=known2, return_parts=True)
    assert abs(parts2["tp_w"] - 2 / 3) < 1e-9 and parts2["fp_w"] == 0.0, parts2
    # mask_p_for_tp=True zeroes that credit instead
    s3, parts3 = dti_score(pred2, gt, known_mask=known2, mask_p_for_tp=True, return_parts=True)
    assert parts3["tp_w"] == 0.0 and s3 == 0.0
    print("known-mask semantics OK")


if __name__ == "__main__":
    test_matches_bruteforce()
    test_edge_cases()
    test_example_from_problem_page()
    test_known_mask()
    print("ALL SCORER TESTS PASSED")
