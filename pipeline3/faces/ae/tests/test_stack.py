"""Multi-frame fusion on invented images: a known high-resolution pattern, many shifted,
noisy, downsampled copies."""

import math

import cv2
import numpy as np
import pandas as pd
import pytest
from test_dataset import _write_faces

from faces.ae import dataset as D
from faces.ae import stack as S

SCALE = 3


def hr_pattern(size: int = 144, seed: int = 0) -> np.ndarray:
    """Smooth colour field plus sharp strokes, values in [0.1, 0.9]."""
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.random((size, size, 3)).astype(np.float32), (0, 0), 6)
    base = (base - base.min()) / (base.max() - base.min())
    img = 0.15 + 0.6 * base
    for _ in range(14):
        p1 = tuple(int(v) for v in rng.integers(8, size - 8, 2))
        p2 = tuple(int(v) for v in rng.integers(8, size - 8, 2))
        col = tuple(float(c) for c in rng.uniform(0.1, 0.9, 3))
        cv2.line(img, p1, p2, col, int(rng.integers(1, 4)), cv2.LINE_AA)
    return np.clip(img, 0.1, 0.9).astype(np.float32)


def lr_copy(hr: np.ndarray, dx: float, dy: float, ang: float, rng, noise: float = 0.05):
    """The pattern moved by (dx, dy) high-res pixels and turned by `ang` degrees, shrunk 3x by
    area averaging, with Gaussian noise."""
    n = hr.shape[0]
    M = cv2.getRotationMatrix2D((n / 2, n / 2), ang, 1.0)
    M[:, 2] += (dx, dy)
    moved = cv2.warpAffine(hr, M, (n, n), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    lr = cv2.resize(moved, (n // SCALE, n // SCALE), interpolation=cv2.INTER_AREA)
    return np.clip(lr + rng.normal(0, noise, lr.shape), 0, 1).astype(np.float32)


def up(lr: np.ndarray) -> np.ndarray:
    n = lr.shape[0] * SCALE
    return np.clip(cv2.resize(lr, (n, n), interpolation=cv2.INTER_CUBIC), 0, 1)


def psnr_center(a: np.ndarray, b: np.ndarray, border: int = 18) -> float:
    d = a[border:-border, border:-border] - b[border:-border, border:-border]
    return 10 * math.log10(1 / float(np.mean(d ** 2)))


def frames_for(hr, n, seed=1, noise=0.05):
    rng = np.random.default_rng(seed)
    out = [up(lr_copy(hr, 0, 0, 0, rng, noise))]                 # the target: unmoved
    for _ in range(n - 1):
        out.append(up(lr_copy(hr, *rng.uniform(-4, 4, 2), rng.uniform(-1.5, 1.5), rng, noise)))
    return out


def test_stack_beats_single_and_improves_with_n():
    hr = hr_pattern()
    frames = frames_for(hr, 40)
    cfg = S.StackCfg(scale=SCALE)
    stacks, info = S.fuse(frames, cfg, (1, 4, 16))
    p = {n: psnr_center(img, hr) for n, img in stacks.items()}
    assert info["used"][16] >= 14 and len(info["rejected"]) <= 3
    assert p[4] > p[1] + 1.0, p
    assert p[16] > p[4] + 0.5, p


def test_misregistered_frames_are_rejected():
    hr = hr_pattern()
    good = frames_for(hr, 12, seed=2)
    rng = np.random.default_rng(5)
    other = [up(lr_copy(hr_pattern(seed=9 + j), 0, 0, 0, rng)) for j in range(3)]   # wrong face
    turned = [up(lr_copy(hr, 0, 0, 35, rng))]                                       # far turned
    frames = [good[0]] + other + turned + good[1:]
    stacks, info = S.fuse(frames, S.StackCfg(scale=SCALE), (1, 8))
    bad = {1, 2, 3, 4}
    assert bad <= set(info["rejected"]) and not bad & set(info["kept"])
    assert psnr_center(stacks[8], hr) > psnr_center(stacks[1], hr) + 1.0


def test_registration_undoes_a_known_shift():
    hr = hr_pattern()
    rng = np.random.default_rng(3)
    target = up(lr_copy(hr, 0, 0, 0, rng, noise=0.01))
    moved = up(lr_copy(hr, 5.0, -3.5, 1.0, rng, noise=0.01))
    W, rho, ok = S.register(moved, target, S.StackCfg(scale=SCALE))
    assert ok and rho > 0.95
    before = psnr_center(moved, target)
    after = psnr_center(S.apply_warp(moved, W), target)
    assert after > before + 8, (before, after)


def test_robust_mean_ignores_an_outlier_frame():
    clean = np.full((5, 8, 8, 3), 0.4, np.float32)
    frames = np.concatenate([clean, np.ones((1, 8, 8, 3), np.float32)])
    assert np.allclose(S.robust_mean(frames, 0.2), 0.4)
    assert not np.allclose(frames.mean(0), 0.4)


def test_scores_and_no_reference_measures():
    hr = hr_pattern()
    rng = np.random.default_rng(4)
    noisy = np.clip(hr + rng.normal(0, 0.08, hr.shape), 0, 1).astype(np.float32)
    valid = np.ones(hr.shape[:2], bool)
    s_same, s_noisy = S.score(hr, hr, valid), S.score(noisy, hr, valid)
    assert s_same["psnr"] > 60 and s_same["ssim"] > 0.999
    assert s_noisy["psnr"] < 30 and s_noisy["ssim"] < 0.9
    # a gain/offset change of the whole image is forgiven by `psnr`, not by `psnr_raw`
    dim = np.clip(0.8 * hr + 0.05, 0, 1)
    assert S.score(dim, hr, valid)["psnr"] > 50 > S.score(dim, hr, valid)["psnr_raw"]
    d_clean, d_noisy = S.detail(hr, 96), S.detail(noisy, 96)
    assert d_noisy["noise"] > 2 * d_clean["noise"]
    assert abs(d_noisy["midband"] / d_clean["midband"] - 1) < 0.5


def test_stage_alignment_recovers_a_larger_view(tmp_path):
    """A 4x larger rendering of an invented tile plays the stage face: mapped through the
    face boxes and refined by ECC, it lines up with the strip crop."""
    from test_dataset import index_row, make_tile

    tile = make_tile(seed=3)
    big = cv2.resize(tile, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    r = pd.Series(index_row(1, "brady", 0))
    df = pd.DataFrame([r])
    b = D.crop_boxes(df)
    trow = pd.Series({**r.to_dict(), "x0": b["x0"][0], "y0": b["y0"][0], "side": b["side"][0],
                      "label_top": D.label_top(df)[0]})
    srow = pd.Series({"face_x": 4 * r["face_x"] + 2, "face_y": 4 * r["face_y"] - 1,
                      "face_w": 4 * r["face_w"] * 1.03, "face_h": 4 * r["face_h"] * 1.03})
    ref, valid = S.render_stage(big, srow, trow, 96)
    single = S.render(tile, trow["x0"], trow["y0"], trow["side"], trow["label_top"], 96)
    ref_a, val_a, rho, W = S.align_reference(single, ref, valid)
    assert rho > 0.9 and val_a.mean() > 0.9
    assert S.score(single, ref_a, val_a)["psnr"] > S.score(single, ref, valid)["psnr"]


def test_pool_stacks_real_style_tiles(tmp_path):
    _write_faces(tmp_path, n_classes=1, per=24, odd=())
    df = S.strip_rows(faces_dir=tmp_path)
    pools = list(S.pools_for(df, tmp_path, pca=None))
    assert pools
    _, pool = pools[0]
    stacks, info = pool.stack(5, S.StackCfg(scale=2.0, rho_min=0.5), (1, 4))
    o = int(round(2 * pool.rows["side"].iloc[5]))
    assert stacks[4].shape == (o, o, 3) and info["used"][4] >= 2
    order = pool.order(5)
    assert 5 not in order
    near = np.abs(pool.t[order] - pool.t[5]) <= S.CFG.window_s
    assert near[: near.sum()].all()                      # time neighbours come first


@pytest.mark.parametrize("n", [4])
def test_dataset_cache_from_stacks(tmp_path, n):
    _write_faces(tmp_path, n_classes=4, per=24, odd=())
    out = tmp_path / "ae_data" / "stacks.npz"
    D.build(tmp_path, out, D.CropRule(size=32), cap_per_person=40, seed=0, stack_n=n)
    z = np.load(out)
    assert z["images"].shape[1:] == (32, 32, 3) and len(z["images"]) > 0
    assert "stack_used" in z.files and z["stack_used"].max() <= n


# --------------------------------------------------------------------------- dense bursts


def burst(hr, n, rho_noise, seed=0, noise=0.05, drift=0.4):
    """n consecutive frames: the pattern drifts by a fraction of a pixel per frame; each
    frame's noise is rho_noise x the previous frame's noise + fresh noise (a codec carrying
    errors forward has rho near 1; independent frames have 0)."""
    rng = np.random.default_rng(seed)
    out, prev = [], None
    for k in range(n):
        lr = lr_copy(hr, drift * k - drift * n / 2, 0.3 * drift * k, 0, rng, noise=0.0)
        fresh = rng.normal(0, noise, lr.shape)
        e = fresh if prev is None else rho_noise * prev + math.sqrt(1 - rho_noise ** 2) * fresh
        prev = e
        out.append(up(np.clip(lr + e, 0, 1).astype(np.float32)))
    return out


def test_shared_frame_errors_cap_the_stacking_gain():
    """Independent noise averages away; noise carried from frame to frame does not."""
    hr = hr_pattern()
    gains = {}
    for rho in (0.0, 0.9):
        frames = burst(hr, 15, rho)
        # frames ordered by time distance to the middle one (as the dense evaluation does)
        mid = 7
        order = [mid] + sorted((i for i in range(15) if i != mid), key=lambda i: abs(i - mid))
        stacks, info = S.fuse([frames[i] for i in order], S.StackCfg(scale=SCALE), (1, 7))
        assert info["used"][7] == 7
        truth = S.apply_warp(up(lr_copy(hr, 0.4 * mid - 0.4 * 15 / 2, 0.12 * mid, 0,
                                        np.random.default_rng(0), noise=0.0)), np.eye(2, 3, dtype=np.float32))
        gains[rho] = psnr_center(stacks[7], truth) - psnr_center(stacks[1], truth)
    assert gains[0.0] > 1.5 and gains[0.0] > gains[0.9] + 1.0, gains


def test_error_split_and_lag_correlation():
    rng = np.random.default_rng(0)
    ref = hr_pattern(32, seed=4)
    mask = np.ones((32, 32), bool)
    shared = rng.normal(0, 0.05, ref.shape)
    indep = [np.clip(ref + 0.5 * shared + rng.normal(0, 0.05, ref.shape), 0, 1).astype(np.float32)
             for _ in range(12)]
    same = [np.clip(ref + shared + rng.normal(0, 0.005, ref.shape), 0, 1).astype(np.float32)
            for _ in range(12)]
    a, b = S.error_split(indep, ref, mask), S.error_split(same, ref, mask)
    assert a["varying_share"] > 0.6 and b["varying_share"] < 0.05
    assert a["bound_db"] > b["bound_db"]
    lags = S.lag_correlations(indep, list(range(12)), mask, lags=(1, 4))
    assert abs(lags[1]) < 0.2                          # independent: near -1/(n-1)
    carried, prev = [], rng.normal(0, 0.05, ref.shape)
    for _ in range(12):                                # AR(1) errors from frame to frame
        prev = 0.9 * prev + math.sqrt(1 - 0.81) * rng.normal(0, 0.05, ref.shape)
        carried.append(np.clip(ref + prev, 0, 1).astype(np.float32))
    assert S.lag_correlations(carried, list(range(12)), mask, lags=(1,))[1] > 0.5


def test_matched_denoise_matches_smoothness():
    rng = np.random.default_rng(1)
    native = np.clip(hr_pattern(48) + rng.normal(0, 0.04, (48, 48, 3)), 0, 1).astype(np.float32)
    up96 = np.clip(cv2.resize(native, (96, 96), interpolation=cv2.INTER_CUBIC), 0, 1)
    target = S.midband(cv2.GaussianBlur(up96, (0, 0), 1.2))          # a smoother target
    for kind in ("gauss", "nlm"):
        y, prm = S.matched_denoise(native, 96, target, kind)
        assert y.shape == (96, 96, 3) and prm > 0
        assert abs(math.log(S.midband(y) / target)) < abs(math.log(S.midband(up96) / target))


def test_burst_target_is_the_nearest_frame_with_a_face():
    rows = pd.DataFrame({"frame_t_s": [9.9, 10.02, 10.1, 9.96], "k": [0, 1, 2, 3],
                         "face_w": [18.0, np.nan, 18.0, 18.0], "face_h": [24.0, np.nan, 24.0, 24.0],
                         "face_x": 33.0, "face_y": 14.0, "w": 84, "h": 68, "label_y0": 48,
                         "file": ["a", "b", "c", "d"]})
    ordered, trow = S.burst_target(rows, 10.0)
    assert trow["k"] == 3 and ordered["k"].iloc[0] == 3
    assert list(ordered["k"]) == [3, 1, 0, 2]
    assert trow["label_top"] == 48 and trow["side"] == pytest.approx(1.3 * 24)
