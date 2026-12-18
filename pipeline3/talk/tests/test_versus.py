import numpy as np

from talk import versus as V


def test_npz_rows_streams_the_right_rows(tmp_path):
    a = np.random.default_rng(0).integers(0, 255, (1300, 6, 6, 3), dtype=np.uint8)
    p = tmp_path / "c.npz"
    np.savez_compressed(p, images=a, person=np.zeros(1300, np.int8))
    idx = np.array([0, 511, 512, 1024, 1299])
    assert np.array_equal(V.npz_rows(p, "images", idx, block=512), a[idx])


def test_change_separates_tint_from_structure():
    rng = np.random.default_rng(1)
    before = rng.integers(40, 200, (4, 32, 32, 3)).astype(np.uint8)
    mask = np.ones((32, 32), np.float32)
    tinted = np.clip(before.astype(int) + [6, 0, -6], 0, 255).astype(np.uint8)
    c = V.change(before, tinted, mask)
    assert abs(c["tint_rgb_grey"][0] - 6) < 0.1 and abs(c["tint_rgb_grey"][2] + 6) < 0.1
    assert c["change_without_tint_grey"] < 0.1 and abs(c["change_in_mask_grey"] - 4) < 0.1


def test_crop_geometry_matches_the_strip_rule():
    from faces.ae.dataset import RULE
    g = V.geometry(48)
    assert abs(g["side"] - RULE.side) < 1e-6 and abs(g["lift"] - RULE.lift) < 1e-6
