"""Windows own every stream position exactly once, for training and scoring alike."""

import numpy as np

from handtoken import chunks


def fake(n_tok: int, header: int, rng) -> dict:
    dec_pos = np.sort(rng.choice(n_tok, size=max(1, n_tok // 7), replace=False)).astype(np.int32)
    hand = np.sort(rng.choice(n_tok, size=3, replace=False)).astype(np.int32)
    return {"ids": rng.integers(5, 90, n_tok).astype(np.int32),
            "wclass": rng.integers(0, 6, n_tok).astype(np.uint8),
            "emit": np.arange(n_tok, dtype=np.float32), "dec_pos": dec_pos,
            "dec_t": dec_pos.astype(np.float64) * 2.0, "dec_y": rng.integers(0, 2, len(dec_pos)).astype(np.int8),
            "dec_counted": rng.random(len(dec_pos)) < 0.6, "hand_pos": hand,
            "header": rng.integers(5, 90, header).astype(np.int32)}


def test_every_position_is_owned_once():
    rng = np.random.default_rng(0)
    for n_tok, header, window in [(5000, 100, 1024), (300, 40, 512), (4097, 1, 256),
                                  (9000, 333, 2048), (1024, 0, 512), (511, 17, 256)]:
        a = fake(n_tok, header, rng)
        plan = chunks.plan(1, n_tok, header, window)
        owned = np.concatenate([np.arange(c.own, c.end) for c in plan])
        assert (owned == np.arange(n_tok)).all()
        seen_dec, seen_tgt = [], []
        for c in plan:
            w = chunks.assemble(a, c)
            assert len(w["ids"]) <= window
            assert (w["ids"][: header] == a["header"]).all()
            off = header - c.start
            assert (w["ids"][w["dec_pos"]] == a["ids"][w["dec_pos"] - off]).all()
            assert (w["ids"][w["lm_pos"] + 1] == w["lm_tgt"]).all()      # next-token targets
            assert c.end - c.start >= min(n_tok, 2) and (c.own == 0 or c.own - c.start >= (c.end - c.start) // 4)
            seen_dec.append(w["dec_pos"] - off), seen_tgt.append(w["lm_pos"] + 1 - off)
        assert (np.concatenate(seen_dec) == a["dec_pos"]).all()
        first = 0 if header else 1
        assert (np.concatenate(seen_tgt) == np.arange(first, n_tok)).all()


def test_collate_pads_and_indexes():
    rng = np.random.default_rng(1)
    a = fake(700, 20, rng)
    ws = [chunks.assemble(a, c) for c in chunks.plan(3, 700, 20, 256)]
    b = chunks.collate(ws[-2:], pad_id=0)
    assert b["ids"].shape[0] == 2 and b["mask"].sum() == sum(len(w["ids"]) for w in ws[-2:])
    assert (b["ids"][b["lm_b"], b["lm_pos"] + 1] == b["lm_tgt"]).all()
    assert (b["mask"][b["dec_b"], b["dec_pos"]] == 1).all()
    assert (b["dec_class"] == 3).all()
