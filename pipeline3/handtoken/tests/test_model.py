"""The model's two readouts, its loss, saving and resuming, on a tiny from-scratch model."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from handtoken import chunks, metrics, smoke, split, train  # noqa: E402
from handtoken.model import HandLM, LossCfg, ModelCfg, build, check_split, to_device  # noqa: E402

VOCAB = 300


def fake_class(cid: int, rng, n_tok: int = 900) -> dict:
    """Random tokens; the label is 1 when token 7 was among the last four, so there is
    something to learn from the text."""
    ids = rng.integers(10, VOCAB, n_tok).astype(np.int32)
    cue = np.flatnonzero(rng.random(n_tok) < 0.02)
    ids[cue] = 7
    dec_pos = np.arange(3, n_tok, 4).astype(np.int32)
    y = np.array([int(((cue >= p - 3) & (cue <= p)).any()) for p in dec_pos], np.int8)
    return {"ids": ids, "wclass": rng.integers(0, 4, n_tok).astype(np.uint8),
            "emit": np.arange(n_tok, dtype=np.float32) / 2, "dec_t": dec_pos / 2.0,
            "dec_pos": dec_pos, "dec_y": y, "dec_counted": np.ones(len(dec_pos), bool),
            "hand_pos": np.zeros(0, np.int32), "header": np.arange(10, 30, dtype=np.int32)}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    import pandas as pd
    root = tmp_path_factory.mktemp("ht")
    (root / "streams").mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for cid in range(1, 13):
        a = fake_class(cid, rng)
        np.savez_compressed(root / "streams" / f"{cid}.npz", **a)
        rows.append({"class_id": cid, "n_pos": int(a["dec_y"].sum()), "course_code": "X",
                     "outer_fold": cid % 4})
    man = pd.DataFrame(rows)
    (root / "split.json").write_text(json.dumps(split.make(man, fold=0, n_val=2)))
    (root / "meta.json").write_text(json.dumps({"markers": {"hand_first": 5, "pad": 0}}))
    return root, smoke.tiny_model(root / "lm", VOCAB, hidden=32, layers=2)


def cfgs(data, out, **kw):
    root, base = data
    t = train.TrainCfg(data=str(root), out=str(out), window=256, batch=4, accum=1, epochs=1000.0,
                       max_steps=kw.pop("max_steps", 8), lr=3e-3, head_lr=3e-3,
                       eval_every=kw.pop("eval_every", 4), log_every=50, eval_batch=4,
                       stop_after=kw.pop("stop_after", 0))
    m = ModelCfg(base=base, lora_r=0, train_all=True, dtype="float32", grad_ckpt=False)
    return t, m, LossCfg(**kw)


def test_body_plus_output_layer_is_the_model(data):
    _, base = data
    model = build(ModelCfg(base=base, lora_r=0, dtype="float32"), 5, 0.02, torch.device("cpu"))
    ids = torch.randint(10, VOCAB, (2, 40))
    assert check_split(model.lm, ids) < 1e-4
    # the hand row starts at the base rate and gives the same score everywhere
    z = model.hand_logit(model.hidden(ids, torch.ones_like(ids))[1], torch.tensor([0, 1]), torch.tensor([5, 9]))
    assert torch.allclose(torch.sigmoid(z), torch.tensor([0.02, 0.02]), atol=1e-6)


def test_loss_reaches_the_hand_row_and_respects_weights(data):
    root, base = data
    model = build(ModelCfg(base=base, lora_r=0, train_all=True, dtype="float32"), 5, 0.02,
                  torch.device("cpu"))
    corpus = chunks.Corpus(root, [1, 2], 256)
    batch = to_device(next(corpus.batches(2, 0)), torch.device("cpu"))
    res = model.loss(batch, LossCfg())
    res["loss"].backward()
    assert model.hand[-1].weight.grad.abs().sum() > 0
    off = model.loss(batch, LossCfg(lam_lm=0.0))
    assert float(off["lm"]) == 0.0
    assert float(off["hand"].detach()) == pytest.approx(float(res["hand"].detach()))
    only_me = model.loss(batch, LossCfg(lm_weights=(0, 0, 0, 1.0, 0, 0)))
    assert only_me["n_lm"] == int((batch["lm_wclass"] == 3).sum()) < res["n_lm"]


def test_training_learns_and_resumes_exactly(data, tmp_path):
    full = train.run(*cfgs(data, tmp_path / "a", max_steps=200, eval_every=50, lam_lm=0.0),
                     device=torch.device("cpu"))
    log = [json.loads(x) for x in (tmp_path / "a" / "log.jsonl").read_text().splitlines()]
    evals = [r for r in log if "eval" in r]
    assert evals[0]["val_ap_w_hand"] < evals[-1]["val_ap_w_hand"]
    assert full["best_val_ap_w"] > 3 * evals[-1]["val_base_rate"]           # the cue is learned
    assert full["stopped"] == "finished" and (tmp_path / "a" / "best.pt").exists()
    # 8 steps in one go == interrupted after 3, then continued (same schedule, same order)
    train.run(*cfgs(data, tmp_path / "b", max_steps=8), device=torch.device("cpu"))
    part = train.run(*cfgs(data, tmp_path / "c", max_steps=8, stop_after=3),
                     device=torch.device("cpu"))
    assert part["steps"] == 3 and part["stopped"].startswith("stopped after")
    train.run(*cfgs(data, tmp_path / "c", max_steps=8), device=torch.device("cpu"))
    b = torch.load(tmp_path / "b" / "state.pt", weights_only=False)
    c = torch.load(tmp_path / "c" / "state.pt", weights_only=False)
    assert b["st"]["step"] == c["st"]["step"] == 8
    for k in b["trainable"]:
        assert torch.allclose(b["trainable"][k], c["trainable"][k], atol=1e-5), k


def test_scores_survive_mixed_precision(data):
    """Under bfloat16 autocast (as on the GPU) the scores must still be float32 and fine-grained."""
    root, base = data
    model = build(ModelCfg(base=base, lora_r=0, dtype="float32"), 5, 0.02, torch.device("cpu"))
    torch.nn.init.normal_(model.hand[-1].weight, std=0.05)
    corpus = chunks.Corpus(root, [1, 2], 256)
    batch = to_device(next(corpus.batches(2, 0)), torch.device("cpu"))
    plain = model.score(batch)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = model.score(batch)
        loss = model.loss(batch, LossCfg())
    assert mixed["z"].dtype == np.float32 and mixed["lp_now"].dtype == np.float32
    assert np.isfinite(loss["loss"].item())
    assert len(np.unique(mixed["z"])) > 0.9 * len(mixed["z"])          # not rounded into ties
    assert np.corrcoef(plain["z"], mixed["z"])[0, 1] > 0.99
    assert np.corrcoef(plain["lp_now"], mixed["lp_now"])[0, 1] > 0.99


def test_scores_cover_every_moment_once(data, tmp_path):
    from handtoken import score
    root, _ = data
    train.run(*cfgs(data, tmp_path / "r", max_steps=4), device=torch.device("cpu"))
    res = score.run(root, tmp_path / "r", "test", "best.pt", 4, device=torch.device("cpu"))
    import pandas as pd
    df = pd.read_parquet(res["out"])
    want = sum(len(np.load(root / "streams" / f"{c}.npz")["dec_t"])
               for c in json.loads((root / "split.json").read_text())["test"])
    assert len(df) == want and res["duplicate_moments"] == 0
    assert np.isfinite(df["z"]).all() and (df["lp_now"] <= 0).all()
    assert 0 <= metrics.ap_within(df["y"], df["z"], df["class_id"]) <= 1
