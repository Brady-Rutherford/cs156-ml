"""Variants, reference building, the accent listening set, the fine-tuning manifests and results
table, the extra-recording cutter and the comparison folder. Synthetic audio only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from conftest import person_audio

from voices import audio, checks, compare, extra_ref, ft, tts


def _extra(root: Path, n: int = 3, text: str = "a clean sentence for the test.") -> list[dict]:
    d = root / "data" / "clips" / "extra" / "brady"
    rows = []
    for k in range(n):
        cid = f"bradyclean_room_{k:08d}"
        audio.write_wav(d / f"{cid}.wav", person_audio("brady", 9.0 + k, 24000, 700 + k), 24000)
        rows.append({"clip_id": cid, "person": "brady", "split": "extra", "source": "extra_ref",
                     "file": f"extra/brady/{cid}.wav", "dur_s": 9.0 + k, "text": text, "snr_open_db": 40.0 - k})
    tts.write_jsonl(root / "data" / "clips" / "extra_index.jsonl", rows)
    return rows


# --------------------------------------------------------------------------- variants


def test_parse_variant_parts_and_model_rules():
    v = tts.parse_variant("accent+long", "voxcpm2")
    assert v.choice == "accent" and v.ref_s == tts.MODEL_REF_MAX_S["voxcpm2"] and not v.is_default
    assert tts.parse_variant("default", "qwen3tts").is_default and tts.tag_for("qwen3tts", tts.Variant()) == "qwen3tts"
    assert tts.tag_for("voxcpm2", v) == "voxcpm2@accent+long"
    assert tts.parse_variant("cfg3", "voxcpm2").cfg == 3.0 and tts.parse_variant("xvec", "qwen3tts").mode == "xvec"
    assert tts.parse_variant("cool+auto", "qwen3tts").temp == 0.7
    for bad, model in (("xvec", "voxcpm2"), ("refonly", "qwen3tts"), ("nonsense", "voxcpm2")):
        with pytest.raises(SystemExit):
            tts.parse_variant(bad, model)


def test_long_reference_joins_clips_with_silence(pod_root):
    index = tts.load_index(pod_root)
    refs = tts.build_refs(pod_root, index, "fake", tts.parse_variant("long", "fake"))
    r = refs["brady"]
    assert len(r.clip_ids) >= 2 and r.path.name == "REAL_ref_brady.wav"
    assert r.dur_s <= tts.MODEL_REF_MAX_S["fake"] + 1.0
    x, sr = audio.read_wav(r.path)
    assert np.abs(x[-int(0.5 * sr):]).max() < 1e-3                       # ends in silence
    assert "Not AI-generated" in audio.read_info(r.path)["ICMT"]
    texts = {i["clip_id"]: i["text"] for i in index}
    assert r.text == " ".join(texts[c] for c in r.clip_ids)
    lr = tts.build_refs(pod_root, index, "fake", tts.parse_variant("longref", "fake"))["brady"]
    assert lr.prompt[0].name == f"{lr.clip_ids[0]}.wav" and lr.path.name == "REAL_ref_brady.wav"


def test_accent_and_clean_choices(pod_root):
    index = tts.load_index(pod_root)
    with pytest.raises(SystemExit):
        tts.build_refs(pod_root, index, "fake", tts.parse_variant("accent", "fake"))
    checks.cmd_accent(pod_root, checks.FakeAccent())
    acc = json.loads((pod_root / "out" / "checks" / "accent_refs.json").read_text())
    r = tts.build_refs(pod_root, index, "fake", tts.parse_variant("accent", "fake"))
    sc = acc["brady"]["score_by_clip"]
    assert r["brady"].clip_id == sorted(sc, key=lambda c: (-sc[c], c))[0]
    with pytest.raises(SystemExit):
        tts.build_refs(pod_root, index, "fake", tts.parse_variant("clean", "fake"))     # no extra recordings yet
    rows = _extra(pod_root, text="")
    with pytest.raises(SystemExit):
        tts.build_refs(pod_root, tts.load_index(pod_root), "fake", tts.parse_variant("clean", "fake"))
    rows = _extra(pod_root)
    r = tts.build_refs(pod_root, tts.load_index(pod_root), "fake", tts.parse_variant("clean", "fake"))
    assert r["brady"].clip_id in {x["clip_id"] for x in rows}


def test_accent_task_and_default_paths(pod_root):
    index = tts.load_index(pod_root)
    v = tts.parse_variant("long", "fake")
    be = tts.Fake(variant=v)
    be.tag = tts.tag_for("fake", v)
    rows = tts.task_accent(be, pod_root, tts.build_refs(pod_root, index, "fake", v), index)
    assert len(rows) == 5 + len(tts.ACCENT_TEXTS) and all(r["person"] == "brady" for r in rows)
    assert (pod_root / "out" / "fake@long" / "accent" / "manifest.jsonl").exists()
    held = [r for r in rows if r["real_clip"]]
    assert [r["real_clip"] for r in held] == [i["clip_id"] for i in tts.listen_items(index, "brady", 5)]
    assert all(len(r["ref_clips"]) >= 2 for r in rows)
    d = tts.Fake()
    tts.task_accent(d, pod_root, tts.choose_refs(pod_root, index), index)
    assert (pod_root / "out" / "fake" / "accent" / "manifest.jsonl").exists()          # default: no @
    assert tts.main(["accent", "--root", str(pod_root), "--model", "fake", "--variant", "long"]) == 0


# --------------------------------------------------------------------------- fine-tuning data and table


def _ft_root(root: Path, n_train: int = 12, n_val: int = 3) -> Path:
    d = root / "data" / "ft" / "brady"
    rows = []
    for k in range(n_train + n_val):
        cid = f"bradyft_{500 + k % 4}_{k:08d}"
        audio.write_wav(d / "wav" / f"{cid}.wav", person_audio("brady", 6.0, 24000, 900 + k), 24000)
        rows.append({"clip_id": cid, "split": "val" if k >= n_train else "train", "file": f"wav/{cid}.wav",
                     "dur_s": 6.0, "text": f"training sentence {k}."})
    tts.write_jsonl(d / "index.jsonl", rows)
    return root


def test_ft_manifests_keep_splits_and_mark_extra(pod_root):
    _ft_root(pod_root)
    _extra(pod_root)
    train, val, counts = ft.manifests(pod_root, "brady")
    assert counts["train_clips"] == 12 + 3 and counts["val_clips"] == 3 and counts["extra_clips_in_train"] == 3
    assert all(r["source"] != "extra_ref" for r in val)
    assert 0 < counts["with_ref_audio"] < counts["train_clips"]
    assert all(Path(r["audio"]).is_absolute() and Path(r["audio"]).exists() for r in train + val)
    _, _, c2 = ft.manifests(pod_root, "brady", use_extra=False)
    assert c2["extra_clips_in_train"] == 0


def test_ft_refuses_test_clips(pod_root):
    _ft_root(pod_root)
    held = next(r for r in tts.load_index(pod_root) if r["split"] == "heldout")
    rows = tts.read_jsonl(pod_root / "data" / "ft" / "brady" / "index.jsonl")
    rows[0]["clip_id"] = held["clip_id"]
    tts.write_jsonl(pod_root / "data" / "ft" / "brady" / "index.jsonl", rows)
    with pytest.raises(SystemExit):
        ft.manifests(pod_root, "brady")


def test_ft_prepare_writes_the_official_config(pod_root):
    _ft_root(pod_root)
    args = type("A", (), dict(root=pod_root, person="brady", run="t1", steps=300, ckpt_steps=100, lr=1e-4,
                              rank=32, no_extra=True, force=False, valid_steps=150))()
    info = ft.cmd_prepare(args)
    rd = ft.run_dir(pod_root, "brady", "t1")
    cfg = json.loads((rd / "config.yaml").read_text())
    assert cfg["sample_rate"] == 16000 and cfg["save_interval"] == 100 and cfg["valid_interval"] == 150
    assert cfg["lora"]["r"] == 32 and cfg["num_iters"] == 300 and cfg["pretrained_path"].endswith("models/voxcpm2")
    assert info["effective_batch"] == 16 and info["epochs"] == round(300 * 16 / 12, 1)
    assert len(tts.read_jsonl(rd / "train.jsonl")) == 12 and len(tts.read_jsonl(rd / "val.jsonl")) == 3


def test_ft_table_and_flags(pod_root):
    run = "t2"
    rd = ft.run_dir(pod_root, "brady", run)
    for s in (0, 100, 200, 300):
        (rd / "ckpt" / f"step_{s:07d}").mkdir(parents=True)
        (rd / "ckpt" / f"step_{s:07d}" / "lora_config.json").write_text('{"lora_config": {}}')
    (rd / "ckpt" / "step_0000350").mkdir()                    # an empty folder left by SIGINT: not a checkpoint
    log = ["step 0 train loss/total 3.0", "step 50 train loss/total 2.5", "step 100 train loss/total 2.0",
           "step 100 val loss/total 2.2", "step 200 val loss/total 2.3", "step 300 val loss/total 2.4",
           "step 300 train loss/total 1.5"]
    (rd / "ckpt" / "train.log").write_text("\n".join(log))
    d = pod_root / "out" / "checks"
    gen, tab = [], []
    for s, js, wer in ((0, 0.30, 0.08), (100, 0.15, 0.09), (200, 0.10, 0.10), (300, 0.22, 0.25)):
        tag = ft.ft_tag(run, s)
        gen.append({"tag": tag, "task": "accent", "person": "brady", "js_matched": js, "indian_drift": js / 3,
                    "us_drift": 0.05, "british_drift": -0.1, "emb_margin": 0.1, "nn_same": 1.0,
                    "groups": {"south_african": 0.01, "indian": js / 3, "us": 0.1, "british": 0.2}})
        tab.append({"model": tag, "task": "accent", "person": "brady", "wer": wer, "wavlm_large_sv.sim_heldout": 0.7})
    tts.write_json(d / f"accent_summary_ft_{run}.json", {"generated": gen})
    tts.write_json(d / f"summary_ft_{run}.json", {"table": tab})
    rows = ft.table(pod_root, "brady", run, wer_real=0.09, primary="default")
    by = {r["step"]: r for r in rows}
    assert by[100]["val_loss"] == 2.2 and by[300]["train_loss"] is not None
    assert "val loss above its best for 2 checkpoints" in by[300]["flags"]
    assert "WER above" in by[300]["flags"] and "further from the real profile" in by[300]["flags"]
    assert by[200]["flags"] == "" and by[200]["suggested"] and not by[100]["suggested"]
    assert (rd / "results.csv").exists()


# --------------------------------------------------------------------------- extra recordings, compare


def test_extra_ref_cuts_at_pauses(tmp_path):
    sr = 24000
    parts = []
    for k in range(6):                                   # 6 phrases of 4 s with 0.5 s pauses
        parts += [person_audio("brady", 4.0, sr, 50 + k), np.zeros(int(0.5 * sr), np.float32)]
    x = np.concatenate(parts)
    d = tmp_path / "brady"
    audio.write_wav(d / "rec.wav", x, sr)
    audio.write_wav(d / "rec_copy.wav", x[: sr * 3], sr)
    (d / "rec.m4a").write_bytes(b"not audio")             # same stem as the WAV: the WAV wins
    assert [p.name for p in extra_ref.pick_files(d)] == ["rec.wav", "rec_copy.wav"]
    segs = extra_ref.segment(x, sr)
    assert segs and all(8.0 <= b - a <= 15.0 for a, b in segs)
    for a, b in segs:                                    # cut in pauses, not inside a phrase
        for t in (a, b):
            i = int(t * sr)
            assert np.abs(x[max(0, i - 120):i + 120]).max() < 0.02 or t <= 0.2 or t >= len(x) / sr - 0.2
    res = extra_ref.cut_dir("brady", d)
    assert res["clips"] == len(segs) and all(r["text"] == "" for r in tts.read_jsonl(d / "cuts" / "index.jsonl"))


def test_compare_folder(pod_root, tmp_path):
    index = tts.load_index(pod_root)
    for name in ("default", "long"):
        v = tts.parse_variant(name, "fake")
        be = tts.Fake(variant=v)
        be.tag = tts.tag_for("fake", v)
        tts.task_accent(be, pod_root, tts.build_refs(pod_root, index, "fake", v), index)
    out = tmp_path / "cmp"
    res = compare.build("brady", "accent", ["fake", "fake@long"], pod_root / "out", pod_root / "data" / "clips", out)
    cues = json.loads((out / "cues.json").read_text())
    assert res["clones"] == 2 * (5 + 3) and cues[0]["ai_generated"] is False and cues[1]["ai_generated"] is True
    assert all(c["start_s"] < c["end_s"] for c in cues)
    assert all(audio.read_info(out / c["file"])["INAM"].startswith("[AI-GENERATED]") == c["ai_generated"] for c in cues)
    assert "AI-generated" in audio.read_info(out / "AIGEN_compare_brady_accent.wav")["ICMT"]
    res = compare.build("brady", "accent", ["fake", "fake@long"], pod_root / "out", pod_root / "data" / "clips",
                        tmp_path / "blind", blind=True)
    key = json.loads((tmp_path / "blind" / "key.json").read_text())
    assert set(key.values()) == {"fake", "fake@long"}
    assert not any("fake" in c["what"] for c in json.loads((tmp_path / "blind" / "cues.json").read_text()) if c["ai_generated"])


def test_clean_variant_applies_per_person(pod_root):
    """Only Brady has his own recordings: `clean` must give Watson the default reference, never fail."""
    _extra(pod_root)
    index = tts.load_index(pod_root)
    default = tts.choose_refs(pod_root, index)
    for spec in ("clean", "clean+long"):
        r = tts.build_refs(pod_root, index, "fake", tts.parse_variant(spec, "fake"))
        assert r["watson"] == default["watson"]
        assert all(c.startswith("bradyclean_") for c in r["brady"].clip_ids)
    assert tts.main(["accent", "--root", str(pod_root), "--model", "fake", "--variant", "clean"]) == 0
    assert tts.main(["listen", "--root", str(pod_root), "--model", "fake", "--variant", "clean+long", "--n", "2"]) == 0


def _heyman(root: Path) -> list[dict]:
    d = root / "data" / "clips" / "watson" / "heyman"
    rows = []
    for k in range(2):
        cid = f"watson_300_{k:08d}"
        audio.write_wav(d / f"{cid}.wav", person_audio("watson", 7.5, 24000, 800 + k), 24000)
        rows.append({"clip_id": cid, "person": "watson", "split": "heyman", "file": f"watson/heyman/{cid}.wav",
                     "dur_s": 7.5, "n_words": 20, "mean_conf": 0.99, "snr_open_db": 40.0 - k, "text": "hey man, a test."})
    idx = tts.read_jsonl(root / "data" / "clips" / "index.jsonl")
    tts.write_jsonl(root / "data" / "clips" / "index.jsonl", idx + rows)
    return rows


def test_heyman_variant_task_and_working_map(pod_root, tmp_path):
    index = tts.load_index(pod_root)
    with pytest.raises(SystemExit):
        tts.build_refs(pod_root, index, "fake", tts.parse_variant("heyman", "fake"))
    rows = _heyman(pod_root)
    index = tts.load_index(pod_root)
    default = tts.choose_refs(pod_root, index)
    r = tts.build_refs(pod_root, index, "fake", tts.parse_variant("heyman", "fake"))
    assert r["watson"].clip_id == rows[0]["clip_id"] and r["brady"] == default["brady"]
    rl = tts.build_refs(pod_root, index, "fake", tts.parse_variant("heyman+long", "fake"))["watson"]
    assert rl.clip_ids[0] == rows[0]["clip_id"] and len(rl.clip_ids) >= 2
    assert tts.main(["heyman", "--root", str(pod_root), "--model", "fake", "--variant", "heyman"]) == 0
    man = tts.read_jsonl(pod_root / "out" / "fake@heyman" / "heyman" / "manifest.jsonl")
    assert len(man) == len(tts.HEYMAN_TEXTS) and all(m["text"].startswith("Hey man,") and m["person"] == "watson" for m in man)
    name, vm = tts.parse_variant_map("working", "fake")
    assert name == "working" and vm["brady"].name == "accent+long" and vm["watson"].is_default
    with pytest.raises(SystemExit):
        tts.parse_variant_map("brady=cfg3,watson=default", "voxcpm2")      # model settings must agree
    checks.cmd_accent(pod_root, checks.FakeAccent())
    assert tts.main(["listen", "--root", str(pod_root), "--model", "fake", "--variant", "working", "--n", "2"]) == 0
    run = json.loads((pod_root / "out" / "fake@working" / "listen" / "run.json").read_text())
    assert len(run["refs"]["brady"]["clips"]) >= 2 and run["refs"]["watson"]["clip_id"] == default["watson"].clip_id


def test_compare_heyman_and_numbers(pod_root, tmp_path):
    rows = _heyman(pod_root)
    index = tts.load_index(pod_root)
    for spec in ("default", "heyman"):
        v = tts.parse_variant(spec, "fake")
        be = tts.Fake(variant=v)
        be.tag = tts.tag_for("fake", v)
        tts.task_heyman(be, pod_root, tts.build_refs(pod_root, index, "fake", v))
    import pandas as pd
    real = pd.DataFrame([{**rows[0], "split": "heyman_real", "class_id": 300}])
    real.to_parquet(pod_root / "data" / "clips" / "index.parquet")
    res = compare.build("watson", "heyman", ["fake", "fake@heyman"], pod_root / "out", pod_root / "data" / "clips",
                        tmp_path / "hm")
    cues = json.loads((tmp_path / "hm" / "cues.json").read_text())
    assert cues[0]["what"].startswith("REAL, him saying it") and res["clones"] == 2 * len(tts.HEYMAN_TEXTS)
    checks.cmd_accent(pod_root, checks.FakeAccent())
    nums = compare.numbers("watson", "heyman", ["fake", "fake@heyman"], pod_root / "out")
    assert len(nums) == 2 * len(tts.HEYMAN_TEXTS) and all(n["js_to_real"] is not None for n in nums)



def test_ft_tags_are_person_aware():
    assert ft.ft_tag("r1", 650) == "voxcpm2-ft-r1-s000650"
    assert ft.ft_tag("r1", 650, "watson") == "voxcpm2-ft-watson-r1-s000650"
    assert ft.ft_suffix("brady", "r2") == "_ft_r2" and ft.ft_suffix("watson", "r1") == "_ft_watson_r1"


def test_trim_matches_minutes_keeping_spread():
    import pandas as pd
    from voices import ft_data

    rng = np.random.default_rng(0)
    rows = [{"class_id": c, "split": "train", "dur_s": 9.0, "snr_open_db": float(rng.uniform(20, 45)),
             "mean_conf": 0.95, "file": f"wav/{c}_{k}.wav"} for c in range(5) for k in range(10 + 10 * c)]
    df = pd.DataFrame(rows)
    out = ft_data.trim(df, "train", 20.0)
    assert out["dur_s"].sum() / 60 <= 20.0 and out["dur_s"].sum() / 60 > 20.0 - 0.2
    per = out.groupby("class_id")["dur_s"].sum() / 60
    orig = df.groupby("class_id")["dur_s"].sum() / 60
    cut = per[per < orig - 1e-9]
    assert len(cut) and cut.max() - cut.min() <= 0.15 + 1e-9            # trimmed classes end level ...
    assert cut.min() >= per[per >= orig - 1e-9].max() - 0.15             # ... and no lower than the untouched ones
    kept_snr = out[out["class_id"] == 4]["snr_open_db"].min()
    dropped_snr = df[(df["class_id"] == 4) & ~df.index.isin(out.index)]["snr_open_db"].max()
    assert kept_snr >= dropped_snr                                         # lowest quality went first



def test_announced_track(pod_root, tmp_path):
    rows = _heyman(pod_root)
    index = tts.load_index(pod_root)
    for spec in ("default", "heyman"):
        v = tts.parse_variant(spec, "fake")
        be = tts.Fake(variant=v)
        be.tag = tts.tag_for("fake", v)
        tts.task_accent(be, pod_root, tts.build_refs(pod_root, index, "fake", v), index, people=("watson",))
    said = []

    def fake_say(text, voice=None):
        said.append(text)
        return audio.tone_marker(24000)

    res = compare.build_announced("watson", "accent", ["fake", "fake@heyman"],
                                  {"fake@heyman": "Zero-shot, short reference"}, pod_root / "out",
                                  pod_root / "data" / "clips", tmp_path / "ann", speak=fake_say)
    cues = json.loads((tmp_path / "ann" / "cues.json").read_text())
    assert res["sentences"] == 5 + 3
    assert said.count("Real recording.") == 1 and "Zero-shot, short reference." in said and "Sentence one." in said
    first = [c for c in cues if c["group"] == "sentence 1"]
    assert [c["ai_generated"] for c in first] == [False, True, True]                 # real first where it exists
    last = [c for c in cues if c["group"] == "sentence 8"]
    assert [c["ai_generated"] for c in last] == [True, True]                         # a "hey man" line: no real
    assert "AI-generated" in audio.read_info(tmp_path / "ann" / res["track"])["ICMT"]
