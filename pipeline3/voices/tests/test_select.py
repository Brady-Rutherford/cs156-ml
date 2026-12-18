"""Clip selection on synthetic event tables: single speaker, margins, shape, held-out split."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from conftest import person_audio, synthetic_class

from voices import audio
from voices import extract_clips as ec

CFG = ec.CFG
SEEDS = range(30)


def _others(voice, words, person):
    oth = ec.other_events(voice, person)
    ow = words[~ec.own_word_mask(words, person)]
    a = np.r_[oth["start_s"].to_numpy(float), ow["start_s"].to_numpy(float)]
    b = np.r_[oth["end_s"].to_numpy(float), ow["end_s"].to_numpy(float)]
    return a, b


def _gap(lo, hi, a, b):
    """Distance from [lo, hi] to the nearest [a, b] (negative when they overlap)."""
    return np.maximum(a - hi, lo - b).min() if len(a) else math.inf


def _all_clips(cfg=CFG, seeds=SEEDS):
    for seed in seeds:
        voice, words = synthetic_class(seed)
        for person in ec.PEOPLE:
            for c in ec.class_candidates(1, voice, words, person, cfg):
                yield seed, voice, words, person, c


def test_synthetic_world_yields_clips_for_both():
    got = {p: 0 for p in ec.PEOPLE}
    for _, _, _, person, _ in _all_clips():
        got[person] += 1
    assert got["brady"] >= 20 and got["watson"] >= 20, got


@pytest.mark.parametrize("margin", [0.5, 1.0, 2.0])
def test_no_clip_window_comes_near_another_speaker(margin):
    """The whole window the cut may use, not just the planned clip, keeps margin_s from every
    other speaker's event (any room, logged or inferred) and every word of anyone else."""
    cfg = ec.Config(margin_s=margin)
    n = 0
    for _, voice, words, person, c in _all_clips(cfg, range(12)):
        a, b = _others(voice, words, person)
        assert _gap(c.lo_s, c.hi_s, a, b) >= margin - 1e-9
        n += 1
    assert n > 10


def test_brady_clips_avoid_the_professors_inferred_turns():
    for _, voice, _, person, c in _all_clips():
        if person != "brady":
            continue
        prof = voice[(voice["role"] == "prof") & voice["inferred"]]
        assert _gap(c.lo_s, c.hi_s, prof["start_s"].to_numpy(), prof["end_s"].to_numpy()) >= CFG.margin_s - 1e-9


def test_clip_holds_only_its_own_words_and_starts_and_ends_in_pauses():
    for _, _, words, person, c in _all_clips():
        w = words.sort_values("start_s")
        inside = w[(w["start_s"] < c.hi_s) & (w["end_s"] > c.lo_s)]
        assert ec.own_word_mask(inside, person).all()
        assert len(inside) == c.n_words                       # no word half-in at the window edges
        assert c.lo_s <= c.start_s <= c.speech_start_s and c.speech_end_s <= c.end_s <= c.hi_s
        before = w[w["end_s"] <= c.speech_start_s]["end_s"]
        after = w[w["start_s"] >= c.speech_end_s]["start_s"]
        if len(before):
            assert c.speech_start_s - before.max() >= CFG.min_pause_s - 1e-9
        if len(after):
            assert after.min() - c.speech_end_s >= CFG.min_pause_s - 1e-9


def test_clip_shape_and_trimmed_own_span():
    for _, voice, _, person, c in _all_clips():
        assert CFG.min_s - 1e-9 <= c.speech_s <= CFG.max_s - 2 * CFG.lead_max_s + 1e-9
        assert c.hi_s - c.lo_s <= CFG.max_s + 1e-9                       # any cut inside stays <= 15 s
        assert c.speech_start_s - c.lo_s <= CFG.lead_max_s + 1e-3
        own = ec.own_events(voice, person)
        t = CFG.edge_trim_s
        spans = ec.merge_spans((a + t, b - t) for a, b in zip(own["start_s"], own["end_s"]) if b - a > 2 * t)
        assert any(a - 1e-9 <= c.speech_start_s and c.speech_end_s <= b + 1e-9 for a, b in spans)
        assert c.max_pause_s <= CFG.max_inner_pause_s


def _one_speaker_world(extra_events=()):
    rng = np.random.default_rng(0)
    from conftest import speech_words

    ws = speech_words(rng, 0.0, 60.0)
    V = [("me", -0.3, 60.3, True, False, True), *extra_events]
    voice = pd.DataFrame(V, columns=["role", "start_s", "end_s", "room_main", "inferred", "word_bearing"])
    voice.insert(0, "class_id", 1)
    words = pd.DataFrame({"class_id": 1, "w_idx": range(len(ws)), "start_s": [a for a, _ in ws],
                          "end_s": [b for _, b in ws], "text_masked": [f"w{i}" for i in range(len(ws))],
                          "conf": 0.97, "filler": False, "role": "me", "role_event_start_s": -0.3})
    return voice, words


@pytest.mark.parametrize("margin", [0.5, 1.0, 2.5])
def test_margin_around_a_wordless_interjection(margin):
    voice, words = _one_speaker_world([("student", 30.0, 31.0, True, False, False)])
    clips = ec.class_candidates(1, voice, words, "brady", ec.Config(margin_s=margin))
    assert clips, "60 s of speech should give clips"
    for c in clips:
        assert c.hi_s <= 30.0 - margin + 1e-9 or c.lo_s >= 31.0 + margin - 1e-9


def test_breakouts_and_masked_names_are_excluded():
    voice, words = _one_speaker_world()
    segs = pd.DataFrame({"class_id": 1, "start_s": [0.0, 20.0, 40.0], "seg_type": ["lecture", "breakout", "lecture"]})
    clips = ec.class_candidates(1, voice, words, "brady", CFG, segs, T_end=60.0)
    assert clips and all(c.hi_s <= 20.0 or c.lo_s >= 40.0 for c in clips)
    words.loc[:, "text_masked"] = "[name]"
    assert ec.class_candidates(1, voice, words, "brady", CFG) == []


def test_low_confidence_and_odd_rates_fail_the_transcript_rules():
    voice, words = _one_speaker_world()
    words["conf"] = 0.5
    assert ec.class_candidates(1, voice, words, "brady", CFG) == []
    c = ec.class_candidates(1, *_one_speaker_world(), "brady", CFG)[0]
    c.rate_wps = 6.0
    assert ec.transcript_ok(c, CFG) == "rate"


def test_cli_refuses_margins_below_half_a_second():
    with pytest.raises(SystemExit):
        ec.main(["plan", "--margin", "0.3"])


# --------------------------------------------------------------------------- sets


def test_split_classes_disjoint_and_spread():
    order = list(range(100, 125))
    counts = {c: (c % 5) + 1 for c in order}
    ref, held = ec.split_classes(order, counts, CFG)
    assert not set(ref) & set(held)
    assert len(held) >= CFG.heldout_classes and len(ref) >= CFG.ref_min_classes
    assert sum(counts[c] for c in held) >= CFG.heldout_pool * CFG.heldout_n or len(held) == CFG.heldout_max_classes


def test_split_classes_keeps_enough_reference_classes():
    order = list(range(6))
    ref, held = ec.split_classes(order, dict.fromkeys(order, 3), CFG)
    assert not set(ref) & set(held) and len(ref) >= 1


def test_pick_fills_tier_by_tier_round_robin():
    mk = lambda cid, k: ec.Clip(cid, "brady", 0, 10, 0, 10.0, 0.2, 9.8, 30, 0.95 - k / 100, 0, 3, 0, 0.3, False, "")  # noqa: E731
    items = [mk(c, k) for c in (1, 2, 3) for k in range(5)]
    got = ec.pick(items, [[1, 2], [3]], max_per_class=2, n=5)
    assert [x.class_id for x in got] == [1, 2, 1, 2, 3]
    assert ec.pick(items, [[1, 2, 3]], max_per_class=1, total_s=15.0)[-1].class_id == 2


def _fake_state(person, ref_classes, held_classes, per_class=4, sr=24000):
    recs = []
    for cid in ref_classes + held_classes:
        for k in range(per_class):
            start = 100.0 * k
            c = ec.Clip(cid, person, start - 0.5, start + 10.5, start, start + 10.0, start + 0.2, start + 9.8, 30, 0.95,
                        0.0, 3.0, 0.0, 0.3, False, "synthetic")
            x = person_audio(person, 10.0, sr, seed=cid * 10 + k)
            recs.append({"clip": c, "audio": x, "q": {**audio.quality(x, sr), "snr_open_db": 30.0 + k}, "reason": ""})
    return {"person": person, "candidates": len(recs), "tiers": [ref_classes + held_classes],
            "ref_classes": ref_classes, "held_classes": held_classes, "recs": recs, "t_start": 0.0}


def test_finish_writes_heldout_from_other_classes(tmp_path):
    rows = []
    for person in ec.PEOPLE:
        st = _fake_state(person, [1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11])
        res = ec.finish_person(st, CFG, tmp_path)
        ec.write_index(res["rows"], person, tmp_path)
        rows += res["rows"]
    df = pd.read_parquet(tmp_path / "index.parquet")
    for person, g in df.groupby("person"):
        ref, held = g[g["split"] == "ref"], g[g["split"] == "heldout"]
        assert not set(ref["class_id"]) & set(held["class_id"])
        assert len(held) == CFG.heldout_n and held["class_id"].nunique() == 5
        assert ref["dur_s"].sum() >= CFG.ref_target_s and ref["class_id"].nunique() >= CFG.ref_min_classes
        assert ref.groupby("class_id").size().max() <= CFG.ref_max_per_class
    for f in df["file"]:
        x, sr = audio.read_wav(tmp_path / f)
        assert sr == CFG.out_sr and len(x) > 0


def test_export_for_pod_slims_and_refuses_masked_names(tmp_path):
    st = _fake_state("brady", [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], per_class=2)
    res = ec.finish_person(st, CFG, tmp_path)
    ec.write_index(res["rows"], "brady", tmp_path)
    info = ec.export_for_pod(tmp_path, tmp_path / "pod")
    import json

    rows = [json.loads(x) for x in (tmp_path / "pod" / "index.jsonl").read_text().splitlines()]
    assert info["clips"] == len(rows) and set(rows[0]) == set(ec.POD_COLS)
    df = pd.read_parquet(tmp_path / "index.parquet")
    df.loc[0, "text"] = "hello [name] there"
    df.to_parquet(tmp_path / "index.parquet")
    with pytest.raises(SystemExit):
        ec.export_for_pod(tmp_path, tmp_path / "pod2")


# --------------------------------------------------------------------------- audio checks


def _speechy(sr, dur, seed=0):
    return person_audio("brady", dur, sr, seed) * 2


def test_refine_edges_moves_cuts_into_silence():
    sr = 48000
    rng = np.random.default_rng(1)
    quiet = lambda s: (1e-4 * rng.standard_normal(int(s * sr))).astype(np.float32)  # noqa: E731
    x = np.concatenate([quiet(0.5), _speechy(sr, 6.0), quiet(0.5)])
    a, b = ec.refine_edges(x, sr, 0.5, 6.5, CFG)
    assert 0.25 <= a <= 0.5 and 6.5 <= b <= 6.75
    q = audio.quality(x[int(a * sr):int(b * sr)], sr)
    assert q["edge_rel_db"] <= CFG.max_edge_rel_db


def test_cut_inside_speech_is_rejected():
    sr = 48000
    t = np.arange(7 * sr) / sr
    env = np.where((t % 0.2) < 0.06, 0.18, 1.0)               # 60 ms dips to -15 dB, never silent
    x = 0.3 * env * np.sin(2 * np.pi * 200 * t)
    a, b = ec.refine_edges(x.astype(np.float32), sr, 0.3, 6.7, CFG)
    q = audio.quality(x[int(a * sr):int(b * sr)], sr)
    assert ec.audio_ok(q, CFG) == "cut inside speech"


def test_voice_check_flags_another_voice():
    sr = 24000
    xs = [person_audio("brady", 8.0, sr, seed=k) for k in range(15)] + [person_audio("watson", 8.0, sr, seed=99)]
    feats = np.stack([audio.mfcc_stats(x, sr) for x in xs])
    wins = [audio.window_stats(x, sr) for x in xs]
    cz, wz, bad = ec.voice_outliers(feats, wins, CFG)
    assert bad[-1] and bad[:-1].sum() <= 1


def test_who_check_drops_a_swapped_clip():
    sr = 24000
    states = []
    for person in ec.PEOPLE:
        recs = []
        for k in range(12):
            speaker = person if not (person == "brady" and k == 0) else "watson"     # one clip is really Watson
            x = person_audio(speaker, 6.0, sr, seed=k + (0 if person == "brady" else 40))
            c = ec.Clip(100 + k, person, 0, 7, 0.5, 6.5, 0.6, 6.4, 20, 0.95, 0, 3, 0, 0.3, False, "")
            recs.append({"clip": c, "audio": x, "q": {}, "reason": "", "feat": audio.mfcc_stats(x, sr)})
        states.append({"recs": recs})
    res = ec.who_check(states, CFG)
    assert res["dropped"] >= 1
    assert states[0]["recs"][0]["reason"] == "who-check"


def test_short_error_hides_urls():
    msg = ec.short_error(RuntimeError("failed https://cdn.example.org/a/b.mp4?Signature=abc&Key-Pair-Id=x now"))
    assert "Signature" not in msg and "example.org" not in msg and "<url>" in msg
