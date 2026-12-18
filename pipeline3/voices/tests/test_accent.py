"""The accent check with a fake, formant-based accent model: a planted accent drift must show up
in the retention number, and an instrument that cannot separate the real speakers must say so."""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import VOICES, person_audio, synth_voice

from voices import audio, checks, tts

SR = 16000


def drifted_brady(dur: float, seed: int) -> np.ndarray:
    """Brady's pitch with Watson's formants: same 'voice' height, the other 'accent'."""
    return synth_voice(VOICES["brady"][0], VOICES["watson"][1], dur, 24000, seed)


def _write_gen(root, tag, task, person, xs):
    d = tts.out_dir(root, tag, task)
    rows = []
    for k, x in enumerate(xs):
        name = f"AIGEN_{task}_{person}_{k}.wav"
        audio.write_wav(d / name, x, 24000, audio.ai_info("test"))
        rows.append({"model": tag, "task": task, "person": person, "file": name, "text": "t", "item": f"i{k}"})
    tts.write_jsonl(d / "manifest.jsonl", rows)


def test_fake_instrument_separates_the_synthetic_speakers(pod_root):
    rep = checks.cmd_accent(pod_root, checks.FakeAccent())
    assert rep["real"]["brady"]["top"] == "african" and rep["real"]["watson"]["top"] == "us"
    sep = rep["separation"]
    assert sep["auc"] == 1.0 and sep["sign_acc"] == 1.0 and sep["verdict"].startswith("separates")
    assert "warning" not in rep["real"]["brady"]


def test_retention_detects_a_planted_accent_drift(pod_root):
    _write_gen(pod_root, "fake@ok", "accent", "brady", [person_audio("brady", 6.0, 24000, 300 + k) for k in range(4)])
    _write_gen(pod_root, "fake@drift", "accent", "brady", [drifted_brady(6.0, 400 + k) for k in range(4)])
    rep = checks.cmd_accent(pod_root, checks.FakeAccent())
    g = {(r["tag"], r["task"]): r for r in rep["generated"] if r["person"] == "brady"}
    ok, drift = g[("fake@ok", "accent")], g[("fake@drift", "accent")]
    assert ok["retention_ratio"] > 0.8 and drift["retention_ratio"] < 0.3
    assert drift["us_drift"] > 0.5 and abs(ok["us_drift"]) < 0.2
    assert drift["js_matched"] > ok["js_matched"] + 0.2 and ok["condition"] == "classroom"
    assert ok["emb_margin"] > drift["emb_margin"]
    assert ok["nn_same"] == 1.0 and drift["nn_same"] < 0.5
    assert rep["real"]["brady"]["nn_same_heldout"] == 1.0


class Constant:
    """An instrument that answers the same for everything."""
    name = "constant"
    labels = ("african", "indian", "us", "england")
    groups = checks.FakeAccent.groups

    def __call__(self, x16):
        return np.array([0.1, 0.2, 0.6, 0.1]), np.ones(4) / 2


class CallsBradyIndian(checks.FakeAccent):
    labels = ("indian", "african", "us", "england")         # the same logits, relabelled


def test_an_instrument_that_cannot_separate_says_so(pod_root):
    rep = checks.cmd_accent(pod_root, Constant())
    assert rep["separation"]["verdict"].startswith("unreliable")
    rep = checks.cmd_accent(pod_root, CallsBradyIndian())
    assert rep["real"]["brady"]["top"] == "indian" and "cannot judge" in rep["real"]["brady"]["warning"]


def test_clean_recordings_are_a_separate_real_group(pod_root):
    d = pod_root / "data" / "clips" / "extra" / "brady"
    rows = []
    for k in range(3):
        cid = f"bradyclean_room_{k:08d}"
        audio.write_wav(d / f"{cid}.wav", person_audio("brady", 9.0, 24000, 500 + k), 24000)
        rows.append({"clip_id": cid, "person": "brady", "split": "extra", "source": "extra_ref",
                     "file": f"extra/brady/{cid}.wav", "dur_s": 9.0, "text": "a clean sentence", "snr_open_db": 40.0})
    tts.write_jsonl(pod_root / "data" / "clips" / "extra_index.jsonl", rows)
    rep = checks.cmd_accent(pod_root, checks.FakeAccent())
    clean = rep["real"]["brady"]["clean"]
    assert clean["n"] == 3 and clean["top"] == "african" and clean["js_to_classroom"] < 0.1
    assert rep["real"]["brady"]["n"] == 10                 # classroom clips only in the baseline
    refs = json.loads((pod_root / "out" / "checks" / "accent_refs.json").read_text())
    assert set(refs["brady"]["score_by_extra"]) == {r["clip_id"] for r in rows}
    # clones made from the clean recording are compared with the clean real profile
    d2 = tts.out_dir(pod_root, "fake@clean", "accent")
    audio.write_wav(d2 / "AIGEN_a.wav", person_audio("brady", 6.0, 24000, 600), 24000, audio.ai_info("t"))
    tts.write_jsonl(d2 / "manifest.jsonl", [{"model": "fake@clean", "task": "accent", "person": "brady",
                                            "file": "AIGEN_a.wav", "ref_clips": [rows[0]["clip_id"]]}])
    rep = checks.cmd_accent(pod_root, checks.FakeAccent())
    g = next(x for x in rep["generated"] if x["tag"] == "fake@clean" and x["task"] == "accent")
    assert g["condition"] == "clean"


def test_accent_refs_pick_the_strongest_clip(pod_root):
    checks.cmd_accent(pod_root, checks.FakeAccent())
    refs = json.loads((pod_root / "out" / "checks" / "accent_refs.json").read_text())
    for p in tts.PEOPLE:
        sc = refs[p]["score_by_clip"]
        assert refs[p]["score"] == max(sc.values()) and all(v <= 1.0 for v in sc.values())


def test_transcribe_extra_fills_the_text(pod_root):
    d = pod_root / "data" / "clips" / "extra" / "brady"
    audio.write_wav(d / "bradyclean_x_00000000.wav", person_audio("brady", 9.0, 24000, 1), 24000)
    tts.write_jsonl(pod_root / "data" / "clips" / "extra_index.jsonl",
                    [{"clip_id": "bradyclean_x_00000000", "person": "brady", "split": "extra",
                      "file": "extra/brady/bradyclean_x_00000000.wav", "dur_s": 9.0, "text": ""}])
    n16 = int(9.0 * 16000)
    res = checks.cmd_transcribe_extra(pod_root, checks.FakeASR({n16: "hello there"}))
    assert res["clips"] == 1
    assert tts.read_jsonl(pod_root / "data" / "clips" / "extra_index.jsonl")[0]["text"] == "hello there"


def test_accent_cli_with_the_fake_instrument(pod_root):
    assert checks.main(["accent", "--root", str(pod_root), "--fake"]) == 0
    assert (pod_root / "out" / "checks" / "accent_summary.json").exists()
