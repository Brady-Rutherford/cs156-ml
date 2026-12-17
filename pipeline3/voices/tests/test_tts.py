"""The pod side with a fake backend and fake check models: script handling, combiner,
labelling, resumability, and the scoring flow. No speech model is loaded."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from voices import audio, checks, pins, tts


def _script(tmp: Path, lines) -> Path:
    p = tmp / "debate.jsonl"
    p.write_text("".join(json.dumps({"speaker": s, "text": t}) + "\n" for s, t in lines))
    return p


LINES = [("watson-gpt", "Today we compare two models. Which one generalises better?"),
         ("brady", "I think the smaller one, because it overfits less on twenty classes."),
         ("prof", "Interesting. What evidence would change your mind?"),
         ("Brady-GPT", "A held-out class where the larger model wins clearly.")]


def test_read_script_normalises_speakers_and_refuses_bad_lines(tmp_path):
    rows = tts.read_script(_script(tmp_path, LINES))
    assert [r["speaker"] for r in rows] == ["watson", "brady", "watson", "brady"]
    assert [r["i"] for r in rows] == [0, 1, 2, 3]
    with pytest.raises(SystemExit):
        tts.read_script(_script(tmp_path, [("someone", "hi")]))
    with pytest.raises(SystemExit):
        tts.read_script(_script(tmp_path, [("brady", "   ")]))


def test_split_text_keeps_every_word_in_order():
    text = ("One two three. " * 20) + "A very long sentence, " + " ".join(f"w{i}" for i in range(90)) + "."
    chunks = tts.split_text(text, max_words=40)
    assert all(len(c.split()) <= 40 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_choose_refs_and_overrides(pod_root):
    index = tts.load_index(pod_root)
    refs = tts.choose_refs(pod_root, index)
    for p in tts.PEOPLE:
        r = next(x for x in index if x["clip_id"] == refs[p].clip_id)
        assert r["person"] == p and r["split"] == "ref" and tts.REF_MIN_S <= r["dur_s"] <= tts.REF_MAX_S
    other = next(x["clip_id"] for x in index if x["person"] == "brady" and x["split"] == "ref" and x["clip_id"] != refs["brady"].clip_id)
    assert tts.choose_refs(pod_root, index, {"brady": other})["brady"].clip_id == other
    held = next(x["clip_id"] for x in index if x["split"] == "heldout")
    with pytest.raises(SystemExit):
        tts.choose_refs(pod_root, index, {"brady": held})


def test_listen_items_spread_over_classes(pod_root):
    items = tts.listen_items(tts.load_index(pod_root), "watson", 5)
    assert len(items) == 5 and all(i["split"] == "heldout" and i["person"] == "watson" for i in items)
    assert len({tts.class_of(i["clip_id"]) for i in items[:3]}) == 3


def _labelled(path: Path) -> bool:
    return path.name.startswith("AIGEN_") and "AI-generated" in audio.read_info(path).get("ICMT", "")


def test_smoke_and_listen_files_are_labelled(pod_root):
    index = tts.load_index(pod_root)
    refs = tts.choose_refs(pod_root, index)
    be = tts.Fake()
    rows = tts.task_smoke(be, pod_root, refs) + tts.task_listen(be, pod_root, refs, index, n=5)
    assert len(rows) == 2 + 10
    for r in rows:
        assert r["ai_generated"] and r["label"] == audio.AI_LABEL
        assert _labelled(tts.out_dir(pod_root, "fake", r["task"]) / r["file"])
    listen = [r for r in rows if r["task"] == "listen"]
    texts = {x["clip_id"]: x["text"] for x in index}
    assert all(r["text"] == texts[r["real_clip"]] for r in listen)        # same words as the real clip
    man = tts.read_jsonl(tts.out_dir(pod_root, "fake", "listen") / "manifest.jsonl")
    assert len(man) == 10


def test_speak_orders_lines_inserts_gaps_and_marks_the_track(pod_root, tmp_path):
    index = tts.load_index(pod_root)
    refs = tts.choose_refs(pod_root, index)
    script = _script(tmp_path, LINES)
    res = tts.task_speak(tts.Fake(), pod_root, refs, script, gap_s=0.6, lufs=-20.0)
    d = tts.out_dir(pod_root, "fake", "speak") / "debate"
    lines, comb = res["lines"], res["combined"]
    assert [r["line"] for r in lines] == [0, 1, 2, 3]
    assert [r["person"] for r in lines] == ["watson", "brady", "watson", "brady"]
    spans = comb["spans"]
    for a, b in zip(spans, spans[1:]):
        assert b["start_s"] - a["end_s"] == pytest.approx(0.6, abs=1e-3)
    for r in lines:
        f = d / r["file"]
        assert _labelled(f)
        x, sr = audio.read_wav(f)
        assert audio.loudness_lufs(x, sr) == pytest.approx(-20.0, abs=0.5)
    track = d / comb["file"]
    assert _labelled(track) and comb["label"] == audio.AI_LABEL and comb["ai_generated"]
    x, sr = audio.read_wav(track)
    m = audio.tone_marker(sr)
    lead = int(0.2 * sr)
    assert np.corrcoef(x[lead:lead + len(m)], m)[0, 1] > 0.99                 # starts with the tone marker
    assert len(x) / sr == pytest.approx(spans[-1]["end_s"] + 0.4, abs=0.01)
    assert json.loads((d / "combined.json").read_text())["lines"] == 4


def test_speak_resumes_and_marker_every_line(pod_root, tmp_path):
    index = tts.load_index(pod_root)
    refs = tts.choose_refs(pod_root, index)
    script = _script(tmp_path, LINES[:2])
    first = tts.task_speak(tts.Fake(), pod_root, refs, script, marker_every_line=True)
    again = tts.task_speak(tts.Fake(), pod_root, refs, script, marker_every_line=True)
    assert all(r.get("skipped") for r in again["lines"])
    assert again["combined"]["dur_s"] == first["combined"]["dur_s"]              # the line markers were stripped
    d = tts.out_dir(pod_root, "fake", "speak") / "debate"
    assert tts.MARKER_TAG in audio.read_info(d / first["lines"][0]["file"])["ICMT"]
    forced = tts.task_speak(tts.Fake(), pod_root, refs, script, force=True)
    assert not any(r.get("skipped") for r in forced["lines"])


def test_cli_runs_end_to_end_with_the_fake_model(pod_root, tmp_path):
    assert tts.main(["smoke", "--root", str(pod_root), "--model", "fake"]) == 0
    run = json.loads((tts.out_dir(pod_root, "fake", "smoke") / "run.json").read_text())
    assert run["items"] == 2 and set(run["refs"]) == set(tts.PEOPLE)
    script = _script(tmp_path, LINES)
    assert tts.main(["speak", "--root", str(pod_root), "--model", "fake", "--script", str(script)]) == 0
    with pytest.raises(SystemExit):
        tts.main(["speak", "--root", str(pod_root), "--model", "fake"])


def test_checks_refs_and_score_with_fake_models(pod_root, tmp_path):
    index = tts.load_index(pod_root)
    refs = tts.choose_refs(pod_root, index)
    be = tts.Fake(sr=24000)
    tts.task_smoke(be, pod_root, refs)
    tts.task_listen(be, pod_root, refs, index, n=3)
    tts.task_speak(be, pod_root, refs, _script(tmp_path, LINES))
    asr = checks.FakeASR()
    rep = checks.cmd_refs(pod_root, [checks.FakeEmbed()], asr)
    assert set(rep["chosen"]) == set(tts.PEOPLE)
    cei, flo = rep["ceiling"]["fake_mfcc"], rep["floor"]["fake_mfcc"]
    assert min(cei[p]["heldout_vs_heldout"] for p in tts.PEOPLE) > flo["brady_vs_watson_heldout"]
    assert tts.choose_refs(pod_root, index)["brady"].clip_id == rep["chosen"]["brady"]["clip_id"]
    s = checks.cmd_score(pod_root, [checks.FakeEmbed()], asr, ["fake"], ["smoke", "listen", "speak"])
    table = {(r["model"], r["task"], r["person"]): r for r in s["table"]}
    assert table[("fake", "listen", "both")]["n"] == 6 and table[("fake", "speak", "both")]["n"] == 4
    assert table[("real", "heldout", "brady")]["n"] == 6
    assert "fake_mfcc.sim_same" in table[("fake", "listen", "brady")]
    assert table[("fake", "smoke", "brady")]["wer"] == 1.0                     # the fake ASR hears nothing
    scored = tts.read_jsonl(pod_root / "out" / "checks" / "scores.jsonl")
    assert not any("combined" in str(r.get("file")) or "debate_" in str(r.get("file")) for r in scored)


def test_pins_are_consistent_with_the_pod_scripts():
    run = (Path(tts.__file__).parent / "pod" / "run.sh").read_text()
    for model, spec in pins.MODELS.items():
        assert spec["env"] in pins.ENVS and re.search(rf"{model}\) echo {spec['env']}", run)
        assert len(spec["revision"]) == 40
    assert set(tts.BACKENDS) >= set(pins.MODELS)
    for e in pins.EVAL.values():
        assert len(e["revision"]) == 40
    assert "9be706f3d3de7bc1669a1c49f4a70bcac61897c9" in pins.SCORER_URL


def test_public_folder_holds_no_audio_or_class_text():
    here = Path(tts.__file__).parent
    assert not [p for p in here.rglob("*") if p.suffix.lower() in {".wav", ".mp3", ".flac", ".parquet", ".jsonl"}]
