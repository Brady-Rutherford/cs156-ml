"""The final debate step with fake voices and fake checks: normalisation, takes, scores, the pick,
overrides, the no-passing-take exit, and the output files the video code reads."""

from __future__ import annotations

import csv
import json
import shutil

import numpy as np
import pytest
from test_variants_ft import _heyman

from voices import audio, checks, debate, tts

SCRIPT = [
    {"speaker": "watson", "text": "Hey man, what do you think happens to the validation loss?", "turn": 0, "segment": 0,
     "segment_title": "t", "forced_prefix": "Hey man,"},
    {"speaker": "brady", "text": "i think it goes up... because it fits the the noise, right?", "turn": 1, "segment": 0,
     "segment_title": "t", "forced_prefix": ""},
    {"speaker": "watson", "text": "Right. So when do you stop... without the test set?", "turn": 2, "segment": 0,
     "segment_title": "t", "forced_prefix": ""},
    {"speaker": "brady", "text": "Keep whole classes for validation and stop when its loss turns up.", "turn": 3,
     "segment": 0, "segment_title": "t", "forced_prefix": ""},
]


@pytest.mark.parametrize("text,prefix,want", [
    ("hey man. What do you think", "", "Hey man, what do you think."),
    ("what's the gradient here", "Hey man,", "Hey man, what's the gradient here."),
    ("i think it goes up... because the the noise", "", "I think it goes up, because the noise."),
    ("very very good... ", "", "Very very good."),
    ("so so I I said [name] was right?", "", "So I said was right?"),
])
def test_spoken_text(text, prefix, want):
    assert debate.spoken_text(text, prefix)[0] == want


def test_specs_and_refusal():
    assert debate.parse_spec("ft:r1:557:default,accent+long")["refs"] == ["default", "accent+long"]
    assert debate.parse_spec("voxcpm2@heyman") == {"kind": "zero", "model": "voxcpm2", "refs": ["heyman"]}
    with pytest.raises(SystemExit):
        debate.parse_spec("ft:r1:704:default,accent+long", "brady")
    assert debate.parse_spec("ft:r1:704:accent+long")["step"] == 704
    assert debate.parse_spec("ft:r1:704:default", "watson")["step"] == 704        # Brady's refusal only
    assert debate.seeds_per_ref(debate.parse_spec("ft:r1:557:default,accent+long"), None) == 2
    assert debate.seeds_per_ref(debate.parse_spec("ft:r2:650:accent+long"), None) == 4


def _setup(root):
    _heyman(root)
    checks.cmd_accent(root, checks.FakeAccent())                      # accent_refs.json for accent+long
    script = root / "data" / "scripts" / "debate_test.jsonl"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("".join(json.dumps(r) + "\n" for r in SCRIPT))
    return script


def _run(root, script, asr=None, override=""):
    specs = {"brady": debate.DEFAULT_SPEC["brady"], "watson": debate.DEFAULT_SPEC["watson"]}
    debate.cmd_takes(root, script, specs, debate.DEFAULT_SEEDS, fake=True)
    debate.cmd_score(root, script, [checks.FakeEmbed()], asr or debate.PerfectASR(root, script))
    debate.cmd_accent(root, script, checks.FakeAccent())
    return debate.cmd_pick(root, script, debate.parse_overrides(override))


def test_debate_end_to_end(pod_root):
    script = _setup(pod_root)
    assert _run(pod_root, script) == 0
    d = debate.speak_dir(pod_root, script)
    takes = tts.read_jsonl(d / "takes.jsonl")
    assert len(takes) == 2 * 4 + 2 * 4                                # 4 takes per line and voice
    assert {t["ref"] for t in takes if t["speaker"] == "brady"} == {"accent+long"}
    assert all(t["spec"] == debate.DEFAULT_SPEC[t["speaker"]] for t in takes)
    assert {t["ref"] for t in takes if t["speaker"] == "watson"} == {"heyman"}
    dur = json.loads((d / "durations.json").read_text())
    assert sorted(dur) == ["0", "1", "2", "3"]
    man = tts.read_jsonl(d / "manifest.jsonl")
    assert [m["line"] for m in man] == [0, 1, 2, 3] and all(m["ai_generated"] for m in man)
    assert man[0]["text_spoken"].startswith("Hey man, what")
    for m in man:
        f = d / f"AIGEN_line_{m['line']:03d}_{m['speaker']}.wav"
        x, sr = audio.read_wav(f)
        assert "AI-generated" in audio.read_info(f)["ICMT"]
        assert audio.loudness_lufs(x, sr) == pytest.approx(debate.LUFS, abs=0.5)
        assert dur[str(m["line"])] == pytest.approx(len(x) / sr, abs=1e-3)
    rows = list(csv.DictReader(open(d / "picks.csv")))
    assert len(rows) == len(takes) and sum(r["chosen"] == "True" for r in rows) == 4
    assert (d / f"AIGEN_debate_{script.stem}.wav").exists()


def test_no_passing_take_and_override(pod_root):
    script = _setup(pod_root)

    class Deaf:
        name, normalise = "deaf", None

        def __call__(self, x16):
            return ""

    assert _run(pod_root, script, asr=Deaf()) == debate.EXIT_NEEDS
    d = debate.speak_dir(pod_root, script)
    assert json.loads((d / "needs.json").read_text())["lines"] == [0, 1, 2, 3]
    assert not (d / "durations.json").exists()
    shutil.rmtree(d)
    assert _run(pod_root, script, override="1=take3") == 0
    man = {m["line"]: m for m in tts.read_jsonl(d / "manifest.jsonl")}
    assert man[1]["take"] == "take3" and man[1]["chosen_by"] == "override"


def test_breath_rules():
    real = {"voiced_p5": 0.67, "hnr_p5": 4.5, "hnr_med": 6.1, "uv_run_p95": 0.25, "head_p5": 0.6}
    ok = {"unvoiced_run_max_s": 0.2, "whisper_share": 0.0, "voiced_share": 0.78, "hnr_db": 6.5, "voiced_share_head": 0.8}
    assert debate.breath_reasons(ok, real, -10.0, -11.0, True) == []
    assert "whispered stretch" in debate.breath_reasons({**ok, "unvoiced_run_max_s": 0.5}, real, -10, -11, False)
    assert "breathy (quiet, low HNR)" in debate.breath_reasons({**ok, "hnr_db": 5.5}, real, -10.3, -15.5, False)
    assert "breathy opening" in debate.breath_reasons({**ok, "voiced_share_head": 0.4}, real, -10, -10, True)


def test_voicing_separates_voiced_from_noise():
    sr = 16000
    t = np.arange(3 * sr) / sr
    env = np.clip(np.sin(2 * np.pi * 1 * t), 0, None) ** 0.5                  # 0.5 s syllables with gaps
    voiced = 0.2 * np.sign(np.sin(2 * np.pi * 120 * t)) * env
    noise = 0.2 * np.random.default_rng(0).standard_normal(3 * sr) * env
    v, n = audio.voicing(voiced.astype(np.float32), sr), audio.voicing(noise.astype(np.float32), sr)
    assert v["voiced_share"] > 0.9 and n["voiced_share"] < 0.2
    assert (np.isnan(n["hnr_db"]) or v["hnr_db"] > n["hnr_db"] + 5) and v["hnr_db"] > 10
    assert n["unvoiced_run_max_s"] > 0.3 and n["whisper_share"] > 0.5 and v["whisper_share"] == 0


def test_two_references_split_the_takes(pod_root):
    script = _setup(pod_root)
    debate.cmd_takes(pod_root, script, {"brady": "ft:r1:557:default,accent+long", "watson": "voxcpm2@heyman"},
                     debate.DEFAULT_SEEDS, fake=True)
    takes = tts.read_jsonl(debate.speak_dir(pod_root, script) / "takes.jsonl")
    b = [t for t in takes if t["speaker"] == "brady"]
    assert len(b) == 2 * 4 and {t["ref"] for t in b} == {"default", "accent+long"}


def test_revoice_one_line_then_merge_on_the_mac(pod_root):
    script = _setup(pod_root)
    assert _run(pod_root, script) == 0
    d = debate.speak_dir(pod_root, script)
    before = {m["line"]: m for m in tts.read_jsonl(d / "manifest.jsonl")}
    x0, _ = audio.read_wav(d / before[0]["file"])
    rows = [json.loads(x) for x in script.read_text().splitlines()]
    rows[2]["text"] = "Right. So when would you stop training, without the test set?"      # line 2 edited
    script.write_text("".join(json.dumps(r) + "\n" for r in rows))
    rv = {2}
    debate.cmd_takes(pod_root, script, debate.DEFAULT_SPEC, debate.DEFAULT_SEEDS, lines=rv, fake=True, revoice=True)
    debate.cmd_score(pod_root, script, [checks.FakeEmbed()], debate.PerfectASR(pod_root, script, True), True)
    assert debate.cmd_pick(pod_root, script, {}, revoice=rv) == 0
    r = debate.speak_dir(pod_root, script, True)
    assert [m["line"] for m in tts.read_jsonl(r / "manifest.jsonl")] == [2]
    assert not (r / f"AIGEN_debate_{script.stem}.wav").exists()
    assert {t["line"] for t in tts.read_jsonl(r / "takes.jsonl")} == {2}
    res = debate.merge(pod_root, script.stem)
    after = {m["line"]: m for m in tts.read_jsonl(d / "manifest.jsonl")}
    assert res["merged_lines"] == [2] and after[2]["text"].startswith("Right. So when would you stop")
    assert after[0] == before[0] and np.array_equal(audio.read_wav(d / after[0]["file"])[0], x0)
    comb = json.loads((d / "combined.json").read_text())
    assert [sp["line"] for sp in comb["spans"]] == [0, 1, 2, 3]
    assert (d / res["replaced_kept_in"] / f"AIGEN_line_002_watson.wav").exists()
    dur = json.loads((d / "durations.json").read_text())
    assert dur["2"] == after[2]["dur_s"]
    # an edited line voiced again in place: the old takes go, only new ones are made
    rows[2]["text"] = "Right. So when do you stop?"
    script.write_text("".join(json.dumps(r) + "\n" for r in rows))
    res = debate.cmd_takes(pod_root, script, debate.DEFAULT_SPEC, debate.DEFAULT_SEEDS, lines=rv, fake=True, revoice=True)
    assert res["stale_takes_removed"] == 4 and res["takes_made"] == 4


def test_pick_without_accent_scores(pod_root):
    script = _setup(pod_root)
    debate.cmd_takes(pod_root, script, debate.DEFAULT_SPEC, debate.DEFAULT_SEEDS, fake=True)
    debate.cmd_score(pod_root, script, [checks.FakeEmbed()], debate.PerfectASR(pod_root, script))
    assert debate.cmd_pick(pod_root, script, {}) == debate.EXIT_NEEDS          # Brady needs accent scores ...
    assert debate.cmd_pick(pod_root, script, {}, need_accent=False) == 0       # ... unless told there are none
