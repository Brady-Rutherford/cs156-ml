"""Tests for build_data.py, on synthetic classes only (no class data is read).

    /Users/brady/cs156-ml/.venv/bin/python -m pytest pipeline3/watson/tests -q
"""

import json
import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_data as bd  # noqa: E402

VOCAB = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho "
         "sigma tau upsilon phi chi psi omega").split()


def sentence(rng, n):
    return " ".join(rng.choice(VOCAB) for _ in range(n)).capitalize() + rng.choice(".?!")


def text(rng, words, sentence_len=(6, 20)):
    out, n = [], 0
    while n < words:
        k = min(rng.randint(*sentence_len), words - n)
        out.append(sentence(rng, k))
        n += k
    return " ".join(out)


def synthetic_lines(seed=0, n=60):
    """Utterances in time order: professor, students, Brady; some professor turns are long."""
    rng = random.Random(seed)
    t, lines = 0.0, []
    for i in range(n):
        role = rng.choice(["professor", "professor", "student", "student", "me"])
        words = rng.choice([3, 12, 40, 90]) if role != "professor" else rng.choice([5, 30, 120, 320, 700])
        dur = words * 0.4
        txt = text(rng, words)
        lines.append({"start": round(t, 2), "end": round(t + dur, 2), "text": txt, "text_clean": txt,
                      "speaker_role": "student" if role == "me" else role, "is_me": role == "me",
                      "speaker_id": f"s{rng.randint(1, 4)}" if role == "student" else ("me" if role == "me" else "p")})
        t += dur + rng.choice([0.0, 0.3, 1.0])
    return lines


TIMELINE = [{"t": 0.0, "title": "Opening", "section": None, "end": 50.0},
            {"t": 50.0, "title": "Check-in", "section": None, "end": 120.0},
            {"t": 120.0, "title": "Main activity", "section": None, "end": None}]


def head_fn(segment):
    return f"{bd.TAG_WATSON}\n{bd.KIND} in Course - Title" + (f"\nActivity: {segment}" if segment else "")


def build(seed=0, drop_intro=True):
    turns = bd.merge_turns(synthetic_lines(seed), lambda s: s, TIMELINE)
    rows, counts = bd.class_rows(turns, head_fn, lambda at: "Readings and pre-class instructions: x y z",
                                 intro=re.compile(r"intro|check.?in", re.I), drop_intro=drop_intro)
    return turns, rows, counts


# ----------------------------------------------------------------------------- pieces


def test_split_turn_short_is_one_piece():
    rng = random.Random(1)
    t = text(rng, 250)
    assert bd.split_turn(t) == [t.split()]


@pytest.mark.parametrize("words", [251, 400, 777, 1500])
def test_split_turn_pieces_cover_the_turn_in_order(words):
    rng = random.Random(words)
    t = text(rng, words)
    pieces = bd.split_turn(t)
    assert [w for p in pieces for w in p] == t.split()
    assert all(len(p) <= bd.MAX_TARGET_WORDS for p in pieces)
    # sentence ends rarely fall exactly on 250, so at most one piece more than the minimum
    assert -(-words // bd.MAX_TARGET_WORDS) <= len(pieces) <= -(-words // bd.MAX_TARGET_WORDS) + 1
    assert all(p[-1][-1] in ".?!" for p in pieces)        # cut at sentence ends


def test_split_turn_cuts_a_sentence_only_when_it_must():
    t = " ".join(["word"] * 600) + "."
    pieces = bd.split_turn(t)
    assert all(len(p) <= bd.MAX_TARGET_WORDS for p in pieces)
    assert sum(map(len, pieces)) == 600


# ----------------------------------------------------------------------------- attribution


def asr_and_lines():
    """Four clusters labelled professor or nobody: 0 is the professor's own voice; 1 is fully
    covered by Brady's voice events, 2 by a student's, 3 is 30% covered (doubtful)."""
    words, lines, t = [], [], 0.0
    plan = [(0, "professor"), (1, "professor"), (0, "professor"), (2, None), (3, "professor"), (0, "professor")]
    events = []
    for cluster, role in plan:
        start = t
        toks = []
        for _ in range(20):
            words.append({"start": t, "end": t + 0.4, "cluster": cluster, "filler": False})
            toks.append(VOCAB[len(toks) % len(VOCAB)])
            t += 0.5
        lines.append({"start": start, "end": t - 0.1, "text": " ".join(toks), "text_clean": " ".join(toks),
                      "speaker_role": role, "is_me": False, "speaker_id": "p" if role else None})
        if cluster == 1:
            events.append(("me", start, t))
        elif cluster == 2:
            events.append(("s_x", start, t))
        elif cluster == 3:
            events.append(("s_y", start, start + 0.3 * (t - start)))
    # students' own (correctly labelled) speech, inside their events, for the clock check
    for _ in range(12):
        start = t
        toks = []
        for _ in range(20):
            words.append({"start": t, "end": t + 0.4, "cluster": 9, "filler": False})
            toks.append("omega")
            t += 0.5
        lines.append({"start": start, "end": t - 0.1, "text": " ".join(toks), "text_clean": " ".join(toks),
                      "speaker_role": "student", "is_me": False, "speaker_id": "s_z"})
        events.append(("s_z", start, t))
    return lines, words, events


def test_relabel_moves_covered_clusters_and_marks_doubtful_ones():
    lines, words, events = asr_and_lines()
    out, counts = bd.relabel(lines, words, events)
    roles = [(u["speaker_role"], u["is_me"], u["speaker_id"], u["_doubt"]) for u in out[:6]]
    assert roles[0] == ("professor", False, "p", 0)
    assert roles[1] == ("student", True, "me", 0)          # Brady's speech, labelled professor
    assert roles[2] == ("professor", False, "p", 0)
    assert roles[3] == ("student", False, "s_x", 0)        # unattributed -> the student
    assert roles[4] == ("professor", False, "p", 20)       # partly covered: doubtful, not moved
    assert counts["professor_to_brady_words"] == 20 and counts["none_to_student_words"] == 20
    assert counts["doubtful_professor_words"] == 20 and not counts["relabel_unavailable"]


def test_relabel_splits_an_utterance_spanning_two_clusters():
    lines, words, events = asr_and_lines()
    # merge the first two utterances (clusters 0 and 1, both labelled professor) into one
    a, b = lines[0], lines[1]
    lines = [dict(a, end=b["end"], text=a["text"] + " " + b["text"], text_clean=a["text_clean"] + " " + b["text_clean"])] + lines[2:]
    out, counts = bd.relabel(lines, words, events)
    assert counts["utterances_split"] == 2
    assert [(u["speaker_role"], u["is_me"]) for u in out[:2]] == [("professor", False), ("student", True)]
    assert out[1]["start"] == words[20]["start"]


def test_relabel_does_nothing_without_a_trustworthy_clock():
    lines, words, events = asr_and_lines()
    shifted = [(p, s + 500, e + 500) for p, s, e in events]  # events nowhere near the words
    out, counts = bd.relabel(lines, words, shifted)
    assert counts["relabel_unavailable"] == 1
    assert [u["speaker_role"] for u in out] == [u["speaker_role"] for u in lines]


def test_relabel_keeps_text_clean_without_fillers():
    u = {"text": "so um we go", "text_clean": "so we go"}
    w = [{"filler": False}, {"filler": True}, {"filler": False}, {"filler": False}]
    assert bd.clean_tokens(u, w) == ["so", None, "we", "go"]


# ----------------------------------------------------------------------------- rows and leakage


def test_rows_have_the_brady_gpt_prompt_shape():
    turns, rows, _ = build()
    assert rows
    for r in rows:
        lines = r["prompt"].split("\n")
        assert lines[0] == bd.TAG_WATSON
        assert r["prompt"].endswith("\n\n" + bd.ASK) or r["prompt"].endswith(bd.ASK)
        assert "Readings and pre-class instructions:" in r["prompt"]
        window = r["prompt"].rsplit("\n\n" + bd.ASK, 1)[0].split("\n\n")[-1]
        if r["window_lines"]:
            assert sum(len(l.split(": ", 1)[1].split()) for l in window.split("\n")) <= bd.WINDOW_WORDS
        assert bd.MIN_TURN_WORDS <= len(r["completion"].split()) <= bd.MAX_TARGET_WORDS


def test_no_leakage_on_synthetic_classes():
    for seed in range(5):
        _, rows, _ = build(seed)
        leak = bd.leakage(rows)
        assert leak["context_not_earlier"] == 0
        assert leak["prompt_contains_target"] == 0
        assert leak["history_contains_target"] == 0
        for r in rows:
            assert r["ctx_last_start_s"] is None or r["ctx_last_start_s"] < r["start_s"]


def test_history_plus_window_is_the_whole_class_so_far():
    turns, rows, _ = build(3)
    for r in rows:
        if r["piece"][0] > 1:
            continue
        i = next(i for i, t in enumerate(turns) if t["who"] == bd.PROFESSOR and abs(t["start"] - r["start_s"]) < 1e-9)
        so_far = " ".join(w for t in turns[:i] for w in t["text"].split())
        window = r["prompt"].rsplit("\n\n" + bd.ASK, 1)[0].split("\n\n")[-1] if r["window_lines"] else ""
        hist = [l.split(": ", 1)[1] for l in r["history"].split("\n") if l and not l.startswith("[")]
        win = [l.split(": ", 1)[1] for l in window.split("\n") if l]
        assert " ".join(hist + win) == so_far


def test_later_pieces_carry_the_earlier_part_of_the_turn():
    turns, rows, counts = build(0)
    later = [r for r in rows if r["piece"][0] > 1]
    assert later and counts["turns_split"] > 0
    for r in later:
        assert r["same_turn_context"]
        last_line = r["prompt"].rsplit("\n\n" + bd.ASK, 1)[0].split("\n")[-1]
        assert last_line.startswith(bd.PROFESSOR + ": ")


def test_intro_segment_targets_are_dropped_by_default():
    _, kept, counts = build(2, drop_intro=True)
    _, all_rows, _ = build(2, drop_intro=False)
    assert counts["dropped_intro_segment"] == counts["intro_segment_turns"]
    assert len(all_rows) >= len(kept)
    assert not any("Activity: Check-in" in r["prompt"] for r in kept)


def test_leakage_catches_planted_faults():
    _, rows, _ = build(1)
    r = dict(rows[0])
    late = dict(r, ctx_last_start_s=r["start_s"] + 1)
    copied = dict(r, prompt=r["prompt"] + "\n" + r["completion"])
    leak = bd.leakage([late, copied])
    assert leak["context_not_earlier"] == 1 and leak["prompt_contains_target"] == 1


# ----------------------------------------------------------------------------- split


def classes():
    out = []
    for i in range(30):
        course = "A" if i % 3 else "B"
        out.append({"class_id": 1000 + i, "course": course, "date": f"2026-{9 + i // 10:02d}-{1 + i % 10:02d}",
                    "pool": i < 26})
    return out


def test_split_is_disjoint_and_holds_out_unseen_classes():
    cl = classes()
    seen = {1000, 1001, 1002, 1003, 1004, 1005, 1006}
    p1 = {1007: "validation", 1008: "test", 1009: "test"}
    s = bd.assign_splits(cl, seen, p1)
    by = {k: {c for c, (sp, _) in s.items() if sp == k} for k in bd.SPLITS}
    assert set(s) == {c["class_id"] for c in cl}
    assert not (by["train"] & by["val"]) and not (by["train"] & by["test"]) and not (by["val"] & by["test"])
    assert len(by["test"]) == bd.TEST_CLASSES and bd.VAL_CLASSES <= len(by["val"]) <= bd.VAL_CLASSES + 1
    assert not (seen & (by["test"] | by["val"]))
    assert {1007, 1008, 1009} <= by["test"]
    assert {c["course"] for c in cl if c["class_id"] in by["test"]} == {"A", "B"}
    assert {c["course"] for c in cl if c["class_id"] in by["val"]} == {"A", "B"}
    assert all(s[c["class_id"]][0] == "train" for c in cl if not c["pool"])


def test_classes_arriving_later_never_move_placed_ones():
    cl = classes()
    seen, p1 = {1000, 1001}, {1010: "test"}
    before = bd.assign_splits([c for c in cl if c["pool"]], seen, p1)
    after = bd.assign_splits(cl + [{"class_id": 2000, "course": "A", "date": "2026-12-31", "pool": False}], seen, p1)
    assert all(after[c] == before[c] for c in before)
    assert after[2000][0] == "train"


# ----------------------------------------------------------------------------- written files


def write_fake(out, rows_by_split, split_of):
    import csv

    for s, rows in rows_by_split.items():
        bd.common.write_jsonl(out / f"sft/{s}.jsonl", rows)
        bd.common.write_jsonl(out / f"context/{s}.jsonl", [{"id": bd.prompt_key(r["prompt"]), "class_id": r["class_id"],
                                                             "history": "Student 1: earlier words"} for r in rows])
    with open(out / "split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "course", "date", "split", "seen_by_brady_gpt", "reason"])
        for cid, s in split_of.items():
            w.writerow([cid, "A", "2026-01-01", s, False, "synthetic"])


def fake_row(cid, n):
    return {"prompt": [{"role": "user", "content": f"{bd.TAG_WATSON}\nheader\n\nStudent 1: q{n}?\n\n{bd.ASK}"}],
            "completion": [{"role": "assistant", "content": f"answer number {n} here"}],
            "source": bd.SOURCE, "speaker": bd.SPEAKER, "class_id": cid}


def test_check_outputs_passes_clean_files_and_flags_a_shared_class(tmp_path):
    rows = {"train": [fake_row(1, 1), fake_row(1, 2)], "val": [fake_row(2, 3)], "test": [fake_row(3, 4)]}
    write_fake(tmp_path, rows, {1: "train", 2: "val", 3: "test"})
    assert not any(bd.check_outputs(tmp_path).values())
    rows["test"].append(fake_row(1, 5))  # a train class leaks into test
    write_fake(tmp_path, rows, {1: "train", 2: "val", 3: "test"})
    res = bd.check_outputs(tmp_path)
    assert res["classes_in_test_and_train"] == 1 and res["wrong_split"] == 1


def test_rows_load_with_brady_gpt_sft_rows(tmp_path):
    """common.sft_rows (Brady-GPT's loader) reads the files; variant A repeats train rows 3x, which
    is why the training side needs a variant of its own (see README)."""
    rows = {"train": [fake_row(1, 1)], "val": [fake_row(2, 2)], "test": [fake_row(3, 3)]}
    write_fake(tmp_path, rows, {1: "train", 2: "val", 3: "test"})
    got = bd.common.sft_rows("A", "val", tmp_path)
    assert [r["completion"] for r in got] == [rows["val"][0]["completion"]]
    assert json.loads(json.dumps(got[0]))["source"] == "class_turn"
