"""End-to-end tests on a tiny world: the training wrapper, the scorer, the sampler and the analysis,
each run as on Modal (python -m watson.<job>) on CPU, with Brady-GPT's real scripts and a tiny
random OLMo 3. Invented rows only; no network, no GPU. About a minute each.

    /Users/brady/ai_lab/experiments/brady-gpt/.venv/bin/python watson/tests/run.py e2e     # from pipeline3/
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import BRADY_GPT, need_brady_gpt, run, skip, tiny_world  # noqa: E402

from watson import analyze, wglib  # noqa: E402

COMMON = ["--code", BRADY_GPT]


def _need_training_stack():
    need_brady_gpt()
    try:
        import importlib.util

        for m in ("peft", "trl", "torch", "transformers"):
            if importlib.util.find_spec(m) is None:
                skip(f"no {m} in this environment: use Brady-GPT's .venv")
    except ImportError:
        skip("no training stack")


def _adapter(path):
    from safetensors.numpy import load_file

    return load_file(str(Path(path) / "adapter_model.safetensors"))


def _same(a, b):
    import numpy as np

    return set(a) == set(b) and max(float(np.abs(a[k].astype("float32") - b[k].astype("float32")).max()) for k in a) == 0.0


def test_training_wrapper_end_to_end(tmp_path):
    """Interrupted SFT resumes to the same weights as an uninterrupted run; SPIN answers, both
    checks, DPO (also interrupted and resumed exactly), merge; the recipe check reads the saved
    arguments. Every step marks itself done and is skipped on a rerun."""
    _need_training_stack()
    R = tiny_world(tmp_path)
    train = ["watson.wgtrain", "--root", R, "--base", R / "base", *COMMON, "--batch", "2", "--gen-batch", "8",
             "--sft-args", "--effective-batch 8", "--dpo-max-steps", "2"]
    code, out = run(*train, "--run", "w", "--steps", "sft", "--stop-after-steps", "3", expect=3)
    assert "stopped after 3 steps" in out
    sft = R / "runs/w/sft"
    assert (sft / "checkpoint-3").is_dir() and not (R / "runs/w/done/sft.json").exists()

    run(*train, "--run", "w", "--steps", "sft,spin,check_sft,dpo,merge,check_dpo")
    s = json.loads((R / "runs/w/summary.json").read_text())
    assert s["status"] == "finished" and s["sft"]["resumed_from"] == ["checkpoint-3"]
    assert s["sft"]["steps"] == 9 and s["sft"]["steps_this_call"] == 6          # 24 rows x 3 / 8 per step
    assert not list(sft.glob("checkpoint-*"))                                   # pruned once marked done
    spin = wglib.read_jsonl(R / "runs/w/spin/train.jsonl")
    assert len(spin) == 24 and all(len(r["samples"]) == 1 and len(r["finished"]) == 1 for r in spin)
    assert {"id", "class_id", "source", "prompt", "real", "samples", "finished"} <= set(spin[0])
    assert s["check_sft"]["memorization"] in ("PASS", "FAIL") and s["check_dpo"]["drift"] in ("PASS", "FAIL")
    assert s["dpo"]["pairs"] and s["dpo"]["steps"] == 2
    assert (R / "runs/w/merged/config.json").exists() and list((R / "runs/w/merged").glob("*.safetensors"))

    code, out = run(*train, "--run", "w", "--steps", "sft,spin,dpo")                # everything done: skipped
    assert out.count("done earlier, skipped") == 3

    run(*train, "--run", "ref", "--steps", "sft")                                # the same SFT, uninterrupted
    assert _same(_adapter(sft), _adapter(R / "runs/ref/sft"))

    # DPO interrupted after one step, then resumed: the same adapter as the uninterrupted DPO above
    w2 = R / "runs/w2"
    for part in ("sft", "spin"):
        shutil.copytree(R / "runs/w" / part, w2 / part)
    (w2 / "done").mkdir(parents=True)
    for step in ("sft", "spin"):
        shutil.copy(R / "runs/w/done" / f"{step}.json", w2 / "done" / f"{step}.json")
    run(*train, "--run", "w2", "--steps", "dpo", "--stop-after-steps", "1", expect=3)
    assert (w2 / "dpo/checkpoint-1").is_dir()
    run(*train, "--run", "w2", "--steps", "dpo")
    assert json.loads((w2 / "summary.json").read_text())["dpo"]["resumed_from"] == ["checkpoint-1"]
    assert _same(_adapter(R / "runs/w/dpo"), _adapter(w2 / "dpo"))

    # recipe: Watson's saved arguments against a copy of themselves standing in for Brady-GPT's
    for mine, theirs in (("sft", "sft-B"), ("dpo", "dpobest-B")):
        for f in ("training_args.bin", "adapter_config.json"):
            shutil.copy(R / "runs/w" / mine / f, R / "adapters" / theirs / f)
    run(*train, "--run", "w", "--steps", "recipe")
    rec = json.loads((R / "runs/w/done/recipe.json").read_text())
    assert set(rec) >= {"sft_arguments", "sft_lora", "dpo_arguments", "dpo_lora"}
    assert not any(rec[k] for k in ("sft_arguments", "sft_lora", "dpo_arguments", "dpo_lora"))


def test_scorer_sampler_and_analysis_end_to_end(tmp_path):
    """Five models score the same token sequences; the Pipeline 2 check passes on matching numbers and
    stops the job on different ones; the sampler writes own and swapped answers, stops at a time limit
    and continues to the same answers; analyze.py reads it all."""
    _need_training_stack()
    import pandas as pd

    R = tiny_world(tmp_path)
    base = ["--root", R, "--base", R / "base", *COMMON]
    run("watson.wgscore", *base, "--run", "fixed", "--models", "brady_b,base,watson,brady_a,watson_sft", "--any-tokenizer")
    df = pd.read_parquet(R / "out/fixed/scores.parquet")
    aw = df[df["variant"] == "as_written"]
    assert len(aw) == 5 * 30 and len(df) == 5 * 30 + 4 * 15                      # cross cells under the own tag
    assert aw.groupby(["set", "row"])["seq_sha1"].nunique().max() == 1           # identical tokens for every model
    assert df.groupby(["set", "row"])["answer_sha1"].nunique().max() == 1
    assert aw.groupby(["set", "row"])["loss"].nunique().min() == 5               # ...and five different models
    meta = json.loads((R / "out/fixed/scores_meta.json").read_text())
    assert meta["hf_means_check"]["passed"] and meta["status"] == "finished"
    for r in df.head(20).itertuples():  # per-token output: the loss is their mean, eos last
        lp = list(r.token_logprobs)
        assert len(lp) == r.n_tokens == len(r.answer_ids) and abs(-sum(lp) / len(lp) - r.loss) < 1e-5
        assert abs(lp[-1] - r.logp_eos) < 1e-5
    code, out = run("watson.wgscore", *base, "--run", "fixed", "--models", "brady_b,base,watson,brady_a,watson_sft",
                    "--any-tokenizer")
    assert out.count("scored earlier, skipped") == 5
    assert sorted(set(df[df["set"] == "brady"]["row"])) == [2 * i for i in range(15)]  # Brady-GPT's row numbers

    # Pipeline 2's check: a reference equal to these numbers passes; one shifted by 0.02 stops the job
    b = aw[(aw["model"] == "brady_b") & (aw["set"] == "brady")]
    ref = {str(r.row): [r.loss, r.n_prompt, r.n_tokens] for r in b.itertuples()}
    for name, shift, expect in (("p2ok", 0.0, 0), ("p2bad", 0.02, 1)):
        shutil.copytree(R / "runs/fixed", R / "runs" / name)
        wglib.save_json(R / "reference/p2_window.json",
                        {"models": {"dpobest-B": {k: [v[0] + shift, v[1], v[2]] for k, v in ref.items()}}})
        code, out = run("watson.wgscore", *base, "--run", name, "--models", "brady_b", "--any-tokenizer", expect=expect)
        chk = json.loads((R / "out" / name / "scores_meta.json").read_text())["models"]["brady_b"]["pipeline2_check"]
        assert chk["passed"] == (expect == 0) and chk["rows"] == 15
    (R / "reference/p2_window.json").unlink()

    # the sampler: own and swapped prompts, a clean stop, and a rerun that continues to the same answers
    gen = ["watson.wgsample", *base, "--batch", "4", "--max-new-tokens", "40"]
    run(*gen, "--run", "fixed")
    for m, persona in (("brady_b", "brady"), ("watson", "watson")):
        rows = wglib.read_jsonl(R / "out/fixed/generations" / f"{m}.jsonl")
        assert len(rows) == 30 and {(r["set"], r["prompt_tag"]) for r in rows} == {
            (persona, "own"), ("watson" if persona == "brady" else "brady", "swapped")}
        assert all(isinstance(r["answer"], str) and isinstance(r["finished"], bool) for r in rows)
    shutil.copytree(R / "runs/fixed", R / "runs/again")
    run(*gen, "--run", "again", "--minutes", "1e-9", expect=3)
    run(*gen, "--run", "again")
    for m in ("brady_b", "watson"):
        a = [r["answer"] for r in wglib.read_jsonl(R / "out/fixed/generations" / f"{m}.jsonl")]
        b2 = [r["answer"] for r in wglib.read_jsonl(R / "out/again/generations" / f"{m}.jsonl")]
        assert a == b2

    # the analysis, on these outputs and the tiny world's stand-in for Brady-GPT's data folder
    rep = analyze.analyze(R / "out/fixed/scores.parquet", R / "out/fixed/generations", R / "fake_bg",
                          R / "data/watson", None)
    assert set(rep["loss_table"]) == {"base", "brady_b", "watson", "brady_a", "watson_sft"}
    g = rep["gain_split"]["Brady's words: Brady-GPT as trained vs Watson-GPT"]
    assert g["identity_check"] and g["answers"] == 15
    assert rep["who_said_it"]["likelihood: brady_b vs watson, prompts as written"]["n"] == [15, 15]
    assert rep["generations"]["detector_auc"]["brady_b"] is not None             # 5 classes per set
    assert "brady's prompts" in rep["generations"]["same_prompt"]["pairs"]["as first declared"]
    assert rep["length_controls"]["first_16_tokens"]["loss"]["brady_b"]                 # per-token data arrived
    assert rep["length_controls"]["variance_decomposition"]["observations"] == 5 * 30
    assert "characteristic_ngrams_real_test" in rep["_private"]
    print(analyze.markdown(rep)[:200])


def test_variant_b_end_to_end(tmp_path):
    """Variant B: his turns x3 plus the classmates' x1 under their tag, read through Brady-GPT's own
    common.sft_rows("B", ...); validation on both; an interrupted SFT resumes; SPIN pairs from his
    own train prompts only; the voice check runs. Then scoring: Watson-GPT B and Brady-GPT read every
    row under their own tag and under the classmate tag, on the same answer tokens as every model."""
    _need_training_stack()
    import pandas as pd

    R = tiny_world(tmp_path)
    train = ["watson.wgtrain", "--root", R, "--base", R / "base", *COMMON, "--batch", "2", "--gen-batch", "8",
             "--sft-args", "--effective-batch 8", "--dpo-max-steps", "2", "--variant", "B"]
    run(*train, "--run", "wb", "--steps", "sft", "--stop-after-steps", "2", expect=3)
    assert (R / "runs/wb/sft/checkpoint-2").is_dir()
    run(*train, "--run", "wb", "--steps", "sft,spin,check_sft,dpo")
    s = json.loads((R / "runs/wb/summary.json").read_text())
    mix = s["sft"]["mixture"]
    assert s["status"] == "finished" and s["variant"] == "B" and s["sft"]["resumed_from"] == ["checkpoint-2"]
    assert mix == {"train_rows": 3 * 24 + 12, "val_rows": 8 + 6, "train_rows_watson_tag": 72,
                   "train_rows_classmate_tag": 12, "val_rows_watson_tag": 8, "val_rows_classmate_tag": 6}
    assert s["sft"]["steps"] == 11                                              # 84 rows / 8 per step
    classmates = wglib.read_jsonl(R / "runs/wb/data_B/sft_classmates/train.jsonl")
    assert all(r["prompt"][0]["content"].startswith(wglib.TAG_CLASSMATE + "\n") for r in classmates)
    spin = wglib.read_jsonl(R / "runs/wb/spin/train.jsonl")
    assert len(spin) == 24 and all(r["prompt"][0]["content"].startswith(wglib.TAG_WATSON + "\n") for r in spin)
    v = s["spin"]["voice_check"]
    assert v["n"] == [8, 6] and 0.0 <= v["auc"] <= 1.0
    assert s["dpo"]["steps"] == 2
    code, out = run(*train[:-2], "--run", "wb", "--steps", "sft", expect=1)       # the same run as variant A
    assert "started as variant B" in out
    # a classmates' row from one of Watson's held-out classes stops variant B before any training
    shutil.copytree(R / "data", R / "data_leak")
    rows = wglib.read_jsonl(R / "data_leak/classmates/train.jsonl")
    rows[0] = {**rows[0], "class_id": wglib.read_jsonl(R / "data/watson/sft/test.jsonl")[0]["class_id"]}
    wglib.write_jsonl(R / "data_leak/classmates/train.jsonl", rows)
    shutil.rmtree(R / "data/classmates")
    shutil.copytree(R / "data_leak/classmates", R / "data/classmates")
    code, out = run(*train, "--run", "leak", "--steps", "sft", expect=1)
    assert "validation or test classes are among the classmates' rows" in out

    base = ["--root", R, "--base", R / "base", *COMMON, "--any-tokenizer"]
    run("watson.wgscore", *base, "--run", "fixed", "--run-b", "fixedB", "--voice",
        "--models", "brady_b,watson,watson_b,watson_b_sft")
    df = pd.read_parquet(R / "out/fixed/scores.parquet")
    n = df.groupby(["model", "variant"]).size().to_dict()
    assert n[("watson_b", "as_written")] == 30 and n[("watson_b", "tag_watson")] == 15 and n[("watson_b", "tag_classmate")] == 30
    assert n[("brady_b", "tag_brady")] == 15 and n[("brady_b", "tag_classmate")] == 30
    assert ("watson", "tag_classmate") not in n                                 # variant A never saw that tag
    aw = df[df["variant"] == "as_written"]
    assert aw.groupby(["set", "row"])["seq_sha1"].nunique().max() == 1
    assert df.groupby(["set", "row"])["answer_sha1"].nunique().max() == 1      # the same answer tokens under every tag
    assert aw.groupby(["set", "row"])["loss"].nunique().min() == 4
    run("watson.wgsample", *base[:-1], "--run", "fixed", "--run-b", "fixedB", "--models", "watson_b",
        "--batch", "4", "--max-new-tokens", "24")
    rows = wglib.read_jsonl(R / "out/fixed/generations/watson_b.jsonl")
    assert len(rows) == 30 and {r["prompt_tag"] for r in rows if r["set"] == "watson"} == {"own"}


def test_debate_end_to_end(tmp_path):
    """Two pairings on the tiny world: turns alternate and every prompt parses like a training prompt
    of its model; the forced phrase is there and continued; caps hold; no mask survives; the
    ranking is the same on a second run with the same seeds; the interrupt pass keeps the turns
    before the cut and cuts after sentence k; the copy check runs."""
    _need_training_stack()
    from watson import wgformat

    R = tiny_world(tmp_path / "w")
    cfg = (Path(wglib.__file__).with_name("debate") / "wizards.toml").read_text()
    cfg = cfg.replace("call_on_words = 15", "call_on_words = 8")
    (tmp_path / "debate.toml").write_text(cfg)
    args = ["watson.wgdebate", "--root", R, "--base", R / "base", *COMMON, "--run", "fixed",
            "--config", tmp_path / "debate.toml", "--pairings", "brady_b:watson,base:base", "--debates", "3",
            "--turns", "6", "--max-new-tokens", "30", "--min-words", "3", "--max-words", "20", "--rounds", "2"]
    run(*args)
    out = R / "out/debate/brady_b-vs-watson"
    rows = wglib.read_jsonl(out / "debates.jsonl")
    assert len(rows) == 3 * 6 and sorted({r["seed"] for r in rows}) == [0, 1, 2]
    for r in rows:
        assert r["speaker"] == ("watson" if r["turn"] % 2 == 0 else "brady")
        assert r["model"] == ("watson" if r["speaker"] == "watson" else "brady_b")
        assert r["words"] <= 20 and "[" not in r["text"] and "]" not in r["text"]          # caps; masks never survive
        if not r["flags"]:
            assert r["words"] >= 3 or r["forced_position"] == "call_on"
        if r["speaker"] == "watson":
            assert " ".join(r["sentences"]) == r["text"]                                    # the hand-raise hook
    from watson import wgdebate as d                                                       # the name guard ran on
    dcfg = d.load_config(tmp_path / "debate.toml")                                         # every turn, none named
    guard = d.build_guard(R, [(dcfg, dcfg["session"])])
    assert all("name_rejections" in r and not guard(r["text"]) for r in rows)
    opening = [r for r in rows if r["turn"] == 0]
    lead = "Hey man, so today we're doing something a little different."
    assert all(r["text"].startswith(lead) for r in opening if not r["flags"])               # the forced words
    assert all(len(r["text"].split()) > len(lead.split()) for r in opening if not r["flags"])  # ...continued
    assert all("Hey man," in r["text"] for r in rows if r["forced_position"] and not r["flags"])
    prompts = wglib.read_jsonl(out / "prompts.jsonl")
    assert len(prompts) == 3 * 6
    by_seed = {}
    for r in rows:
        by_seed.setdefault(r["seed"], {})[r["turn"]] = r
    for p in prompts:
        parsed = wgformat.check_persona(wgformat.parse_prompt(p["prompt"]), p["speaker"], wglib.TAGS)
        if p["turn"]:
            prev = by_seed[p["seed"]][p["turn"] - 1]["text"]
            assert prev in [t for _, t in parsed["dialogue"]]                               # where the model expects it
    ranking = json.loads((out / "ranking.json").read_text())["debates"]
    assert [d["rank"] for d in ranking] == [1, 2, 3] and ranking[0]["score"] >= ranking[-1]["score"]
    assert len(list(out.glob("*_seed*.txt"))) == 3 and (R / "out/debate/base-vs-base/ranking.json").exists()

    # the same seeds again: the same debates and the same ranking
    first = (out / "debates.jsonl").read_text()
    run(*args)
    assert (out / "debates.jsonl").read_text() == first

    # the hand-raise second pass: seed 0, his turn 2 cut after its first sentence
    (tmp_path / "cut.json").write_text(json.dumps([{"seed": 0, "turn": 2, "after_sentence": 1}]))
    run(*args, "--interrupts", tmp_path / "cut.json")
    cut = {(r["seed"], r["turn"]): r for r in wglib.read_jsonl(R / "out/debate/brady_b-vs-watson-interrupts/debates.jsonl")}
    assert cut[(0, 0)]["text"] == by_seed[0][0]["text"] and cut[(0, 1)]["text"] == by_seed[0][1]["text"]
    t2 = cut[(0, 2)]
    assert t2["interrupted_after_sentence"] == 1 and t2["sentences"][0] == by_seed[0][2]["sentences"][0]
    assert len(t2["sentences"]) <= 2

    code, out_text = run("watson.wgdebate", "copycheck", "--debates", R / "out/debate",
                         "--rows", R / "fake_bg/data/sft/train.jsonl", expect=None)
    assert code in (0, 1) and "brady_b-vs-watson:" in out_text and list((R / "out/debate").glob("*/copy_flags_*.json"))


def _segment_toml(path, n, pcw=""):
    """An invented segment config in the debate config's fields (tiny-model limits)."""
    guide = " ".join(f"guide{n} reading words number {k}" for k in range(8))
    path.write_text(f'''
[session]
course = "auto"
title = "Segment {n} title"
activity = "Activity {n}: be funny"
los = [["#seg{n}", "Invented outcome {n}."]]
study_guide = "{guide}"
brady_pcw = "{pcw}"
[debate]
turns = 4
first_speaker = "watson"
opening = "opening words of segment {n}."
min_words = 3
max_words = 20
max_new_tokens = 30
candidates = 4
rounds = 2
temperature = 1.0
top_p = 0.95
brady_prompt = "full"
debates = 2
seed = 0
[catchphrase]
phrase = "Hey man,"
opening = "start"
later = "call_on"
call_on_words = 8
challenge = "\\\\b(but|why)\\\\b"
[interrupt]
call_on_prefix = "Yeah,"
[scoring]
theme_words = ["alpha", "beta"]
weights = {{ balance = 1.0, on_topic = 1.0, responsive = 1.0, catchphrase = 1.0, failures = -0.5 }}
''')
    return path


def test_debate_playlist_end_to_end(tmp_path):
    """Three segments, one class: their order; each segment's header, readings and (Brady) pre-class
    work in every prompt of that segment, in the trained layout; carry on (earlier segments in the
    class so far, an activity marker where it changes) and off (fresh starts); the catchphrase at
    the start of his first turn and once, as a call-on, in a later segment; the same output on a
    rerun; a stitched debate that keeps segment 1 of its first seed; the interrupt pass per segment."""
    _need_training_stack()
    from watson import wgformat

    R = tiny_world(tmp_path / "w")
    cfgs = [_segment_toml(tmp_path / "s1.toml", 1, pcw="my invented pre-class answer words here"),
            _segment_toml(tmp_path / "s2.toml", 2), _segment_toml(tmp_path / "s3.toml", 3)]
    base = ["watson.wgdebate", "--root", R, "--base", R / "base", *COMMON, "--run", "fixed",
            "--pairings", "brady_b:watson", "--configs", *cfgs]
    run(*base)
    out = R / "out/debate/segments/brady_b-vs-watson"
    for s in (0, 1):
        turns = wglib.read_jsonl(out / f"cand_seed{s}.jsonl")
        assert [t["segment"] for t in turns] == [1] * 4 + [2] * 4 + [3] * 4
        assert [t["turn"] for t in turns] == list(range(12)) and {t["segment_title"] for t in turns} == {
            "Segment 1 title", "Segment 2 title", "Segment 3 title"}
        forced = [(t["segment"], t["segment_turn"], t["forced_position"]) for t in turns if t["forced_position"]]
        assert forced[0] == (1, 0, "start") and len(forced) == 2 and forced[1][0] >= 2 and forced[1][2] == "call_on"
        assert turns[0]["text"].startswith("Hey man, opening words of segment 1.") or turns[0]["flags"]
        for t in turns:
            assert t["words"] <= 20 and "[" not in t["text"]
        prompts = wglib.read_jsonl(out / f"prompts_seed{s}.jsonl")
        for p, t in zip(prompts, turns):
            n = p["segment"]
            parsed = wgformat.check_persona(wgformat.parse_prompt(p["prompt"]), p["speaker"], wglib.TAGS)
            assert parsed["course_title"] == f"X101 - Segment {n} title" and parsed["activity"] == f"Activity {n}: be funny"
            assert parsed["context"][0].startswith(f"Readings and pre-class instructions: guide{n} reading")
            assert any(x.startswith("My pre-class work: ") for x in parsed["context"]) == (p["speaker"] == "brady" and n == 1)
            if p["speaker"] == "brady" and n > 1 and parsed["history"]:
                assert "[Activity 1: be funny]" in parsed["history"]                  # carry: the earlier segment
        w2 = next(p for p in prompts if p["segment"] == 2 and p["speaker"] == "watson")
        assert wgformat.parse_prompt(w2["prompt"])["dialogue"]                         # carry: he hears segment 1's end
    ranking = json.loads((out / "ranking.json").read_text())
    assert [r["rank"] for r in ranking["overall"]] == [1, 2] and set(ranking["per_segment"]) == {"1", "2", "3"}
    assert len(list(out.glob("[0-9][0-9]_seed*.txt"))) == 2

    # the same seeds again, from scratch: the same candidates
    first = (out / "cand_seed1.jsonl").read_text()
    for f in out.glob("cand_seed*.jsonl"):
        f.unlink()
    run(*base)
    assert (out / "cand_seed1.jsonl").read_text() == first

    # carry off: every segment starts fresh, so a stitch reproduces the chosen segments exactly
    nb = base + ["--no-carry", "--name", "fresh"]
    run(*nb)
    fresh = R / "out/debate/fresh/brady_b-vs-watson"
    c0, c1 = (wglib.read_jsonl(fresh / f"cand_seed{s}.jsonl") for s in (0, 1))
    w2 = next(p for p in wglib.read_jsonl(fresh / "prompts_seed0.jsonl") if p["segment"] == 2 and p["speaker"] == "watson")
    assert wgformat.parse_prompt(w2["prompt"])["dialogue"] == []                       # nothing heard before it
    run(*nb, "--stitch", "1,0,1")
    st = wglib.read_jsonl(fresh / "stitched_1-0-1.jsonl")
    text = lambda turns, n: [t["text"] for t in turns if t["segment"] == n]  # noqa: E731
    assert text(st, 1) == text(c1, 1) and text(st, 2) == text(c0, 2) and text(st, 3) == text(c1, 3)
    # with carry on, a stitch keeps segment 1 of its first seed and continues from it
    run(*base, "--stitch", "1,0,1")
    cs = wglib.read_jsonl(out / "stitched_1-0-1.jsonl")
    assert text(cs, 1) == text(wglib.read_jsonl(out / "cand_seed1.jsonl"), 1)

    # the hand-raise pass in segment 2: his turn 2 there cut after one sentence
    (tmp_path / "cut.json").write_text(json.dumps([{"seed": 0, "segment": 2, "turn": 2, "after_sentence": 1}]))
    run(*base, "--interrupts", tmp_path / "cut.json")
    cut = wglib.read_jsonl(R / "out/debate/segments/brady_b-vs-watson-interrupts/cand_seed0.jsonl")
    orig = wglib.read_jsonl(out / "cand_seed0.jsonl")
    assert [t["text"] for t in cut[:6]] == [t["text"] for t in orig[:6]]                # up to segment 2, turn 1
    t = cut[6]
    assert (t["segment"], t["segment_turn"], t["interrupted_after_sentence"]) == (2, 2, 1)
    assert t["sentences"][0] == orig[6]["sentences"][0] and len(t["sentences"]) <= 2


NATURAL = '''turn_mode = "natural"
natural_max_new_tokens = 200
min_turn_words = 3
max_turn_words = 150
segment_words = 40
min_exchanges = 2
max_turns = 8
start_guard = false        # the tiny model's words are lower case: tested in the unit tests instead
require_full_stop = false  # (it ends at random tokens)
pick = "engage"
engage = "ask"
'''


def test_debate_natural_turns_and_pilot(tmp_path):
    """Natural turns: each ends by itself (or is flagged), each segment runs to its speech budget
    with at least min_exchanges and closes on Brady, every candidate is logged with its engagement
    score and the kept one is the round's best (pick engage), the instruction sits before the ask
    in exactly the turns that have something to answer, every turn has its sentences; the same
    output on a rerun; then a three-arm pilot writes its table."""
    _need_training_stack()
    from watson import wgformat

    R = tiny_world(tmp_path / "w")
    cfgs = []
    for n in (1, 2):
        p = _segment_toml(tmp_path / f"n{n}.toml", n)
        p.write_text(p.read_text().replace("[debate]\n", "[debate]\n" + NATURAL))
        cfgs.append(p)
    base = ["watson.wgdebate", "--root", R, "--base", R / "base", *COMMON, "--run", "fixed",
            "--pairings", "brady_b:watson", "--configs", *cfgs, "--name", "nat"]
    run(*base)
    out = R / "out/debate/nat/brady_b-vs-watson"
    inst = "Respond directly to what {other} just said, then make your own point."
    for s in (0, 1):
        turns = wglib.read_jsonl(out / f"cand_seed{s}.jsonl")
        prompts = wglib.read_jsonl(out / f"prompts_seed{s}.jsonl")
        for seg in (1, 2):
            st_ = [t for t in turns if t["segment"] == seg]
            assert st_[-1]["speaker"] == "brady" and sum(t["speaker"] == "brady" for t in st_) >= 2
            assert sum(t["words"] for t in st_) >= 40 or len(st_) >= 8
            assert [t["speaker"] for t in st_] == ["watson", "brady"] * (len(st_) // 2)
        for i, (t, p) in enumerate(zip(turns, prompts)):
            assert t["turn_mode"] == "natural" and t["sentences"] and isinstance(t["instruction_leak"], bool)
            if not t["flags"]:
                assert t["ended_naturally"] and sum(c.get("chosen", False) for c in t["candidates"]) == 1
                k = next(c for c in t["candidates"] if c.get("chosen"))
                rivals = [c for c in t["candidates"] if c["round"] == k["round"] and c["problem"] is None]
                assert k["engage"] == max(c["engage"] for c in rivals) and t["chosen_by"].startswith("engage")
            has_prev = i > 0 and turns[i - 1]["speaker"] != t["speaker"]
            expected = inst.format(other="Brady" if t["speaker"] == "watson" else "the professor") if has_prev else None
            assert t["instruction"] == expected
            wgformat.check_persona(wgformat.parse_prompt(p["prompt"], expected), p["speaker"], wglib.TAGS)
            assert p["prompt"].endswith(f"{expected}\n\nWhat do you say?") == bool(expected)
        assert turns[0]["text"].startswith("Hey man, opening words of segment 1.") or turns[0]["flags"]
    first = (out / "cand_seed0.jsonl").read_text()
    (out / "cand_seed0.jsonl").unlink()
    run(*base)
    assert (out / "cand_seed0.jsonl").read_text() == first

    run(*base[:-2], "--name", "pilot", "--pilot", "A,B,F", "--pilot-seeds", "1")
    table = json.loads((R / "out/debate/pilot/pilot_table.json").read_text())["table"]
    assert set(table) == {"A brady_b-vs-watson", "B brady_b-vs-watson", "F brady_b-vs-watson"}
    assert table["A brady_b-vs-watson"]["turns_per_segment"] == 4                         # 2 exchanges, capped
    assert table["A brady_b-vs-watson"]["natural_end_share"] is not None and table["B brady_b-vs-watson"]["seconds"] > 0
    assert table["F brady_b-vs-watson"]["instruction_leak_share"] is not None and table["B brady_b-vs-watson"]["instruction_leak_share"] is None
    assert (R / "out/debate/pilot/pilot_table.md").exists() and list((R / "out/debate/pilot/F/brady_b-vs-watson").glob("*.txt"))
