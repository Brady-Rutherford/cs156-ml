"""Build the aggregate result files the Pipeline 2 notebook reads.

    ../.venv/bin/python build_results.py            # from pipeline2/

Reads the private Brady-GPT material read-only (default ~/ai_lab/experiments/brady-gpt, or
$BRADY_GPT_DIR): the pod logs, per-answer losses, generation files, the context test's JSON and
data/stats.json. Writes results/*.csv and results/MANIFEST.json.

Everything written is an aggregate: counts, means, rates, intervals. No class text, prompts,
answers, names, class ids or answer ids leave the private folder; class ids are used in memory
only, to resample whole classes. Each file has a `source` column naming where its numbers came
from. Numbers that exist only in the prose write-up are in results/from_prose.csv, marked as such.
"""

from __future__ import annotations

import ast
import csv
import json
import os
import random
import re
import statistics as st
from collections import Counter
from pathlib import Path

BG = Path(os.environ.get("BRADY_GPT_DIR", "~/ai_lab/experiments/brady-gpt")).expanduser()
OUT = Path(__file__).resolve().parent / "results"
LOG_S1 = "runs/pod-20261031-2345.log"      # 31 Oct, session 1: the 1B without class context
LOG_S2 = "runs/pod-20261101-2013.log"      # 1 Nov, session 2: the 1B redone, then the 7B
LOG_CMP = "runs/pod-compare-20261101.log"  # every model on the same 986 validation answers
GEN = "data/generations/7b"

# The same word and habit definitions as brady-gpt/eval_context.py.
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
HABITS = {"like": r"\blike\b", "I think": r"\bi think\b",
          "So at sentence start": r"(?:^|[.?!]\s+)so\b", "yeah / yep": r"\b(yeah|yep)\b"}
LOOP = re.compile(r"\b(\w+)( \1\b){2,}")
HEADER = re.compile(r"^== (\d\d:\d\d:\d\d) (.*)$")
METRICS = re.compile(r"\{'(?:loss|eval_loss|train_runtime)': [^{}]*\}")


# ----------------------------------------------------------------------------- helpers

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(name, rows, note=""):
    OUT.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    WRITTEN[name] = {"rows": len(rows), "note": note}


def log_lines(rel):
    """(header time, header text, line) for every line of a pod log; \\r progress bars split too."""
    hdr = ("", "(start)")
    for raw in re.split(rb"[\r\n]+", (BG / rel).read_bytes()):
        line = raw.decode("utf-8", "replace").strip()
        m = HEADER.match(line)
        if m:
            hdr = (m.group(1), m.group(2))
            continue
        yield hdr[0], hdr[1], line


def n_words(text):
    return len(WORD.findall(text.lower()))


def per_1000(pattern, texts):
    words = sum(n_words(t) for t in texts)
    return 1000 * sum(len(re.findall(pattern, t, re.I)) for t in texts) / max(1, words)


def class_bootstrap(diffs, classes, reps=2000, seed=0):
    """95% interval of the mean paired difference, resampling whole classes
    (brady-gpt/eval_context.py::class_bootstrap)."""
    by_class = {}
    for d, c in zip(diffs, classes):
        by_class.setdefault(c, []).append(d)
    groups, rng, means = list(by_class.values()), random.Random(seed), []
    for _ in range(reps):
        pick = [rng.choice(groups) for _ in groups]
        flat = [d for g in pick for d in g]
        means.append(sum(flat) / len(flat))
    means.sort()
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def r(x, nd=4):
    return None if x is None else round(float(x), nd)


# ----------------------------------------------------------------------------- 1. learning curves

def describe_run(log, time, text):
    """Label one training step header. Returns None for headers that train nothing."""
    session = "31 Oct (session 1)" if log == LOG_S1 else "1 Nov (session 2)"
    if log == LOG_S1 and text.startswith("SFT, variant"):
        v = text.split("variant ")[1][0]
        return dict(size="1B", variant=v, stage="SFT", tag="no class context", session=session,
                    superseded=True, why="redone on 1 Nov with class context in every prompt")
    m = re.match(r"\[(1b|7b)\] SFT ([AB]) with class context", text)
    if m:
        return dict(size=m.group(1).upper(), variant=m.group(2), stage="SFT", tag="class context",
                    session=session, superseded=False, why="")
    m = re.match(r"\[(1b|7b)\] ([AB]): DPO on SPIN pairs", text)
    if m:
        return dict(size=m.group(1).upper(), variant=m.group(2), stage="DPO", tag="plain SPIN",
                    session=session, superseded=True, why="answers ran to the length limit")
    m = re.match(r"\[(1b|7b)\] ([AB]): DPO with the fix", text)
    if m:
        return dict(size=m.group(1).upper(), variant=m.group(2), stage="DPO",
                    tag="skip cut-off pairs + SFT term", session=session, superseded=True,
                    why="failed the length gate")
    m = re.match(r"\[(1b|7b)\] ([AB]): DPO \[(\w+)\]", text)
    if m:
        tag = m.group(3)
        final = tag in ("dpobest",) or (tag == "lennorm")
        names = {"leash": "leash: beta 0.3, SFT weight 2, LR 2e-5",
                 "lennorm": "length-normalized loss + SFT term",
                 "lenmatch": "length-matched pairs (within 30%)",
                 "dpobest": "length-normalized loss + SFT term"}
        return dict(size=m.group(1).upper(), variant=m.group(2), stage="DPO", tag=names.get(tag, tag),
                    session=session, superseded=not final,
                    why="" if final else "failed the length gate")
    return None


def learning_curves():
    curves, runs, order = [], {}, []
    for log in (LOG_S1, LOG_S2):
        for time, text, line in log_lines(log):
            info = describe_run(log, time, text)
            if info is None:
                continue
            key = (log, time)
            if key not in runs:
                runs[key] = dict(info, started=time, source=log, train_logs=0, evals=0)
                order.append(key)
            run = runs[key]
            m = re.match(r"variant [AB]: (\d+) train rows, (\d+) val rows", line)
            if m:
                run["train_rows"], run["val_rows"] = int(m.group(1)), int(m.group(2))
            m = re.match(r"trainable params: ([\d,]+) \|\| all params: ([\d,]+)", line)
            if m:
                run["trainable_params"] = int(m.group(1).replace(",", ""))
                run["all_params"] = int(m.group(2).replace(",", ""))
            m = re.match(r"trained (\d+) steps in ([\d.]+) min(?:, (\d+) tokens/s)?", line)
            if m:
                run["steps"], run["minutes"] = int(m.group(1)), float(m.group(2))
                run["tokens_per_s"] = int(m.group(3)) if m.group(3) else None
            m = re.match(r"val loss: ([\d.]+)", line)
            if m:
                run["kept_checkpoint_val_loss"] = float(m.group(1))
            m = re.match(r"SPIN: (\d+) pairs; (\d+) skipped because the model's answer was cut off"
                         r"(?:, (\d+) because the lengths differ)?", line)
            if m:
                run["spin_pairs"], run["spin_skipped_cut_off"] = int(m.group(1)), int(m.group(2))
                run["spin_skipped_length"] = int(m.group(3)) if m.group(3) else None
            m = re.match(r"(\d+) gold pairs \(x3\) \+ (\d+) automatic \+ (\d+) SPIN pairs", line)
            if m:
                run["gold_pairs"], run["auto_pairs"] = int(m.group(1)), int(m.group(2))
                run.setdefault("spin_pairs", int(m.group(3)))
            for mm in METRICS.finditer(line):
                try:
                    d = ast.literal_eval(mm.group(0))
                except (ValueError, SyntaxError):
                    continue
                if "eval_loss" in d:
                    run["evals"] += 1
                    curves.append(dict(run_key=key, kind="validation", epoch=float(d["epoch"]),
                                       loss=float(d["eval_loss"]),
                                       mean_token_accuracy=float(d["eval_mean_token_accuracy"])))
                elif "train_loss" in d:
                    run["mean_train_loss"] = float(d["train_loss"])
                    run["train_seconds"] = float(d["train_runtime"])
                elif "loss" in d:
                    run["train_logs"] += 1
                    row = dict(run_key=key, kind="train", epoch=float(d["epoch"]), loss=float(d["loss"]),
                               mean_token_accuracy=float(d["mean_token_accuracy"]),
                               learning_rate=float(d["learning_rate"]))
                    if "rewards/accuracies" in d:
                        row.update(pairs_won=float(d["rewards/accuracies"]),
                                   reward_margin=float(d["rewards/margins"]),
                                   logp_chosen=float(d["logps/chosen"]),
                                   logp_rejected=float(d["logps/rejected"]))
                    curves.append(row)
    # A run that logged steps but never finished was restarted (the first 7B SFT A attempt).
    for key in order:
        run = runs[key]
        if "mean_train_loss" not in run:
            run["superseded"], run["why"] = True, "stopped early and restarted"
    seen = Counter()
    for key in order:
        run = runs[key]
        base = f"{run['size']} {run['stage']} {run['variant']} ({run['tag']})"
        seen[base] += 1
        if run["why"] == "stopped early and restarted":
            base += " [first attempt]"
        run["run"] = base
    out_curves = []
    for c in curves:
        run = runs[c.pop("run_key")]
        out_curves.append(dict(run=run["run"], size=run["size"], variant=run["variant"],
                               stage=run["stage"], tag=run["tag"], superseded=run["superseded"], **c,
                               source=run["source"]))
    out_runs = []
    for key in order:
        run = runs[key]
        out_runs.append({k: run.get(k) for k in (
            "run", "size", "variant", "stage", "tag", "session", "started", "superseded", "why",
            "train_rows", "val_rows", "steps", "minutes", "tokens_per_s", "train_seconds",
            "mean_train_loss", "kept_checkpoint_val_loss", "trainable_params", "all_params",
            "spin_pairs", "spin_skipped_cut_off", "spin_skipped_length", "gold_pairs", "auto_pairs",
            "train_logs", "evals", "source")})
    write_csv("learning_curves.csv", out_curves,
              "training loss every 5 optimizer steps and validation loss every 50, per run. DPO rows "
              "also carry pairs_won (share of pairs where my answer beats the model's) and the reward "
              "margin. Variant B's SFT validation set includes classmates' answers, so its validation "
              "loss is not comparable with variant A's; validation_loss.csv compares models fairly.")
    write_csv("runs.csv", out_runs, "one row per training run, with why superseded runs were replaced")
    return out_runs


# ----------------------------------------------------------------------------- 2. validation loss

def validation():
    val = read_jsonl(BG / "data/sft/val.jsonl")          # class_id and source only; never the text
    classes = [v["class_id"] for v in val]
    source = [v["source"] for v in val]
    per = {row["model"].split("/", 1)[1]: row["losses"] for row in read_jsonl(BG / "runs/perrow-7b.jsonl")}
    names = {"7b/sft-A": ("7B", "A", "SFT"), "7b/sft-B": ("7B", "B", "SFT"),
             "7b/final-dpobest-A": ("7B", "A", "SFT+DPO"), "7b/final-dpobest-B": ("7B", "B", "SFT+DPO")}
    scopes = {"all answers": lambda s: True, "spoken": lambda s: s == "class_turn",
              "pre-class work": lambda s: s == "pcw", "polls": lambda s: s == "poll"}
    rows = []
    for key, (size, variant, stage) in names.items():
        losses = per[key]
        assert len(losses) == len(val), "per-answer losses do not line up with data/sft/val.jsonl"
        for scope, keep in scopes.items():
            idx = [i for i, s in enumerate(source) if keep(s)]
            rows.append(dict(model=f"{size} {stage}-{variant}", size=size, variant=variant, stage=stage,
                             scope=scope, answers=len(idx), classes=len({classes[i] for i in idx}),
                             mean_loss=r(sum(losses[i] for i in idx) / len(idx)),
                             source="runs/perrow-7b.jsonl (per-answer losses, recomputed)"))
    # The 1B models: only the means were logged.
    cmp_names = {"1b/sft-A": ("1B", "A", "SFT"), "1b/sft-B": ("1B", "B", "SFT"),
                 "1b/final-lennorm-A": ("1B", "A", "SFT+DPO")}
    logged = {}
    for _, _, line in log_lines(LOG_CMP):
        m = re.match(r"checkpoints/(\S+)\s+loss on my (\d+) held-out answers: ([\d.]+)", line)
        if m:
            logged[m.group(1)] = (int(m.group(2)), float(m.group(3)))
    for key, (size, variant, stage) in cmp_names.items():
        n, loss = logged[key]
        rows.append(dict(model=f"{size} {stage}-{variant}", size=size, variant=variant, stage=stage,
                         scope="all answers", answers=n, classes=None, mean_loss=loss,
                         source=f"{LOG_CMP} (logged mean)"))
    checks = [dict(model=k, logged=logged[k][1], recomputed=r(sum(per[k]) / len(per[k])))
              for k in names if k in logged]
    write_csv("validation_loss.csv", rows,
              "mean loss (-ln p per token of my real answer) on the same validation answers for every model")

    pairs = [("B vs A, SFT", "7b/sft-B", "7b/sft-A"), ("B vs A, SFT+DPO", "7b/final-dpobest-B", "7b/final-dpobest-A"),
             ("DPO vs SFT, variant A", "7b/final-dpobest-A", "7b/sft-A"),
             ("DPO vs SFT, variant B", "7b/final-dpobest-B", "7b/sft-B")]
    paired = []
    for label, a, b in pairs:
        for scope, keep in list(scopes.items())[:2]:
            idx = [i for i, s in enumerate(source) if keep(s)]
            diffs = [per[a][i] - per[b][i] for i in idx]
            lo, hi = class_bootstrap(diffs, [classes[i] for i in idx])
            paired.append(dict(comparison=label, first_minus_second=f"{names[a][2]}-{names[a][1]} minus {names[b][2]}-{names[b][1]}",
                               scope=scope, answers=len(idx), mean_difference=r(sum(diffs) / len(diffs)),
                               ci95_low=r(lo), ci95_high=r(hi),
                               first_better_share=r(sum(d < 0 for d in diffs) / len(diffs), 3),
                               source="runs/perrow-7b.jsonl; 2,000 resamples of whole classes"))
    write_csv("validation_paired.csv", paired,
              "paired differences in loss, answer by answer; negative = the first model predicts my words better")
    return checks


# ----------------------------------------------------------------------------- 3. gates

def gates():
    drift, memo, regurg, voice = [], [], [], []
    for log in (LOG_S1, LOG_S2):
        cur = {}
        for time, text, line in log_lines(log):
            key = (log, time, text)
            m = re.match(r"(model|me \(real\))\s+median (\d+) words \| distinct openings (\d+)% \| repeated 4-grams ([\d.]+)%", line)
            if m:
                cur.setdefault(key, {})["model_median" if m.group(1) == "model" else "my_median"] = int(m.group(2))
                if m.group(1) == "model":
                    cur[key]["distinct_openings"] = int(m.group(3)) / 100
                    cur[key]["repeated_4grams"] = float(m.group(4)) / 100
            m = re.match(r"drift: (PASS|FAIL) \(median length ([\d.]+)x mine.*cut off (\d+)%", line)
            if m:
                d = cur.get(key, {})
                drift.append(dict(step=text, verdict=m.group(1), length_vs_mine=float(m.group(2)),
                                  cut_off_share=int(m.group(3)) / 100, model_median_words=d.get("model_median"),
                                  my_median_words=d.get("my_median"), distinct_openings=d.get("distinct_openings"),
                                  repeated_4grams=d.get("repeated_4grams"),
                                  gate="median length 0.5-1.5x mine and at most 25% cut off", source=log))
            m = re.match(r"recall of my real answer \(12 words verbatim\): train asks ([\d.]+)% \(n=(\d+)\), "
                         r"never-seen asks ([\d.]+)% \(n=(\d+)\), gap ([+-][\d.]+)%", line)
            if m:
                memo.append(dict(step=text, recall_train=float(m.group(1)) / 100, n_train=int(m.group(2)),
                                 recall_never_seen=float(m.group(3)) / 100, n_never_seen=int(m.group(4)),
                                 gap=float(m.group(5)) / 100, gate="gap at most 10%", source=log))
            m = re.match(r"copied 12\+ words from its own prompt: train ([\d.]+)%, never-seen ([\d.]+)%", line)
            if m and memo:
                memo[-1].update(copied_prompt_train=float(m.group(1)) / 100, copied_prompt_never_seen=float(m.group(2)) / 100)
            m = re.match(r"memorization: (PASS|FAIL)", line)
            if m and memo:
                memo[-1]["verdict"] = m.group(1)
            m = re.match(r"regurgitation: (\d+) of (\d+) answers repeat someone else's words verbatim(?:; (\d+) more quote)?", line)
            if m:
                regurg.append(dict(step=text, answers_repeating_others=int(m.group(1)), answers_checked=int(m.group(2)),
                                   quoting_own_prompt_not_counted=int(m.group(3)) if m.group(3) else None, source=log))
            m = re.match(r"voice score AUC on real val answers \((\d+) mine vs (\d+) classmates'\): ([\d.]+)\s+(PASS|FAIL)", line)
            if m:
                voice.append(dict(step=text, mine=int(m.group(1)), classmates=int(m.group(2)), auc=float(m.group(3)),
                                  verdict=m.group(4), gate="AUC at least 0.80", source=log))
            m = re.match(r"suggested --voice-gate for train_dpo.py: (-?[\d.]+)", line)
            if m and voice:
                voice[-1]["tenth_percentile_of_my_scores"] = float(m.group(1))
    # Session 1 scored both adapters in one step: B first (speaker tags), then A (adapter vs base).
    s1 = [v for v in voice if v["source"] == LOG_S1]
    for v, label in zip(s1, ("1B variant B, no class context (tag contrast)", "1B variant A, no class context (adapter vs base)")):
        v["model"] = label
    for v in voice:
        if "model" not in v:
            m = re.match(r"\[(1b|7b)\] ([AB])", v["step"])
            v["model"] = f"{m.group(1).upper()} variant {m.group(2)} (tag contrast)"
    for row in drift + memo:
        m = re.match(r"\[(1b|7b)\] ([AB]): (.*)", row["step"])
        row["size"], row["variant"] = m.group(1).upper(), m.group(2)
        tag = re.search(r"\[(\w+)\]", m.group(3))
        row["dpo_setting"] = (tag.group(1) if tag else ("fix" if "fixed model" in m.group(3) else
                              ("after plain DPO" if "after DPO" in m.group(3) else "after SFT")))
    write_csv("drift.csv", drift, "the length gate on each model's answers to never-seen asks; the 1B rows are the DPO sweep")
    write_csv("memorization.csv", memo, "12-word verbatim recall of my real answer: asks it trained on vs asks it never saw")
    write_csv("regurgitation.csv", regurg, "answers containing any 12-word run of a classmate's or professor's words")
    write_csv("voice_auc.csv", voice, "does the voice score rank my real held-out answers above classmates'?")


# ----------------------------------------------------------------------------- 4. habits, length

def habits():
    rows, four = [], []
    val = read_jsonl(BG / "data/sft/val.jsonl")
    mates = read_jsonl(BG / "data/sft_classmates/val.jsonl")
    sets = {("Me (real answers)", "all answers"): [v["completion"][0]["content"] for v in val],
            ("Me (real answers)", "spoken"): [v["completion"][0]["content"] for v in val if v["source"] == "class_turn"],
            ("Classmates (real answers)", "spoken"): [m["completion"][0]["content"] for m in mates]}
    src = {k: "data/sft/val.jsonl" for k in sets}
    src[("Classmates (real answers)", "spoken")] = "data/sft_classmates/val.jsonl"
    files = {"7B SFT-A": "A-val.jsonl", "7B SFT-B": "B-val.jsonl",
             "7B SFT+DPO-A": "A-val-dpobest.jsonl", "7B SFT+DPO-B": "B-val-dpobest.jsonl"}
    for model, name in files.items():
        gen = read_jsonl(BG / GEN / name)
        sets[(model, "all answers")] = [s for g in gen for s in g["samples"]]
        sets[(model, "spoken")] = [s for g in gen if g["source"] == "class_turn" for s in g["samples"]]
        src[(model, "all answers")] = src[(model, "spoken")] = f"{GEN}/{name} (2 sampled answers per ask, retrieval on)"
    for (who, scope), texts in sets.items():
        rows.append(dict(who=who, scope=scope, texts=len(texts), words=sum(n_words(t) for t in texts),
                         **{f"{k} per 1,000 words": r(per_1000(p, texts), 1) for k, p in HABITS.items()},
                         source=src[(who, scope)] + "; recomputed"))
    write_csv("habits.csv", rows, "verbal habits per 1,000 words: me, classmates and each 7B model's sampled answers")

    plain = {"7B SFT-A": "A-val-plain.jsonl", "7B SFT-B": "B-val-plain.jsonl",
             "7B SFT+DPO-A": "A-val-dpobest-plain.jsonl", "7B SFT+DPO-B": "B-val-dpobest-plain.jsonl"}
    losses = {row["model"]: row["mean_loss"] for row in csv.DictReader(open(OUT / "validation_loss.csv")) if row["scope"] == "spoken"}
    for model, name in plain.items():
        gen = [g for g in read_jsonl(BG / GEN / name) if g["source"] == "class_turn"]
        samples = [s for g in gen for s in g["samples"]]
        done = [f for g in gen for f in g.get("finished", [True] * len(g["samples"]))]
        mine = [g["real"] for g in gen]
        four.append(dict(model=model, spoken_loss=losses[model], spoken_answers_for_loss=618,
                         answers_for_length=len(gen),
                         median_words=st.median(n_words(t) for t in samples), my_median_words=st.median(n_words(t) for t in mine),
                         length_vs_mine=r(st.median(n_words(t) for t in samples) / st.median(n_words(t) for t in mine), 2),
                         cut_off_share=r(1 - sum(done) / len(done), 3),
                         source=f"{GEN}/{name} (1 sampled answer per ask, no retrieval); recomputed"))
    write_csv("four_models_spoken.csv", four,
              "the four 7B models on my held-out spoken answers: loss, answer length against mine, share cut off at 256 tokens")


def temperature():
    path = BG / "runs/temp-test-dpobest-B.json"
    data = json.load(open(path))
    temps = sorted(data)
    sets = {"Me (real answers)": [x["real"] for x in data[temps[0]]], **{f"temperature {t}": [x["text"] for x in data[t]] for t in temps}}
    words = lambda t: WORD.findall(t.lower())
    n = min(sum(len(words(x)) for x in ts) for ts in sets.values())
    rows = []
    for who, texts in sets.items():
        flat = [w for x in texts for w in words(x)][:n]
        row = dict(who=who, asks=len(texts), **{f"{k} per 1,000 words": r(per_1000(p, texts), 1) for k, p in HABITS.items()},
                   distinct_word_share=r(len(set(flat)) / len(flat), 3), words_compared=n,
                   median_words=st.median(len(x.split()) for x in texts),
                   answers_in_a_loop=sum(bool(LOOP.search(x.lower())) for x in texts),
                   cut_off_at_256_tokens=None if who.startswith("Me") else sum(bool(x["cut"]) for x in data[who.split()[-1]]),
                   source="runs/temp-test-dpobest-B.json (8-bit DPO-B, the same 40 held-out spoken asks); recomputed")
        rows.append(row)
    write_csv("temperature_test.csv", rows, "one sampled answer per ask at each temperature, top-p 0.95, up to 256 tokens")


# ----------------------------------------------------------------------------- 5. context test

def context():
    base = json.load(open(BG / GEN / "context-test.json"))
    extra = {"full-tag": json.load(open(BG / GEN / "context-test-fulltag.json")),
             "full-pcw": json.load(open(BG / GEN / "context-test-fullpcw.json"))}
    variants = dict(base["variants"], **extra)
    order = {"window": "the prompt exactly as trained", "tail": "+ the last 2,500 tokens of the class",
             "full": "+ the whole class so far, before the ask", "full-top": "+ the whole class so far, at the very top",
             "full-tag": "full, with the voice tag repeated before the answer",
             "full-pcw": "full, with all of my pre-class work"}
    rows = []
    for name, what in order.items():
        v = variants[name]
        ci = v.get("ci95") or [None, None]
        rows.append(dict(variant=name, prompt=what, answers=base["answers"], classes=base["classes"],
                         loss=r(v["loss"]), loss_vs_window=r(v.get("loss_vs_window")), ci95_low=r(ci[0]), ci95_high=r(ci[1]),
                         better_than_window_share=r(v.get("better_on_share"), 3),
                         prompt_tokens_median=v.get("prompt_tokens_median"),
                         fits_4096_window_share=r(v.get("fits_sliding_window"), 3),
                         median_length_vs_mine=r(v.get("length_vs_mine"), 2), cut_off_share=r(v.get("cut_off_share"), 3),
                         answers_in_a_loop=v.get("loops"), tried_another_speaker=v.get("transcript_breaks"),
                         content_word_overlap=r(v.get("content_overlap"), 3),
                         content_word_overlap_unrelated_answer=r(v.get("content_overlap_other_answer"), 3),
                         closer_in_meaning_to_my_answer_share=r(v.get("meaning_closer_to_mine"), 3),
                         **{f"{k} per 1,000 words": r(x, 1) for k, x in v["habits_per_1000"].items()},
                         verdict=(v.get("decision") or {}).get("verdict", "control"),
                         source=f"{GEN}/context-test*.json (618 held-out spoken answers, 84 classes)"))
    rows.append(dict(variant="me", prompt="my real answers", answers=base["answers"], classes=base["classes"],
                     **{f"{k} per 1,000 words": r(x, 1) for k, x in base["habits_mine_per_1000"].items()},
                     source=f"{GEN}/context-test.json"))
    write_csv("context_test.csv", rows, "the trained model under six prompt layouts; loss differences are paired against the window")
    by = []
    for bin_name, b in base["by_length"].items():
        for name, v in b["variants"].items():
            by.append(dict(prompt_plus_answer_tokens=bin_name, answers=b["answers"], classes=b["classes"], variant=name,
                           loss_vs_window=r(v["loss_vs_window"]), ci95_low=r(v["ci95"][0]), ci95_high=r(v["ci95"][1]),
                           source=f"{GEN}/context-test.json"))
        t = extra["full-tag"]["by_length"][bin_name]
        by.append(dict(prompt_plus_answer_tokens=bin_name, answers=t["answers"], classes=t["classes"], variant="full-tag",
                       loss_vs_window=r(t["loss_vs_window"]), ci95_low=r(t["ci95"][0]), ci95_high=r(t["ci95"][1]),
                       source=f"{GEN}/context-test-fulltag.json"))
    write_csv("context_by_length.csv", by, "the same comparison by length of the whole-class prompt plus answer")
    w = extra["full-pcw"]["where_it_changed"]
    write_csv("context_pcw.csv", [dict(
        answers_whose_prompt_changed=w["answers"], classes=w["classes"], loss_vs_full=r(w["loss_vs_full"]),
        ci95_low=r(w["ci95"][0]), ci95_high=r(w["ci95"][1]), better_than_full_share=r(w["better_than_full_on"], 3),
        note="all of my pre-class work against its first 300 words; no version removed it",
        source=f"{GEN}/context-test-fullpcw.json")], "does more of my pre-class work in the prompt help?")
    cc = json.load(open(BG / GEN / "context-crosscheck.json"))
    write_csv("context_crosscheck.csv", [dict(prompts=g, items=v["items"], mean_abs_gap=r(v["mean_abs_diff"]),
                                              mean_signed_gap=r(v["mean_diff"]), largest_gap=r(v["max_abs_diff"]),
                                              passed=v["passed"], limit_mean_abs=cc["limit"], limit_signed=cc["bias_limit"],
                                              source=f"{GEN}/context-crosscheck.json") for g, v in cc["groups"].items()],
              "vLLM against plain Transformers on the same prompts (difference in loss)")


# ----------------------------------------------------------------------------- 6. data, LoRA size

def data_counts():
    stats = json.load(open(BG / "data/stats.json"))
    rows = []
    names = {"class_turn": "spoken (class turns)", "pcw": "pre-class work", "poll": "polls"}
    for split in ("train", "val", "test"):
        mine = read_jsonl(BG / f"data/sft/{split}.jsonl")
        row = dict(split={"train": "train", "val": "validation", "test": "test"}[split],
                   classes_with_transcripts=stats["transcripts"][split]["classes"],
                   classes_with_my_examples=len({m["class_id"] for m in mine}),
                   classes_with_my_spoken_answers=len({m["class_id"] for m in mine if m["source"] == "class_turn"}),
                   my_examples=len(mine))
        for key, label in names.items():
            row[f"my {label}"] = stats["sft"][split][key]["examples"]
            row[f"my {label}, words"] = stats["sft"][split][key]["answer_words"]
        row["my spoken prompts that carry my pre-class work"] = sum(
            "\nMy pre-class work:" in "\n" + m["prompt"][0]["content"] for m in mine if m["source"] == "class_turn")
        row["classmates' turns (variant B)"] = stats["sft_classmates"][split]["class_turn"]["examples"]
        row["source"] = "data/stats.json; class counts from data/sft/*.jsonl"
        rows.append(row)
    write_csv("data_counts.csv", rows, "what the model was trained and evaluated on, by split (whole classes)")
    write_csv("data_filters.csv", [dict(what=k.replace("_", " "), count=v, source="data/stats.json") for k, v in stats["counts"].items()],
              "counts logged while the examples were built")


def lora_params(runs):
    """LoRA's size from the base model's public config: each adapted Linear(d_in, d_out) gains
    r * (d_in + d_out) numbers."""
    rows = []
    cfgs = sorted(Path("~/.cache/huggingface/hub/models--allenai--Olmo-3-1025-7B/snapshots").expanduser().glob("*/config.json"))
    logged = next((x for x in runs if x["size"] == "7B" and x.get("trainable_params")), None)
    if cfgs:
        c = json.load(open(cfgs[0]))
        d, inter, layers, rank = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"], 16
        attn, mlp = 4 * rank * (d + d), 3 * rank * (d + inter)
        total = layers * (attn + mlp)
        rows += [dict(part="attention: q, k, v, o projections", matrices_per_block=4, lora_numbers_per_block=attn, share=r(attn / (attn + mlp), 3)),
                 dict(part="MLP: gate, up, down projections", matrices_per_block=3, lora_numbers_per_block=mlp, share=r(mlp / (attn + mlp), 3)),
                 dict(part=f"all {layers} blocks ({7 * layers} adapters)", matrices_per_block=7, lora_numbers_per_block=attn + mlp,
                      total_lora_numbers=total, logged_trainable_params=logged and logged["trainable_params"],
                      logged_all_params=logged and logged["all_params"],
                      trainable_share=r(logged["trainable_params"] / logged["all_params"], 5) if logged else None)]
        for row in rows:
            row.update(hidden_size=d, mlp_width=inter, blocks=layers, rank=rank,
                       sliding_window=c.get("sliding_window"), vocab_size=c.get("vocab_size"),
                       source="allenai/Olmo-3-1025-7B config.json; r = 16 from brady-gpt/common.py; logged counts from " + LOG_S2)
    write_csv("lora_params.csv", rows, "where LoRA's trainable numbers sit")


def training_settings():
    """The settings the equations use, read from the training code rather than from memory."""
    def grab(rel, pattern, cast=str):
        m = re.search(pattern, (BG / rel).read_text(), re.S)
        return cast(m.group(1)) if m else None

    lora = ast.literal_eval(grab("common.py", r"\nLORA = (\{.*?\})\n"))
    sampling = ast.literal_eval(grab("generate.py", r"\nSAMPLING = (\{.*?\})\n"))
    one = dict(re.findall(r'one_model (1b|7b) \S+ (\S+ \S+)', (BG / "pod/run_v2.sh").read_text()))
    rows = [
        ("LoRA rank r", lora["r"], "common.py LORA"), ("LoRA alpha", lora["lora_alpha"], "common.py LORA"),
        ("LoRA dropout", lora["lora_dropout"], "common.py LORA"), ("LoRA target modules", lora["target_modules"], "common.py LORA"),
        ("my examples: copies in training", grab("common.py", r"\nMY_REPEATS = (\d+)", int), "common.py"),
        ("classmates' examples: copies in training (variant B)", grab("common.py", r"\nCLASSMATE_REPEATS = (\d+)", int), "common.py"),
        ("extra copy when graded at least this many SDs above that grader's mean", grab("common.py", r"\nGRADE_BONUS_Z = ([\d.]+)", float), "common.py"),
        ("max sequence length, tokens", grab("common.py", r"\nMAX_LENGTH = (\d+)", int), "common.py"),
        ("SFT examples per optimizer step", grab("common.py", r"\nEFFECTIVE_BATCH = (\d+)", int), "common.py"),
        ("SFT learning rate, 1B", one.get("1b", " ").split()[0], "pod/run_v2.sh"), ("SFT learning rate, 7B", one.get("7b", " ").split()[0], "pod/run_v2.sh"),
        ("SFT schedule", grab("train_sft.py", r'lr_scheduler_type="(\w+)"'), "train_sft.py"),
        ("SFT warm-up share of steps", grab("train_sft.py", r"warmup_steps=([\d.]+)", float), "train_sft.py"),
        ("SFT epochs (my examples already repeat)", grab("train_sft.py", r'"--epochs", type=float, default=([\d.]+)', float), "train_sft.py"),
        ("SFT validation every N steps; the lowest validation loss is kept", grab("train_sft.py", r"eval_steps=(\d+)", int), "train_sft.py"),
        ("DPO learning rate, 1B", one.get("1b", " ").split()[-1], "pod/run_v2.sh"), ("DPO learning rate, 7B", one.get("7b", " ").split()[-1], "pod/run_v2.sh"),
        ("DPO beta", grab("train_dpo.py", r'"--beta", type=float, default=([\d.]+)', float), "train_dpo.py"),
        ("DPO loss on the final models", "sigmoid_norm + sft", "pod log step lines: --loss sigmoid_norm --sft-weight 1"),
        ("DPO weight of the SFT term", grab("train_dpo.py", r'"--sft-weight", type=float, default=([\d.]+)', float), "train_dpo.py"),
        ("DPO pairs per optimizer step", grab("train_dpo.py", r"per_device_train_batch_size=(\d+)", int) * grab("train_dpo.py", r"gradient_accumulation_steps=(\d+)", int), "train_dpo.py"),
        ("DPO warm-up share of steps", grab("train_dpo.py", r"warmup_steps=([\d.]+)", float), "train_dpo.py"),
        ("SPIN: my answers shorter than this many words are skipped", grab("train_dpo.py", r"\nSPIN_MIN_WORDS = (\d+)", int), "train_dpo.py"),
        ("sampling temperature", sampling["temperature"], "generate.py SAMPLING"), ("sampling top-p", sampling["top_p"], "generate.py SAMPLING"),
        ("max new tokens per answer", sampling["max_new_tokens"], "generate.py SAMPLING"),
        ("memorization gate: verbatim window, words", grab("eval_memorization.py", r"\nWINDOW = (\d+)", int), "eval_memorization.py"),
        ("memorization gate: largest allowed gap", grab("eval_memorization.py", r"\nMAX_GAP = ([\d.]+)", float), "eval_memorization.py"),
        ("drift gate: median length within this fraction of mine", grab("eval_drift.py", r"\nLENGTH_BAND = ([\d.]+)", float), "eval_drift.py"),
        ("drift gate: largest share cut off", grab("eval_drift.py", r"\nMAX_CUT = ([\d.]+)", float), "eval_drift.py"),
        ("voice gate: smallest AUC", grab("voice_score.py", r"\nAUC_GATE = ([\d.]+)", float), "voice_score.py"),
    ]
    write_csv("training_settings.csv", [dict(setting=s, value=v, source="brady-gpt/" + src) for s, v, src in rows],
              "settings read from the training code")


# ----------------------------------------------------------------------------- 7. prose-only numbers

def from_prose():
    doc = "private write-up 'Minerva-GPT: how the model was built' (3 Nov 2026)"
    rows = [
        ("word-mix distance to me, SFT-A (lower = closer)", 31.7, doc), ("word-mix distance to me, SFT-B", 30.0, doc),
        ("word-mix distance to me, DPO-A", 30.7, doc), ("word-mix distance to me, DPO-B", 27.8, doc),
        ("blind picks won by DPO-B", "11 of 16", doc), ("blind picks won by SFT-B against DPO-B", "2 of 7", doc),
        ("blind picks won by DPO-A against DPO-B", "3 of 9", doc),
        ("8-bit copy on the Mac: loss on 300 held-out spoken answers", 2.6701, doc),
        ("full model on the same 300 answers", 2.6701, doc),
        ("8-bit minus full, per token (95% -0.0006 to +0.0004)", -0.0001, doc),
        ("grade model: Spearman with professors' grades (152 answers)", 0.24, doc),
        ("content words shared with my real answer", "6.7%", doc), ("content words shared with an unrelated answer of mine", "1.7%", doc),
        ("answers closer in meaning to my real answer than to an unrelated one", "80%", doc),
        ("B makes the median held-out answer about this many times more likely than A", 1.9, doc),
        ("context-test blind picks so far (full / window / tail)", "2 / 2 / 0 of 4 screens", "brady-gpt/NEXT_SESSION.md"),
    ]
    write_csv("from_prose.csv", [dict(what=w, value=v, source=s, recomputed=False) for w, v, s in rows],
              "numbers that exist only in prose; not recomputed here")


WRITTEN: dict = {}


def main():
    runs = learning_curves()
    checks = validation()
    gates()
    habits()
    temperature()
    context()
    data_counts()
    lora_params(runs)
    training_settings()
    from_prose()
    manifest = {"built_from": str(BG).replace(str(Path.home()), "~"), "files": WRITTEN,
                "logged_vs_recomputed_mean_loss": checks,
                "privacy": "aggregates only: no text, names, class ids or answer ids"}
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for name, info in WRITTEN.items():
        print(f"{name:28s} {info['rows']:5d} rows")
    print("logged vs recomputed:", checks)


if __name__ == "__main__":
    main()
