"""On the MAC: turn the pod's outputs into results (Pipeline 2, 3 Dec 2026).

    cd ~/ai_lab/experiments/brady-gpt
    uv run python ~/cs156-ml/pipeline2/pod/analyze.py test    # today's short run
    uv run python ~/cs156-ml/pipeline2/pod/analyze.py like    # the "like" check, once pulled
    uv run python ~/cs156-ml/pipeline2/pod/analyze.py val     # the validation stage (not run today)

Reads pipeline2/private/pod/{jobs,out} and the local data; writes to pipeline2/private/pod/results:
    test_summary.json, like_summary.json, val_summary.json   aggregates only: no text, no ids. These
                                                             are the files to copy to pipeline2/results/.
    final_config.json (val only)                             the configuration the rules below choose
    rank/<model>__<system>.jsonl                             answers for rank_server.py: class text, private

RULES of the validation stage, fixed before any result (also in PREREG.md):
  1. Prompt: `full`; `full_retr2` only if its paired loss difference against `full` has a 95%
     interval entirely below 0.
  2. Temperature: 1.0, unless on the chosen prompt at bias 0 it gives more looping answers or more
     cut-off answers than 0.8 by more than 2 points of answers.
  3. "like" bias: the grid value whose "like" rate per 1,000 words is closest to mine on the same
     asks, at the chosen prompt and temperature; a tie goes to the value nearer 0. If a bias of
     -100 does not remove every "like", the bias is not being applied and the choice is 0.
The test stage chooses nothing: its configuration is declared before it runs (PREREG.md).

Every loss comparison is paired answer by answer, with a 95% interval from resampling whole
classes (eval_context.class_bootstrap). Prints numbers only, never text.
"""

import argparse
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

import p2lib

RULES = {"prompt": "full; full_retr2 only if its paired loss difference against full has a 95% interval entirely below 0",
         "temperature": "1.0 unless it gives more loops or cut-offs than 0.8 by more than 2 points of answers",
         "like_bias": "the grid value whose 'like' rate is closest to mine on the same asks; tie -> nearer 0; "
                      "0 if a bias of -100 leaves any 'like'"}
LOOP_MARGIN = 0.02
EMBEDDERS = ("BAAI/bge-small-en-v1.5", "BAAI/bge-large-en-v1.5")


def load(work, name):
    meta = json.loads((work / "jobs" / f"{name}.meta.json").read_text())["items"]
    out_path = work / "out" / f"{name}.out.json"
    if not out_path.exists():
        sys.exit(f"no {out_path}: pull the results first (bash pull.sh HOST PORT)")
    out = json.loads(out_path.read_text())
    if len(meta) != len(out):
        sys.exit(f"{name}: {len(out)} results for {len(meta)} items. The jobs here are not the ones the pod ran.")
    return meta, out


def losses(meta, out, voice=False):
    """{(variant, eos): {row: loss}} from a scoring job. The voice-score items (variants voice_*)
    are a separate table: classmates' rows are numbered in their own file."""
    table = {}
    for m, x in zip(meta, out):
        if m["variant"].startswith("voice_") == voice:
            table.setdefault((m["variant"], m["eos"]), {})[m["row"]] = -x
    return table


def paired(ec, a, b, class_of, rows=None):
    """a minus b on the rows both have (negative = a predicts my words better)."""
    rows = [r for r in (rows if rows is not None else sorted(a)) if r in a and r in b]
    if not rows:
        return None
    d = [a[r] - b[r] for r in rows]
    lo, hi = ec.class_bootstrap(d, [class_of[r] for r in rows])
    moved = sum(x != 0 for x in d)
    return {"answers": len(rows), "classes": len({class_of[r] for r in rows}), "loss_a": st.mean(a[r] for r in rows),
            "loss_b": st.mean(b[r] for r in rows), "difference": st.mean(d), "ci95": [lo, hi],
            "a_better_on_share": sum(x < 0 for x in d) / max(1, moved)}


class Meaning:
    """Share of answers closer in meaning to my real answer than to an unrelated answer of mine,
    with each sentence encoder that is on this Mac."""

    def __init__(self, common, skip=False):
        self.models, self._real = {}, {}
        if skip:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as e:  # noqa: BLE001 - optional
            print(f"(meaning similarity skipped: {e.__class__.__name__})")
            return
        for name in EMBEDDERS:
            try:
                device = "cpu" if "small" in name else common.device()  # bge-small on cpu, as eval_context.py does
                self.models[name.split("/")[-1]] = SentenceTransformer(name, device=device, local_files_only=True)
            except Exception:  # noqa: BLE001 - not downloaded here
                print(f"(no {name} on this Mac: meaning similarity without it)")

    def closer(self, texts, real, other):
        out = {}
        for name, model in self.models.items():
            key = (name, tuple(real))
            if key not in self._real:
                self._real[key] = model.encode(list(real), normalize_embeddings=True, batch_size=64)
            r = self._real[key]
            e = model.encode(texts, normalize_embeddings=True, batch_size=64)
            out[name] = float(((e * r).sum(1) > (e * r[other]).sum(1)).mean())
        return out


def unrelated(n):
    """For each answer, the position of another answer to compare against: eval_context.py's draw."""
    rng = random.Random(0)
    return [(i + rng.randrange(1, n)) % n for i in range(n)] if n > 1 else [0]


def generation(ec, meaning, answers, real):
    """Aggregates over one system's generated answers. answers: [[text, finished, stopped?]] in ask
    order; real: my answers to the same asks, in the same order."""
    texts = [a[0] for a in answers]
    n, other = len(texts), unrelated(len(texts))
    mine = {h: ec.per_1000(p, real) for h, p in ec.HABITS.items()}
    words, my_words = [len(t.split()) for t in texts], [len(t.split()) for t in real]
    res = {"answers": n,
           "habits_per_1000": {h: ec.per_1000(p, texts) for h, p in ec.HABITS.items()}, "habits_mine_per_1000": mine,
           "median_words": st.median(words), "median_words_mine": st.median(my_words),
           "length_vs_mine": st.median(words) / max(1.0, st.median(my_words)), "mean_words": st.mean(words),
           "cut_off_share": sum(not a[1] for a in answers) / n,
           "loops_share": sum(bool(ec.LOOP.search(t.lower())) for t in texts) / n,
           "stop_rule_share": sum(bool(len(a) > 2 and a[2]) or bool(ec.BREAK.match(a[0])) for a in answers) / n,
           "empty_share": sum(not t.strip() for t in texts) / n,
           "content_overlap": st.mean(ec.f1(ec.content_words(t), ec.content_words(r)) for t, r in zip(texts, real)),
           "content_overlap_other_answer": st.mean(ec.f1(ec.content_words(t), ec.content_words(real[o]))
                                                   for t, o in zip(texts, other))}
    closer = meaning.closer(texts, real, other) if meaning else {}
    if closer:
        res["meaning_closer_to_mine"] = closer
    return res


def auc_ci(pos, neg, pos_classes, neg_classes, reps=1000, seed=0):
    """AUC of `pos` scores over `neg` scores (the chance that one of pos outscores one of neg), with
    a 95% interval from resampling whole classes."""
    from sklearn.metrics import roc_auc_score

    if not pos or not neg:
        return None
    value = float(roc_auc_score([1] * len(pos) + [0] * len(neg), list(pos) + list(neg)))
    by = {}
    for x, c in zip(pos, pos_classes):
        by.setdefault(c, ([], []))[0].append(x)
    for x, c in zip(neg, neg_classes):
        by.setdefault(c, ([], []))[1].append(x)
    groups, rng, draws = list(by.values()), random.Random(seed), []
    for _ in range(reps):
        a, b = [], []
        for g in (rng.choice(groups) for _ in groups):
            a += g[0]
            b += g[1]
        if a and b:
            draws.append(float(roc_auc_score([1] * len(a) + [0] * len(b), a + b)))
    draws.sort()
    ci = [draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]] if len(draws) >= 40 else None
    return {"value": value, "ci95": ci, "n": [len(pos), len(neg)], "classes": len(groups)}


def text_classifier():
    """Character n-grams (2-4, within word boundaries) into a logistic regression."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2),
                         LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))


def detector_auc(texts, real, classes):
    """Can a classifier tell a system's answers from my real answers to the same asks? Scores are
    out of fold, 5 folds grouped by class. 0.5 = it cannot; near 1 = the system is easy to spot."""
    from sklearn.model_selection import GroupKFold

    if len(set(classes)) < 5:
        return None
    X, y, g = list(texts) + list(real), [1] * len(texts) + [0] * len(real), list(classes) + list(classes)
    scores = [0.0] * len(X)
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        clf = text_classifier().fit([X[i] for i in tr], [y[i] for i in tr])
        for i, v in zip(te, clf.decision_function([X[i] for i in te])):
            scores[i] = float(v)
    return auc_ci(scores[:len(texts)], scores[len(texts):], classes, classes)


class SoundsLikeMe:
    """A classifier trained on TRAIN-split real answers, mine against classmates' (a seeded draw of
    three of theirs per one of mine), then applied to held-out text: P(me)."""

    def __init__(self, common, data):
        self.clf = None
        mine_path, theirs_path = data / "sft/train.jsonl", data / "sft_classmates/train.jsonl"
        if not (mine_path.exists() and theirs_path.exists()):
            return
        mine = [r["completion"][0]["content"] for r in common.read_jsonl(mine_path) if r["source"] == "class_turn"]
        theirs = [r["completion"][0]["content"] for r in common.read_jsonl(theirs_path)]
        theirs = random.Random(0).sample(theirs, min(len(theirs), 3 * len(mine)))
        if len(mine) < 20 or len(theirs) < 20:
            return
        self.train = [len(mine), len(theirs)]
        self.clf = text_classifier().fit(mine + theirs, [1] * len(mine) + [0] * len(theirs))

    def p(self, texts):
        return [float(x) for x in self.clf.predict_proba(list(texts))[:, 1]]

    def summary(self, texts):
        p = self.p(texts)
        return {"mean_p_me": st.mean(p), "share_called_me": sum(x > 0.5 for x in p) / len(p), "n": len(p)}


def setup(args, split):
    p2lib.brady_gpt()
    import common
    import eval_context as ec

    rows = common.read_jsonl((args.data or common.DATA) / f"sft/{split}.jsonl")
    return common, ec, rows, {i: r["class_id"] for i, r in enumerate(rows)}


def by_ask(meta, out, key):
    """{key(meta): [(k, row, answer)] sorted by ask} from a generation job."""
    cells = {}
    for m, o in zip(meta, out):
        cells.setdefault(key(m), []).append((m["k"], m["row"], o[0]))
    return {c: sorted(v, key=lambda x: x[0]) for c, v in cells.items()}


# ----------------------------------------------------------------------------- like


def ratio_bootstrap(expected, actual, classes, reps=2000, seed=0):
    """expected / actual over all answers, with a 95% interval resampling whole classes."""
    by_class = {}
    for e, a, c in zip(expected, actual, classes):
        s = by_class.setdefault(c, [0.0, 0.0])
        s[0] += e
        s[1] += a
    groups, rng = list(by_class.values()), random.Random(seed)
    ratio = lambda g: sum(x[0] for x in g) / max(1.0, sum(x[1] for x in g))  # noqa: E731
    draws = sorted(ratio([rng.choice(groups) for _ in groups]) for _ in range(reps))
    return ratio(groups), draws[int(0.025 * reps)], draws[int(0.975 * reps) - 1]


def analyze_like(args):
    found = sorted((args.work / "out").glob("like_check_*.json"))
    if not found:
        print("no like_check_*.json in out/ yet")
        return None
    res = {}
    for path in found:
        d = json.loads(path.read_text())
        _, _, _, class_of = setup(args, d["split"])
        per = d["per_answer"]
        classes = [class_of[i] for i in per["row"]]
        like = ratio_bootstrap(per["expected_like"], per["actual_like"], classes)
        think = ratio_bootstrap(per["expected_think_after_I"], per["actual_think_after_I"], classes)
        res[d["model"]] = r = {
            "backend": d["backend"], "split": d["split"], "answers": d["answers"], "classes": len(set(classes)),
            "mean_loss": d["mean_loss"], "like_per_1000_tokens": d["like_per_1000_tokens"],
            "like_per_1000_words": d["like_per_1000_words"],
            "like_expected_over_actual": {"ratio": like[0], "ci95": [like[1], like[2]]},
            "think_after_I_expected_over_actual": {"ratio": think[0], "ci95": [think[1], think[2]]},
            "think_given_I": d["think_given_I"]}
        print(f"{d['model']:12s} 'like' per 1,000 answer tokens: expected {r['like_per_1000_tokens']['expected']:.1f}, "
              f"actual {r['like_per_1000_tokens']['actual']:.1f}; expected / actual {like[0]:.2f} "
              f"(95% {like[1]:.2f} to {like[2]:.2f}); 'think' after 'I' {think[0]:.2f} ({think[1]:.2f} to {think[2]:.2f})")
    p2lib.save_json(args.work / "results" / "like_summary.json", res, indent=1)
    print(f"wrote {args.work / 'results' / 'like_summary.json'}")
    return res


# ----------------------------------------------------------------------------- val


def analyze_val(args):
    common, ec, rows, class_of = setup(args, "val")
    model = p2lib.VAL_MODEL
    meta, out = load(args.work, f"val_score_{model}")
    L = {v: t for (v, _), t in losses(meta, out).items()}
    spoken = sorted(L["window"])
    report = {"model": model, "answers": len(spoken), "classes": len({class_of[r] for r in spoken}), "rules": RULES,
              "loss": {v: {"answers": len(t), "loss": st.mean(t.values())} for v, t in sorted(L.items())}}
    pairs = [("full", "window"), ("window_retr2", "window"), ("full_retr2", "full"),
             ("window_nopcw", "window"), ("full_nopcw", "full")]
    report["comparisons"] = {f"{a} minus {b}": paired(ec, L[a], L[b], class_of) for a, b in pairs if a in L and b in L}
    baseline = p2lib.brady_gpt() / "runs/perrow-7b.jsonl"
    if baseline.exists() and not args.data:
        runs = [p["losses"] for p in common.read_jsonl(baseline) if p["model"].endswith("final-dpobest-B")]
        if runs and len(runs[0]) == len(rows):
            gaps = [L["window"][r] - runs[0][r] for r in spoken]
            report["window_vs_earlier_transformers_run"] = {"mean_abs_diff": st.mean(abs(g) for g in gaps),
                                                            "mean_diff": st.mean(gaps), "max_abs_diff": max(abs(g) for g in gaps)}

    gmeta, gout = load(args.work, f"val_gen_{model}")
    cells = by_ask(gmeta, gout, lambda m: (m["variant"], m["temperature"], m["like_bias"]))
    meaning = Meaning(common, skip=args.no_meaning)
    grid = []
    for (kind, t, b), items in sorted(cells.items()):
        real = [rows[row]["completion"][0]["content"] for _, row, _ in items]
        use = meaning if (b in (0.0, p2lib.CHECK_BIAS) or args.meaning_everywhere) else None
        grid.append({"prompt": kind, "temperature": t, "like_bias": b, **generation(ec, use, [a for _, _, a in items], real)})
    report["generation"] = grid
    cell = lambda kind, t, b: next((g for g in grid if (g["prompt"], g["temperature"], g["like_bias"]) == (kind, t, b)), None)  # noqa: E731

    check = cell("full", p2lib.CHECK_TEMPERATURE, p2lib.CHECK_BIAS)
    applied = bool(check) and check["habits_per_1000"]["like"] == 0
    report["bias_check"] = {"asks": check["answers"] if check else 0,
                            "like_per_1000_at_minus_100": check["habits_per_1000"]["like"] if check else None,
                            "bias_applied": applied}

    retr = report["comparisons"].get("full_retr2 minus full")
    prompt = "full_retr2" if retr and retr["ci95"][1] < 0 else "full"
    hot, cool = cell(prompt, 1.0, 0.0), cell(prompt, 0.8, 0.0)
    temperature = 0.8 if (hot["loops_share"] - cool["loops_share"] > LOOP_MARGIN
                          or hot["cut_off_share"] - cool["cut_off_share"] > LOOP_MARGIN) else 1.0
    options = [g for g in grid if g["prompt"] == prompt and g["temperature"] == temperature and g["like_bias"] in p2lib.GRID_LIKE_BIAS]
    best = min(options, key=lambda g: (abs(g["habits_per_1000"]["like"] - g["habits_mine_per_1000"]["like"]), abs(g["like_bias"])))
    final = {"prompt": prompt, "temperature": temperature, "like_bias": best["like_bias"] if applied else 0.0}
    report["final_config"] = final
    report["final_config_why"] = {
        "prompt": retr and {"difference": retr["difference"], "ci95": retr["ci95"]},
        "temperature": {"loops_share": {"1.0": hot["loops_share"], "0.8": cool["loops_share"]},
                        "cut_off_share": {"1.0": hot["cut_off_share"], "0.8": cool["cut_off_share"]}},
        "like": {"mine_per_1000": best["habits_mine_per_1000"]["like"],
                 "by_bias": {str(g["like_bias"]): g["habits_per_1000"]["like"] for g in options}, "bias_applied": applied}}

    print(f"{report['answers']} validation spoken answers in {report['classes']} classes ({model})")
    for v, r in report["loss"].items():
        print(f"  loss {v:14s} {r['loss']:.4f}  ({r['answers']} answers)")
    for name, c in report["comparisons"].items():
        if c:
            print(f"  {name:28s} {c['difference']:+.4f} (95% {c['ci95'][0]:+.4f} to {c['ci95'][1]:+.4f}; {c['answers']} answers)")
    print(f"  bias check: 'like' per 1,000 at -100 = {report['bias_check']['like_per_1000_at_minus_100']}"
          + ("" if applied else "  !! the bias is NOT being applied"))
    for g in options:
        print(f"  {prompt} T={temperature} bias {g['like_bias']:+.2f}: like {g['habits_per_1000']['like']:.1f} per 1,000 "
              f"(mine {g['habits_mine_per_1000']['like']:.1f}), length {g['length_vs_mine']:.2f}x, loops {100 * g['loops_share']:.1f}%")
    print(f"final configuration by the rules: {final}")
    results = args.work / "results"
    p2lib.save_json(results / "val_summary.json", report, indent=1)
    p2lib.save_json(results / "final_config.json", {**final, "status": "proposed by analyze.py val from the rules in PREREG.md"}, indent=1)
    print(f"wrote {results / 'val_summary.json'} and final_config.json")
    if list((args.work / "out").glob("like_check_*.json")):
        analyze_like(args)


# ----------------------------------------------------------------------------- test


def analyze_test(args):
    common, ec, rows, class_of = setup(args, "test")
    manifest = json.loads((args.work / "jobs" / "test.manifest.json").read_text())
    final = manifest["final"]
    report = {"final_config": final, "embedder_for_fewshot": manifest.get("embedder"), "rows": len(rows),
              "classes": len(set(class_of.values())), "models": {}, "comparisons": {}, "generation": {}}
    L, V, cm_class, tokens = {}, {}, {}, {}
    for model in p2lib.MODELS:
        meta, out = load(args.work, f"test_score_{model}")
        L[model] = losses(meta, out)
        V[model] = losses(meta, out, voice=True)
        cm_class.update({m["row"]: m["class_id"] for m in meta if m["variant"].startswith("voice_cm")})
        tokens.update({m["row"]: m["n_answer"] for m in meta if m["eos"] and not m["variant"].startswith("voice_")})
        res = {}
        for (variant, eos), table in sorted(L[model].items()):
            entry = res.setdefault(variant, {"answers": len(table)})
            entry["loss" if eos else "loss_without_eos"] = st.mean(table.values())
            entry["perplexity" if eos else "perplexity_without_eos"] = math.exp(st.mean(table.values()))
            if eos:
                entry["loss_by_source"] = {s: st.mean(v for r, v in table.items() if rows[r]["source"] == s)
                                           for s in sorted({rows[r]["source"] for r in table})}
        for variant, entry in res.items():
            with_eos, without = L[model].get((variant, True)), L[model].get((variant, False))
            if with_eos and without:  # ln p(end of answer) = the answer's total with eos, minus its total without
                entry["mean_log_p_of_ending"] = st.mean(-with_eos[r] * tokens[r] + without[r] * (tokens[r] - 1) for r in with_eos)
        report["models"][model] = res
    ref = "dpobest-B"
    spoken = sorted(r for r in L[ref][("window", True)] if rows[r]["source"] == "class_turn")

    def compare(name, a, b, on=None):
        entry = {}
        for eos, label in ((True, "with_eos"), (False, "without_eos")):
            ta, tb = L[a[0]].get((a[1], eos)), L[b[0]].get((b[1], eos))
            if ta and tb:
                entry[label] = paired(ec, ta, tb, class_of, on)
        if entry:
            report["comparisons"][name] = entry

    for model in p2lib.MODELS:
        if model != ref:
            compare(f"{model} window minus {ref} window", (model, "window"), (ref, "window"))
            compare(f"{model} window minus {ref} window, spoken only", (model, "window"), (ref, "window"), spoken)
    compare(f"base fewshot8 minus {ref} window", ("base", "fewshot8"), (ref, "window"))
    compare("base fewshot8 minus base window", ("base", "fewshot8"), ("base", "window"))
    for variant in sorted({v for v, _ in L[ref]} - {"window"}):
        compare(f"{ref} {variant} minus {ref} window, spoken only", (ref, variant), (ref, "window"), spoken)

    # Voice score on test (PREREG.md): higher = more like me. B models: ln p under my tag minus under the
    # classmate tag (= loss under the classmate tag minus loss under mine). A: trained minus base.
    report["voice_auc"] = {}
    my_classes = [class_of[r] for r in spoken]
    for m in ("sft-B", "dpobest-B"):
        tag_c, cm_b, cm_c = (V[m].get((v, True)) for v in ("voice_me_tagC", "voice_cm_tagB", "voice_cm_tagC"))
        if tag_c and cm_b and cm_c:
            js = sorted(cm_b)
            report["voice_auc"][m] = auc_ci([tag_c[r] - L[m][("window", True)][r] for r in spoken],
                                            [cm_c[j] - cm_b[j] for j in js], my_classes, [cm_class[j] for j in js])
    a_cm, base_cm = V["dpobest-A"].get(("voice_cm_stored", True)), V["base"].get(("voice_cm_stored", True))
    if a_cm and base_cm:
        js = sorted(a_cm)
        report["voice_auc"]["dpobest-A minus base"] = auc_ci(
            [L["base"][("window", True)][r] - L["dpobest-A"][("window", True)][r] for r in spoken],
            [base_cm[j] - a_cm[j] for j in js], my_classes, [cm_class[j] for j in js])

    meaning = Meaning(common, skip=args.no_meaning)
    data = args.data or common.DATA
    slm = SoundsLikeMe(common, data)
    report["detector_auc"], report["sounds_like_me"] = {}, {}
    if slm.clf is not None:
        real_mine = [rows[r]["completion"][0]["content"] for r in spoken]
        theirs_path = data / "sft_classmates/test.jsonl"
        theirs = common.read_jsonl(theirs_path) if theirs_path.exists() else []
        js = sorted(cm_class) if cm_class else []
        real_theirs = [theirs[j]["completion"][0]["content"] for j in js if j < len(theirs)]
        report["sounds_like_me"] = {
            "trained_on": {"my_train_answers": slm.train[0], "classmates_train_answers": slm.train[1]},
            "my_real_test_answers": slm.summary(real_mine),
            "classmates_real_test_answers": slm.summary(real_theirs) if real_theirs else None,
            "validity_auc_on_real_test_answers": auc_ci(slm.p(real_mine), slm.p(real_theirs), my_classes,
                                                        [cm_class[j] for j in js if j < len(theirs)]) if real_theirs else None,
            "systems": {}}
    rank_dir = args.work / "results" / "rank"
    for model in p2lib.MODELS:
        meta, out = load(args.work, f"test_gen_{model}")
        for system, items in sorted(by_ask(meta, out, lambda m: m["variant"]).items()):
            idx = [row for _, row, _ in items]
            real = [rows[i]["completion"][0]["content"] for i in idx]
            answers = [a for _, _, a in items]
            report["generation"][f"{model} {system}"] = generation(ec, meaning, answers, real)
            texts = [x[0] for x in answers]
            report["detector_auc"][f"{model} {system}"] = detector_auc(texts, real, [class_of[i] for i in idx])
            if slm.clf is not None:
                report["sounds_like_me"]["systems"][f"{model} {system}"] = slm.summary(texts)
            common.write_jsonl(rank_dir / f"{model}__{system}.jsonl", [
                {"id": common.prompt_key(rows[i]["prompt"]), "class_id": rows[i]["class_id"], "source": rows[i]["source"],
                 "los": rows[i]["los"], "prompt": rows[i]["prompt"], "real": rows[i]["completion"][0]["content"],
                 "variant": f"{model} {system}", "samples": [a[0]], "finished": [a[1]]} for i, a in zip(idx, answers)])

    print(f"test: {len(rows)} answers in {report['classes']} classes; final configuration {final}")
    for model, res in report["models"].items():
        for variant, e in res.items():
            print(f"  {model:10s} {variant:10s} loss {e.get('loss', float('nan')):.4f}"
                  + (f"  without eos {e['loss_without_eos']:.4f}" if "loss_without_eos" in e else "") + f"  ({e['answers']} answers)")
    for name, entry in report["comparisons"].items():
        for label, c in entry.items():
            if c:
                print(f"  {name} [{label}]: {c['difference']:+.4f} (95% {c['ci95'][0]:+.4f} to {c['ci95'][1]:+.4f}; "
                      f"better on {100 * c['a_better_on_share']:.0f}% of {c['answers']})")
    for system, g in report["generation"].items():
        print(f"  {system:22s} like {g['habits_per_1000']['like']:.1f} (mine {g['habits_mine_per_1000']['like']:.1f}) per 1,000; "
              f"length {g['length_vs_mine']:.2f}x; cut off {100 * g['cut_off_share']:.0f}%; loops {100 * g['loops_share']:.1f}%; "
              f"stop rule {100 * g['stop_rule_share']:.0f}%")
    for name, v in report["voice_auc"].items():
        if v:
            print(f"  voice AUC {name}: {v['value']:.3f}" + (f" (95% {v['ci95'][0]:.3f} to {v['ci95'][1]:.3f})" if v["ci95"] else "")
                  + f"; {v['n'][0]} of mine vs {v['n'][1]} classmates'")
    for name, v in report["detector_auc"].items():
        if v:
            print(f"  detector AUC {name}: {v['value']:.3f}" + (f" (95% {v['ci95'][0]:.3f} to {v['ci95'][1]:.3f})" if v["ci95"] else ""))
    if report["sounds_like_me"]:
        k = report["sounds_like_me"]
        print(f"  sounds-like-me classifier: P(me) on my real test answers {k['my_real_test_answers']['mean_p_me']:.2f}"
              + (f", on classmates' {k['classmates_real_test_answers']['mean_p_me']:.2f}" if k["classmates_real_test_answers"] else ""))
        for name, v in k["systems"].items():
            print(f"    {name:22s} mean P(me) {v['mean_p_me']:.2f}; called me {100 * v['share_called_me']:.0f}%")
    p2lib.save_json(args.work / "results" / "test_summary.json", report, indent=1)
    print(f"wrote {args.work / 'results' / 'test_summary.json'} (aggregates) and rank/*.jsonl (class text: stays private)")
    if list((args.work / "out").glob("like_check_*.json")):
        analyze_like(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["val", "test", "like"])
    ap.add_argument("--data", type=Path, help="Brady-GPT data folder (default: its data/)")
    ap.add_argument("--work", type=Path, default=p2lib.WORK)
    ap.add_argument("--no-meaning", action="store_true", help="skip the sentence-encoder score")
    ap.add_argument("--meaning-everywhere", action="store_true", help="val: the meaning score for every grid cell, not only bias 0")
    args = ap.parse_args()
    {"val": analyze_val, "test": analyze_test, "like": analyze_like}[args.stage](args)


if __name__ == "__main__":
    main()
