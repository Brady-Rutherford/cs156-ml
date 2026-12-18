"""On the Mac: the head-to-head's numbers (plan 4C items 1-3) from the pulled results. No GPU.

    ../.venv/bin/python -m watson.analyze --run watson            # from pipeline3/

Reads private/runs/watson/out/<run>/scores.parquet (wgscore.py, brought back by pod/pull.sh) and
the generations/*.jsonl beside it
(wgsample.py) when present, the local data for the real answers and class ids (Brady-GPT's
data/sft/{train,test}.jsonl, Watson-GPT's sft/{train,test}.jsonl) and Pipeline 2's per-answer
losses (to check that this scorer reproduces them). Writes head_to_head.json beside the parquet
(aggregates only) and prints markdown tables. Numbers only: no text, no names, no ids.

1. Loss table: each model on each person's real test answers (mean loss per token, end token
   included; without it as well). Every difference is paired row by row, with a 95% interval from
   2,000 resamples of whole classes: Pipeline 2's method (brady-gpt eval_context.class_bootstrap,
   used by pipeline2/pod/analyze.py `paired`), copied below unchanged.
2. Gain split, on Brady's words: base - Brady-GPT = (base - Watson-GPT) + (Watson-GPT - Brady-GPT),
   "any classroom model" plus "only my model"; the mirror on Watson's words; and the same with
   Brady-GPT's variant A, whose recipe matches Watson-GPT's (target person only, x3).
3. Who said it, from likelihoods: s = loss(Watson-GPT) - loss(Brady-GPT) on the identical tokens;
   s > 0 says Brady. AUC over Brady's and Watson's real test turns (pipeline2 analyze.auc_ci, by
   class), with Naive Bayes and a logistic regression trained on the train-split real text as baselines.
4. With generations: the detector AUC for each persona (pipeline2 analyze.detector_auc: can a text
   classifier tell a model's answers from the real ones to the same prompts?), and the same-prompt
   test: a classifier trained on real train text says which model wrote each answer when both
   answered the same prompts.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics as st
import sys
from pathlib import Path

from . import skeptic, wglib

HERE = Path(__file__).resolve().parent
P3 = HERE.parent
BRADY_GPT = Path("~/ai_lab/experiments/brady-gpt").expanduser()
LOOP = re.compile(r"\b(\w+)( \1\b){2,}")  # brady-gpt eval_context.LOOP

# (person whose words, that person's model, the other model, label). `watson` is Watson-GPT variant
# A, `watson_b` variant B; the recipe-matched pairs are wglib.RECIPE_PAIRS, B against B the headline.
SPLITS = (("brady", "brady_b", "watson_b", "Brady's words: B against B (headline, recipe-matched)"),
          ("watson", "watson_b", "brady_b", "Watson's words: B against B (headline, recipe-matched)"),
          ("brady", "brady_b", "watson", "Brady's words: Brady-GPT as trained vs Watson-GPT"),
          ("brady", "brady_a", "watson", "Brady's words: Brady-GPT variant A (recipe-matched) vs Watson-GPT"),
          ("watson", "watson", "brady_b", "Watson's words: Watson-GPT vs Brady-GPT as trained"),
          ("watson", "watson", "brady_a", "Watson's words: Watson-GPT vs Brady-GPT variant A"),
          ("brady", "brady_sft_b", "watson_b_sft", "Brady's words, B before DPO: SFT-B vs Watson-GPT B's SFT"),
          ("watson", "watson_b_sft", "brady_sft_b", "Watson's words, B before DPO: Watson-GPT B's SFT vs SFT-B"),
          ("brady", "brady_sft_a", "watson_sft", "Brady's words, A before DPO: SFT-A vs Watson-GPT A's SFT"),
          ("watson", "watson_sft", "brady_sft_a", "Watson's words, A before DPO: Watson-GPT A's SFT vs SFT-A"),
          ("brady", "brady_sft_b", "watson_sft", "Brady's words, before DPO: SFT-B vs Watson SFT"),
          ("watson", "watson_sft", "brady_sft_b", "Watson's words, before DPO: Watson SFT vs SFT-B"))
COMPARISONS = (("brady_b", "base"), ("watson", "base"), ("brady_b", "watson"), ("brady_a", "base"),
               ("brady_a", "watson"), ("brady_b", "brady_a"), ("watson", "watson_sft"), ("watson_sft", "base"),
               ("brady_sft_b", "watson_sft"), ("watson_b", "base"), ("brady_b", "watson_b"), ("watson_b", "watson_b_sft"),
               ("watson_b", "watson"), ("brady_sft_b", "base"), ("brady_sft_a", "base"), ("brady_b", "brady_sft_b"),
               ("brady_a", "brady_sft_a"), ("brady_sft_b", "watson_b_sft"), ("brady_sft_a", "watson_sft"),
               ("watson_b_sft", "base"))
WHO_PAIRS = (("brady_b", "watson_b"), ("brady_b", "watson"), ("brady_a", "watson"), ("brady_sft_b", "watson_b_sft"),
             ("brady_sft_a", "watson_sft"), ("brady_sft_b", "watson_sft"))
TOKENIZER_JSON = (Path("~/.cache/huggingface/hub/models--allenai--Olmo-3-1025-7B/snapshots").expanduser()
                  / wglib.BASE_REVISION / "tokenizer.json")


# ----------------------------------------------------------------------------- statistics


def class_bootstrap(diffs, classes, reps=2000, seed=0):
    """95% interval of the mean paired difference, resampling whole classes.
    Copied unchanged from brady-gpt eval_context.class_bootstrap (tests check they agree)."""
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


def paired(a, b, class_of, rows=None):
    """a minus b on the rows both have (negative = a predicts the words better).
    pipeline2/pod/analyze.py `paired`, with class_bootstrap above."""
    rows = [r for r in (rows if rows is not None else sorted(a)) if r in a and r in b]
    if not rows:
        return None
    d = [a[r] - b[r] for r in rows]
    lo, hi = class_bootstrap(d, [class_of[r] for r in rows])
    moved = sum(x != 0 for x in d)
    return {"answers": len(rows), "classes": len({class_of[r] for r in rows}), "loss_a": st.mean(a[r] for r in rows),
            "loss_b": st.mean(b[r] for r in rows), "difference": st.mean(d), "ci95": [lo, hi],
            "a_better_on_share": sum(x < 0 for x in d) / max(1, moved)}


def ratio_bootstrap(num, den, classes, reps=2000, seed=0):
    """sum(num) / sum(den) over rows, with a 95% interval resampling whole classes (the share of a
    gain; Pipeline 2's ratio_bootstrap, for paired rows)."""
    by = {}
    for x, y, c in zip(num, den, classes):
        s = by.setdefault(c, [0.0, 0.0])
        s[0] += x
        s[1] += y
    groups, rng = list(by.values()), random.Random(seed)
    ratio = lambda g: sum(x[0] for x in g) / sum(x[1] for x in g) if sum(x[1] for x in g) else float("nan")  # noqa: E731
    draws = sorted(ratio([rng.choice(groups) for _ in groups]) for _ in range(reps))
    return ratio(groups), draws[int(0.025 * reps)], draws[int(0.975 * reps) - 1]


def auc_ci(pos, neg, pos_classes, neg_classes, reps=1000, seed=0):
    """AUC of `pos` scores over `neg` scores, with a 95% interval from resampling whole classes.
    Copied unchanged from pipeline2/pod/analyze.py `auc_ci`."""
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
    """Character n-grams (2-4, within word boundaries) into a logistic regression.
    Copied unchanged from pipeline2/pod/analyze.py `text_classifier`."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2),
                         LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))


def naive_bayes():
    """Word unigrams and bigrams into multinomial Naive Bayes (plan 4C item 2's baseline)."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline

    return make_pipeline(CountVectorizer(ngram_range=(1, 2), min_df=2), MultinomialNB())


def detector_auc(texts, real, classes):
    """Can a classifier tell a system's answers from the real answers to the same asks? Out-of-fold
    scores, 5 folds grouped by class. Copied unchanged from pipeline2/pod/analyze.py `detector_auc`."""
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


# ----------------------------------------------------------------------------- loading


def load_scores(path):
    """{(model, set, variant): {row: (loss, loss_no_eos)}}, {set: {row: class_id}}, {set: {row: id}};
    refuses if two models scored different tokens for the same row."""
    import pandas as pd

    df = pd.read_parquet(path)
    aw = df[df["variant"] == "as_written"]
    bad = aw.groupby(["set", "row"])["seq_sha1"].nunique()
    if (bad > 1).any():
        raise SystemExit(f"{int((bad > 1).sum())} rows were scored on different token sequences by different models")
    bad = df.groupby(["set", "row"])["answer_sha1"].nunique()
    if (bad > 1).any():
        raise SystemExit(f"{int((bad > 1).sum())} rows have different answer tokens across variants")
    L, class_of, ids = {}, {}, {}
    for r in df.itertuples(index=False):
        L.setdefault((r.model, r.set, r.variant), {})[int(r.row)] = (float(r.loss), float(r.loss_no_eos))
        class_of.setdefault(r.set, {})[int(r.row)] = r.class_id
        ids.setdefault(r.set, {})[int(r.row)] = r.id
    check = {"rows": {s: len(v) for s, v in class_of.items()}, "models": sorted(df["model"].unique().tolist()),
             "same_tokens_across_models": True}
    return L, class_of, ids, check


def load_tokens(path):
    """Per-token data of scores.parquet: {(model, set, variant): {row: log-probs (numpy)}},
    {(set, row): answer token ids}, {(set, row): answer tokens incl. the end token}. Empty dicts for
    a parquet written before the scorer kept per-token log-probs."""
    import numpy as np
    import pandas as pd

    df = pd.read_parquet(path)
    T, ids_tok, n_tok = {}, {}, {}
    for r in df.itertuples(index=False):
        n_tok[(r.set, int(r.row))] = int(r.n_tokens)
        if "token_logprobs" in df.columns:
            T.setdefault((r.model, r.set, r.variant), {})[int(r.row)] = np.asarray(r.token_logprobs, dtype=float)
            ids_tok[(r.set, int(r.row))] = np.asarray(r.answer_ids, dtype=int)
    return T, ids_tok, n_tok


def table(L, model, set_name, eos=True, variant="as_written"):
    t = L.get((model, set_name, variant))
    return {r: v[0 if eos else 1] for r, v in t.items()} if t else None


def local_rows(brady_gpt: Path, watson_data: Path):
    """Real text by (set, row) for test, and the train-split real turns, read locally."""
    b_test = wglib.read_jsonl(brady_gpt / "data/sft/test.jsonl")
    w_test = wglib.read_jsonl(watson_data / "sft/test.jsonl")
    b_train = [r for r in wglib.read_jsonl(brady_gpt / "data/sft/train.jsonl") if r["source"] == "class_turn"]
    w_train = wglib.read_jsonl(watson_data / "sft/train.jsonl")
    test = {"brady": dict(enumerate(b_test)), "watson": dict(enumerate(w_test))}
    return test, {"brady": b_train, "watson": w_train}


def answer(row):
    return row["completion"][0]["content"]


# ----------------------------------------------------------------------------- analyses


def loss_table(L, class_of):
    res = {}
    for (model, set_name, variant), t in sorted(L.items()):
        if variant != "as_written":
            continue
        loss, no_eos = st.mean(v[0] for v in t.values()), st.mean(v[1] for v in t.values())
        res.setdefault(model, {})[set_name] = {"answers": len(t), "classes": len({class_of[set_name][r] for r in t}),
                                               "loss": loss, "perplexity": math.exp(loss), "loss_without_eos": no_eos}
    return res


def comparisons(L, class_of):
    res = {}
    for a, b in COMPARISONS:
        for s in wglib.SETS:
            entry = {}
            for eos, label in ((True, "with_eos"), (False, "without_eos")):
                ta, tb = table(L, a, s, eos), table(L, b, s, eos)
                if ta and tb:
                    entry[label] = paired(ta, tb, class_of[s])
            if entry:
                res[f"{a} minus {b}, {s}'s words"] = entry
    return res


def gain_split(L, class_of, set_name, own, other, eos=True):
    """On one person's words: total gain of that person's model over the pretrained one, split into
    what the other person's model also gets and what only the person's own model gets."""
    base, mine, theirs = (table(L, m, set_name, eos) for m in ("base", own, other))
    if not (base and mine and theirs):
        return None
    rows = sorted(set(base) & set(mine) & set(theirs))
    cls = class_of[set_name]
    total = paired(base, mine, cls, rows)        # base - own: Pipeline 2's "+0.364" kind of number
    anyone = paired(base, theirs, cls, rows)     # what any classroom model gets
    only = paired(theirs, mine, cls, rows)       # what only this person's model gets
    share = ratio_bootstrap([base[r] - theirs[r] for r in rows], [base[r] - mine[r] for r in rows], [cls[r] for r in rows])
    return {"answers": len(rows), "classes": len({cls[r] for r in rows}),
            "total_gain": total, "any_classroom_model": anyone, "only_own_model": only,
            "share_any_classroom_model": {"value": share[0], "ci95": [share[1], share[2]]},
            "identity_check": abs(total["difference"] - anyone["difference"] - only["difference"]) < 1e-9}


def lr_scores(L, brady_model, watson_model, variant="as_written"):
    """{person: {row: loss(watson model) - loss(brady model)}}: s > 0 says Brady."""
    s = {}
    for set_name in wglib.SETS:
        lb, lw = table(L, brady_model, set_name), table(L, watson_model, set_name)
        if variant == "own_tag":  # the cross cells were scored under the model's own tag too
            if set_name == "brady":
                lw = table(L, watson_model, set_name, variant="tag_watson")
            else:
                lb = table(L, brady_model, set_name, variant="tag_brady")
        if not (lb and lw):
            return None
        s[set_name] = {r: lw[r] - lb[r] for r in sorted(set(lb) & set(lw))}
    return s


def who_said_it(L, class_of, brady_model, watson_model, variant="as_written"):
    """Likelihood-ratio guess on real turns: s = loss(watson model) - loss(brady model), s > 0 says
    Brady. variant 'own_tag': each model reads the row under its own tag."""
    s = lr_scores(L, brady_model, watson_model, variant)
    if not s:
        return None
    pos, neg = s["brady"], s["watson"]
    res = auc_ci(list(pos.values()), list(neg.values()), [class_of["brady"][r] for r in pos],
                 [class_of["watson"][r] for r in neg])
    acc_b, acc_w = sum(v > 0 for v in pos.values()) / len(pos), sum(v < 0 for v in neg.values()) / len(neg)
    return {**res, "says_brady_on_brady": acc_b, "says_watson_on_watson": acc_w, "balanced_accuracy": (acc_b + acc_w) / 2}


def word_baselines(test, train, class_of):
    """Naive Bayes and pipeline 2's text classifier, trained on train-split real turns (Brady 1,
    Watson 0), scored on the same test turns as the likelihood test."""
    X = [answer(r) for r in train["brady"]] + [answer(r) for r in train["watson"]]
    y = [1] * len(train["brady"]) + [0] * len(train["watson"])
    rows = {s: sorted(class_of[s]) for s in wglib.SETS}
    texts = {s: [answer(test[s][r]) for r in rows[s]] for s in wglib.SETS}
    res = {}
    for name, make in (("naive_bayes_words", naive_bayes), ("logistic_char_ngrams", text_classifier)):
        clf = make().fit(X, y)
        p = {s: clf.predict_proba(texts[s])[:, 1].tolist() for s in wglib.SETS}
        res[name] = auc_ci(p["brady"], p["watson"], [class_of["brady"][r] for r in rows["brady"]],
                           [class_of["watson"][r] for r in rows["watson"]])
        res[name]["balanced_accuracy"] = (sum(x > 0.5 for x in p["brady"]) / len(p["brady"])
                                          + sum(x < 0.5 for x in p["watson"]) / len(p["watson"])) / 2
    res["trained_on"] = {"brady_train_turns": len(train["brady"]), "watson_train_turns": len(train["watson"])}
    return res


def generation_stats(answers, real):
    words = [len(a["answer"].split()) for a in answers]
    mine = [len(t.split()) for t in real]
    n = len(answers)
    return {"answers": n, "median_words": st.median(words), "median_words_real": st.median(mine),
            "length_vs_real": st.median(words) / max(1.0, st.median(mine)),
            "cut_off_share": sum(not a["finished"] for a in answers) / n,
            "stop_rule_share": sum(a["stopped"] for a in answers) / n,
            "empty_share": sum(not a["answer"].strip() for a in answers) / n,
            "loops_share": sum(bool(LOOP.search(a["answer"].lower())) for a in answers) / n}


def generations(gen_dir, test, train, class_of, ids):
    files = {m: gen_dir / f"{m}.jsonl" for m, p in wglib.PERSONA.items() if p}
    have = {m: wglib.read_jsonl(p) for m, p in files.items() if p.exists()}
    if not have:
        return None
    res = {"stats": {}, "detector_auc": {}, "detector_length_controls": {}, "rates": {}, "same_prompt": {"pairs": {}}}
    by = {}
    for m, recs in have.items():
        for a in recs:
            if ids[a["set"]].get(a["row"]) not in (None, a["id"]):
                raise SystemExit(f"{m}: generations and scores disagree on which prompt a row is")
            by.setdefault((m, a["set"]), {})[a["row"]] = a
    for (m, s), rows in sorted(by.items()):
        tag = "own" if wglib.PERSONA[m] == s else "swapped"
        keys = sorted(rows)
        texts, real, cls = [rows[r]["answer"] for r in keys], [answer(test[s][r]) for r in keys], [class_of[s][r] for r in keys]
        label = f"{m} on {s}'s prompts ({tag} tag)"
        res["stats"][label] = generation_stats([rows[r] for r in keys], real)
        res["rates"][label] = skeptic.rates(texts)
        if tag == "own":  # item 3: the model's answers against the real ones to the same prompts
            res["detector_auc"][m] = detector_auc(texts, real, cls)
            res["detector_length_controls"][m] = skeptic.length_detector(auc_ci, detector_auc, texts, real, cls)
    # Item 2, second version: who wrote it, when both models answered the same prompts. Each recipe
    # pair that has both models' answers; the pair first declared (Brady-GPT as trained vs Watson-GPT
    # A) too.
    pairs = {**{name: pr for name, pr in wglib.RECIPE_PAIRS.items()}, "as first declared": ("brady_b", "watson")}
    clf = None
    for name, (bm, wm) in pairs.items():
        if bm not in have or wm not in have:
            continue
        if clf is None:
            clf = text_classifier().fit([answer(r) for r in train["brady"]] + [answer(r) for r in train["watson"]],
                                        [1] * len(train["brady"]) + [0] * len(train["watson"]))
            res["same_prompt"]["classifier"] = "pipeline 2's text_classifier, trained on train-split real turns (Brady 1, Watson 0)"
        entry = {"models": [bm, wm]}
        for s in wglib.SETS:
            rb, rw = by.get((bm, s), {}), by.get((wm, s), {})
            keys = sorted(set(rb) & set(rw))
            if not keys:
                continue
            pb = clf.predict_proba([rb[r]["answer"] for r in keys])[:, 1].tolist()
            pw = clf.predict_proba([rw[r]["answer"] for r in keys])[:, 1].tolist()
            cls = [class_of[s][r] for r in keys]
            entry[f"{s}'s prompts"] = {**auc_ci(pb, pw, cls, cls), "brady_model_called_brady": sum(x > 0.5 for x in pb) / len(pb),
                                       "watson_model_called_brady": sum(x > 0.5 for x in pw) / len(pw)}
        res["same_prompt"]["pairs"][name] = entry
    return res


def recipe_matched(L, class_of, F, wts):
    """Each same-recipe pair (wglib.RECIPE_PAIRS; B against B is the headline): the gain split on
    both people's words, who said it, and loss(Watson's model) - loss(Brady's model) on each person's
    words with and without the length controls."""
    out = {}
    for name, (bm, wm) in wglib.RECIPE_PAIRS.items():
        if not all(table(L, m, s) for m in (bm, wm) for s in wglib.SETS):
            out[name] = None
            continue
        e = {"models": {"brady": bm, "watson": wm}, "headline": name == "B",
             "gain_split": {"brady's words": gain_split(L, class_of, "brady", bm, wm),
                            "watson's words": gain_split(L, class_of, "watson", wm, bm)},
             "who_said_it": who_said_it(L, class_of, bm, wm),
             "who_said_it_own_tag": who_said_it(L, class_of, bm, wm, "own_tag"),
             "watson_model_minus_brady_model": {}}
        for s in wglib.SETS:
            d = {"loss": paired(table(L, wm, s), table(L, bm, s), class_of[s])}
            for n, f in F.items():
                a, b = f.get((wm, s, "as_written")), f.get((bm, s, "as_written"))
                d[f"first {n} tokens"] = paired(a, b, class_of[s]) if a and b else None
            if wts:
                d["length reweighted"] = skeptic.weighted_paired(table(L, wm, s), table(L, bm, s), class_of[s], wts, s)
            e["watson_model_minus_brady_model"][f"{s}'s words"] = d
        out[name] = e
    return out


def voice(L, class_of):
    """Variant B's voice score: loss under the classmate tag minus loss under the model's own person's
    tag, on the same answer tokens (> 0: the person's tag predicts the words better). Its mean on
    each person's turns, and its AUC for telling the model's own person from the other."""
    out = {}
    for m in wglib.KNOWS_CLASSMATE:
        persona = wglib.PERSONA[m]
        other = "watson" if persona == "brady" else "brady"
        cm = {s: table(L, m, s, variant="tag_classmate") for s in wglib.SETS}
        own = {s: table(L, m, s, variant="as_written" if s == persona else f"tag_{persona}") for s in wglib.SETS}
        if not (all(cm.values()) and all(own.values())):
            continue
        sc = {s: {r: cm[s][r] - own[s][r] for r in sorted(set(cm[s]) & set(own[s]))} for s in wglib.SETS}
        e = {}
        for s in wglib.SETS:
            vals, cls = list(sc[s].values()), [class_of[s][r] for r in sc[s]]
            lo, hi = class_bootstrap(vals, cls)
            e[f"{s}'s turns"] = {"answers": len(vals), "mean": st.mean(vals), "ci95": [lo, hi],
                                 "positive_share": sum(v > 0 for v in vals) / len(vals)}
        e[f"auc_{persona}_over_{other}"] = auc_ci(list(sc[persona].values()), list(sc[other].values()),
                                                  [class_of[persona][r] for r in sc[persona]],
                                                  [class_of[other][r] for r in sc[other]])
        out[m] = e
    return out


def length_controls(L, class_of, T, n_tok):
    """Section A of PREREG's skeptical checks. Returns (report, first-N tables, length weights)."""
    lc = {"loss_by_length": skeptic.loss_by_length(L, n_tok),
          "correlation_loss_log_length": skeptic.length_correlation(L, n_tok)}
    models = sorted({m for (m, _, v) in L if v == "as_written"})
    lc["variance_decomposition"] = skeptic.variance_decomposition(L, n_tok, models)
    trio = ("base", "brady_b", "watson_b" if "watson_b" in models else "watson")
    lc["variance_decomposition_headline_models"] = skeptic.variance_decomposition(L, n_tok, trio)
    F = {n: skeptic.first_n(T, n) for n in skeptic.FIRST_N} if T else {}
    for n, f in F.items():
        lc[f"first_{n}_tokens"] = {
            "loss": {m: {s: {"answers": len(t), "loss": st.mean(t.values())} for (mm, s, v), t in f.items()
                         if mm == m and v == "as_written" and t} for m in models},
            "comparisons": {f"{a} minus {b}, {s}'s words": paired(f[(a, s, "as_written")], f[(b, s, "as_written")], class_of[s])
                            for a, b in COMPARISONS for s in wglib.SETS
                            if f.get((a, s, "as_written")) and f.get((b, s, "as_written"))}}
    wts = skeptic.length_weights(n_tok) if n_tok else {}
    if wts:
        lc["length_reweighted"] = {
            "loss": {m: {s: skeptic.weighted_mean(table(L, m, s), wts, s) for s in wglib.SETS if table(L, m, s)} for m in models},
            "comparisons": {f"{a} minus {b}, {s}'s words": skeptic.weighted_paired(table(L, a, s), table(L, b, s), class_of[s], wts, s)
                            for a, b in COMPARISONS for s in wglib.SETS if table(L, a, s) and table(L, b, s)}}
    lc["position_curves"] = skeptic.position_curves(T) if T else None
    return lc, F, wts


def make_decoder(path):
    try:
        from tokenizers import Tokenizer

        tk = Tokenizer.from_file(str(path))
        return lambda i: tk.decode([int(i)])
    except Exception:  # noqa: BLE001 - no tokenizer here: token ids only
        return lambda i: f"id:{int(i)}"


def reproduction(L, p2_pod):
    """This scorer against Pipeline 2's vLLM scores of the same rows (Brady's spoken test answers)."""
    ref = wglib.p2_reference(p2_pod) if Path(p2_pod).exists() else {}
    res = {}
    for key, name in wglib.P2_NAME.items():
        t = L.get((key, "brady", "as_written"))
        if not (t and name in ref):
            continue
        rows = sorted(r for r in t if str(r) in ref[name])
        d = [t[r][0] - ref[name][str(r)][0] for r in rows]
        if d:
            res[key] = {"pipeline2_name": name, "rows": len(d), "mean_abs_diff": st.mean(abs(x) for x in d),
                        "mean_diff": st.mean(d), "max_abs_diff": max(abs(x) for x in d),
                        "pipeline2_mean_loss": st.mean(ref[name][str(r)][0] for r in rows),
                        "this_mean_loss": st.mean(t[r][0] for r in rows)}
    return res


# ----------------------------------------------------------------------------- report


def fmt_ci(c, digits=3):
    if not c:
        return "n/a"
    return f"{c['difference']:+.{digits}f} ({c['ci95'][0]:+.{digits}f} to {c['ci95'][1]:+.{digits}f})"


def fmt_auc(a):
    if not a:
        return "n/a"
    ci = f" ({a['ci95'][0]:.3f} to {a['ci95'][1]:.3f})" if a.get("ci95") else ""
    return f"{a['value']:.3f}{ci}"


NAMES = {"base": "Pretrained (OLMo 3 7B)", "brady_b": "Brady-GPT as trained (DPO-B)", "brady_a": "Brady-GPT variant A",
         "brady_sft_b": "Brady-GPT SFT-B", "brady_sft_a": "Brady-GPT SFT-A", "watson": "Watson-GPT A",
         "watson_sft": "Watson-GPT A before DPO", "watson_b": "Watson-GPT B", "watson_b_sft": "Watson-GPT B before DPO"}
MODEL_ORDER = ("base", "brady_b", "watson_b", "brady_a", "watson", "brady_sft_b", "watson_b_sft", "brady_sft_a", "watson_sft")


def _f(x, d=3):
    return "" if x is None else f"{x:.{d}f}"


def model_table(title, cells):
    """cells: {model: {person: number}} -> a models x people table."""
    out = ["", f"| {title} | Brady's answers | Watson's turns |", "|---|---|---|"]
    for m in MODEL_ORDER:
        if m in cells:
            out.append(f"| {NAMES[m]} | " + " | ".join(_f(cells[m].get(s)) for s in wglib.SETS) + " |")
    return out


def markdown(rep):
    """Every table, numbers only (the word and token lists are never printed)."""
    out = model_table("Loss (mean per token, end token included)", {m: {s: v["loss"] for s, v in t.items()}
                                                                    for m, t in rep["loss_table"].items()})
    n = {s: next((v[s] for v in rep["loss_table"].values() if s in v), None) for s in wglib.SETS}
    out += ["", "Rows: " + ", ".join(f"{s} {n[s]['answers']} in {n[s]['classes']} classes" for s in wglib.SETS if n[s])]
    rm = rep.get("recipe_matched") or {}
    if any(rm.values()):
        out += ["", "| Same-recipe pair | Brady's words: only Brady's model | Watson's words: only Watson's model | Who said it, AUC |",
                "|---|---|---|---|"]
        for name, e in rm.items():
            if e:
                gb, gw = e["gain_split"]["brady's words"], e["gain_split"]["watson's words"]
                out.append(f"| {name}{' (headline)' if e['headline'] else ''}: {NAMES[e['models']['brady']]} vs "
                           f"{NAMES[e['models']['watson']]} | {fmt_ci(gb and gb['only_own_model'])} | "
                           f"{fmt_ci(gw and gw['only_own_model'])} | {fmt_auc(e['who_said_it'])} |")
        out += ["", "| loss(Watson's model) - loss(Brady's model) | Pair | Brady's words | Watson's words |", "|---|---|---|---|"]
        for name, e in rm.items():
            if e:
                d = e["watson_model_minus_brady_model"]
                db, dw = d["brady's words"], d["watson's words"]
                for k in db:
                    out.append(f"| {k} | {name} | {fmt_ci(db[k])} | {fmt_ci(dw.get(k))} |")
    out += ["", "| Paired difference (loss, end token included) | Mean (95% CI, class resampling) |", "|---|---|"]
    for name, e in rep["comparisons"].items():
        out.append(f"| {name} | {fmt_ci(e.get('with_eos'))} |")
    out += ["", "| Gain split | Total gain over pretrained | Any classroom model | Only the own model | Share: any classroom model |",
            "|---|---|---|---|---|"]
    for label, g in rep["gain_split"].items():
        if g:
            sh = g["share_any_classroom_model"]
            out.append(f"| {label} | {fmt_ci(g['total_gain'])} | {fmt_ci(g['any_classroom_model'])} | "
                       f"{fmt_ci(g['only_own_model'])} | {sh['value']:.2f} ({sh['ci95'][0]:.2f} to {sh['ci95'][1]:.2f}) |")
    out += ["", "| Who said it (real test turns) | AUC (95% CI) | Balanced accuracy |", "|---|---|---|"]
    for label, w in rep["who_said_it"].items():
        if w:
            out.append(f"| {label} | {fmt_auc(w)} | {_f(w.get('balanced_accuracy'))} |")
    for label, w in (rep.get("who_said_it_simple_features") or {}).items():
        if isinstance(w, dict):
            out.append(f"| baseline: {label} | {fmt_auc(w)} | |")
    lcw = rep.get("who_said_it_length_controls") or {}
    if lcw:
        out += ["", "| Likelihood who-said-it, length held fixed | Stratified AUC (pairs within a length bin) | Length-matched AUC (95% CI) |",
                "|---|---|---|"]
        for label, v in lcw.items():
            out.append(f"| {label} | {_f(v['stratified_auc'])} | {fmt_auc(v['matched'])} |")
    if rep.get("voice"):
        out += ["", "| Voice score (classmate tag minus own tag; > 0: the person's tag fits better) | Brady's turns | Watson's turns | AUC, own person over the other |",
                "|---|---|---|---|"]
        for m, e in rep["voice"].items():
            auc = next(v for k, v in e.items() if k.startswith("auc_"))
            cells = []
            for s in wglib.SETS:
                c = e[s + "'s turns"]
                cells.append(f"{c['mean']:+.3f} ({c['ci95'][0]:+.3f} to {c['ci95'][1]:+.3f})")
            out.append(f"| {NAMES[m]} | {cells[0]} | {cells[1]} | {fmt_auc(auc)} |")
    lc = rep.get("length_controls") or {}
    vd = lc.get("variance_decomposition")
    if vd:
        out += ["", f"| Per-answer loss, R^2 of nested least squares ({vd['observations']} answers x models) | R^2 |", "|---|---|"]
        out += [f"| {k} | {v:.3f} |" for k, v in vd["r2"].items()]
        out += [f"| added: {k} | {v:+.3f} |" for k, v in vd["added_by"].items()]
    for n in skeptic.FIRST_N:
        f = lc.get(f"first_{n}_tokens")
        if f:
            out += model_table(f"Loss on the first {n} answer tokens only", {m: {s: v["loss"] for s, v in t.items()}
                                                                              for m, t in f["loss"].items() if t})
    if lc.get("length_reweighted"):
        out += model_table("Loss, each person reweighted to the pooled length distribution", lc["length_reweighted"]["loss"])
    if lc.get("correlation_loss_log_length"):
        out += model_table("Correlation of per-answer loss with log length", lc["correlation_loss_log_length"])
    g = rep.get("generations")
    if g:
        out += ["", "| Detector AUC (own prompts; 0.5 = indistinguishable from the real answers) | Text | Length only | Text, length-matched prompts |",
                "|---|---|---|---|"]
        for m, v in g["detector_auc"].items():
            lc_m = g["detector_length_controls"].get(m) or {}
            out.append(f"| {NAMES[m]} | {fmt_auc(v)} | {fmt_auc(lc_m.get('length_only'))} | {fmt_auc(lc_m.get('length_matched'))} |")
        for name, e in g["same_prompt"].get("pairs", {}).items():
            for s in wglib.SETS:
                key = s + "'s prompts"
                if key in e:
                    out.append(f"| Same prompts, {name} pair ({key}): which model wrote it, real-text classifier | "
                               f"{fmt_auc(e[key])} | | |")
    if rep.get("rates"):
        keys = ["median_words", "questions_per_100_words", "first_person_singular_per_100_words",
                "first_person_plural_per_100_words", "fillers_per_1000_words", "hedges_per_1000_words", "'like' per 1000 words"]
        out += ["", "| Text | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
        for label, r in rep["rates"].items():
            out.append(f"| {label} | " + " | ".join(_f(r.get(k), 1) for k in keys) + " |")
    if rep.get("reproduction"):
        out += ["", "| Against Pipeline 2's scores (Brady's answers) | Rows | Mean abs diff | Mean diff |", "|---|---|---|---|"]
        for m, v in rep["reproduction"].items():
            out.append(f"| {NAMES[m]} | {v['rows']} | {v['mean_abs_diff']:.4f} | {v['mean_diff']:+.4f} |")
    return "\n".join(out)


def analyze(scores_path, gen_dir, brady_gpt, watson_data, p2_pod, need_local=True, tokenizer=TOKENIZER_JSON):
    """Every aggregate. The word and token lists go under rep["_private"]; main() writes them to a
    separate file beside the JSON (both under private/) and never prints them."""
    L, class_of, ids, check = load_scores(scores_path)
    T, ids_tok, n_tok = load_tokens(scores_path)
    rep = {"check": check, "loss_table": loss_table(L, class_of), "comparisons": comparisons(L, class_of)}
    rep["gain_split"] = {label: gain_split(L, class_of, s, own, other) for s, own, other, label in SPLITS}
    rep["gain_split_without_eos"] = {label: gain_split(L, class_of, s, own, other, eos=False) for s, own, other, label in SPLITS}
    rep["who_said_it"] = {}
    for b, w in WHO_PAIRS:
        rep["who_said_it"][f"likelihood: {b} vs {w}, prompts as written"] = who_said_it(L, class_of, b, w)
        rep["who_said_it"][f"likelihood: {b} vs {w}, each model under its own tag"] = who_said_it(L, class_of, b, w, "own_tag")
    lc, F, wts = length_controls(L, class_of, T, n_tok)
    rep["length_controls"] = lc
    rep["recipe_matched"] = recipe_matched(L, class_of, F, wts)
    rep["voice"] = voice(L, class_of)
    rep["who_said_it_length_controls"] = {}
    for b, w in WHO_PAIRS:
        sc = lr_scores(L, b, w)
        if sc:
            pr, ng = sorted(sc["brady"]), sorted(sc["watson"])
            rep["who_said_it_length_controls"][f"likelihood: {b} vs {w}"] = skeptic.within_length(
                auc_ci, [sc["brady"][r] for r in pr], [sc["watson"][r] for r in ng], [n_tok[("brady", r)] for r in pr],
                [n_tok[("watson", r)] for r in ng], [class_of["brady"][r] for r in pr], [class_of["watson"][r] for r in ng])
    if need_local:
        test, train = local_rows(brady_gpt, watson_data)
        for s in wglib.SETS:
            stale = sum(1 for r, i in ids[s].items() if r not in test[s] or wglib.prompt_key(test[s][r]["prompt"]) != i)
            if stale:
                raise SystemExit(f"{stale} of the scored {s} rows differ from the local test file: data changed since scoring")
        rep["who_said_it"].update({f"words: {k}": v for k, v in word_baselines(test, train, class_of).items()
                                   if k != "trained_on"})
        rows = {s: sorted(class_of[s]) for s in wglib.SETS}
        real = {s: [answer(test[s][r]) for r in rows[s]] for s in wglib.SETS}
        tr = {s: [answer(r) for r in train[s]] for s in wglib.SETS}
        rep["who_said_it_simple_features"] = skeptic.feature_baselines(
            auc_ci, tr, real, {s: [class_of[s][r] for r in rows[s]] for s in wglib.SETS},
            {s: [n_tok[(s, r)] for r in rows[s]] for s in wglib.SETS})
        rep["generations"] = generations(Path(gen_dir), test, train, class_of, ids) if gen_dir else None
        rep["rates"] = {"Brady, real test answers": skeptic.rates(real["brady"]),
                        "Watson, real test turns": skeptic.rates(real["watson"]),
                        **((rep["generations"] or {}).get("rates", {}))}
        decode = make_decoder(tokenizer)
        finetuned = sorted({m for (m, _, v) in T if v == "as_written" and wglib.PERSONA.get(m)})
        rep["_private"] = {
            "note": "word and token lists: private (class-derived; may hold a name the masker missed). Never printed.",
            "characteristic_ngrams_real_test": {"a": "Brady", "b": "Watson",
                                                **skeptic.fightin_words(real["brady"], real["watson"], tr["brady"] + tr["watson"])},
            "token_gains_over_pretrained": {f"{m} on {wglib.PERSONA[m]}'s answers": skeptic.token_gains(
                T, ids_tok, m, "base", wglib.PERSONA[m], decode) for m in finetuned},
            "token_disagreement": {f"{name} ({bm} over {wm}) on {s}'s answers": skeptic.token_gains(T, ids_tok, bm, wm, s, decode)
                                   for name, (bm, wm) in wglib.RECIPE_PAIRS.items() for s in wglib.SETS}}
    rep["reproduction"] = reproduction(L, p2_pod) if p2_pod else {}
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default="watson")
    ap.add_argument("--runs", type=Path, default=P3 / "private" / "runs" / "watson" / "out",
                    help="where pull.sh put the pod's out/ folder")
    ap.add_argument("--brady-gpt", type=Path, default=BRADY_GPT)
    ap.add_argument("--watson-data", type=Path, default=P3 / "private" / "data" / "watson")
    ap.add_argument("--p2", type=Path, default=P3.parent / "pipeline2" / "private" / "pod")
    ap.add_argument("--tokenizer", type=Path, default=TOKENIZER_JSON, help="OLMo 3's tokenizer.json, to name tokens")
    ap.add_argument("--out", type=Path, help="default <runs>/<run>/head_to_head.json")
    a = ap.parse_args(argv)
    run_dir = a.runs / a.run
    if not (run_dir / "scores.parquet").exists():
        sys.exit(f"no {run_dir / 'scores.parquet'}: run the score step on the pod, then pod/pull.sh")
    gen_dir = run_dir / "generations"
    rep = analyze(run_dir / "scores.parquet", gen_dir if gen_dir.exists() else None, a.brady_gpt, a.watson_data, a.p2,
                  tokenizer=a.tokenizer)
    private = rep.pop("_private", None)
    out = a.out or run_dir / "head_to_head.json"
    wglib.save_json(out, rep, indent=1, default=str)
    if private:
        wglib.save_json(out.with_name("speech_patterns_private.json"), private, indent=1, default=str)
    print(markdown(rep))
    print(f"\nwrote {out} (aggregates only)" + (f" and {out.with_name('speech_patterns_private.json')} "
                                                 "(word and token lists: private, not printed)" if private else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
