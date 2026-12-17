"""The skeptical half of the head-to-head, on the Mac: does answer length carry the metrics, and what
do the two ways of speaking look like? (The professor's feedback on Pipeline 2: characterise the
patterns of speech in some depth, and check whether simple features like utterance length carry
most of the variance in metrics like perplexity.) Numbers and capped word lists only; analyze.py
calls these and keeps the word lists in a separate private file.

Inputs are the scorer's per-answer losses and per-token log-probabilities (scores.parquet), the
real texts, and the generations. Definitions, fixed in PREREG.md:
- length = answer tokens including the end token (n_tokens); words = eval_context.WORD matches.
- Length bins: up to 32, 33-64, 65-128, 129-256, over 256 tokens.
- First-N loss: the mean -log p of the first N answer tokens (N = 16, 32), end token excluded,
  over answers with at least N tokens before it, so every answer contributes exactly N tokens.
- Reweighting: each person's answers are weighted so that their length-bin distribution matches
  the two people's pooled distribution (w = pooled share of the bin / this person's share).
- Variance decomposition: ordinary least squares on per-answer loss (prompt as written, end token
  included) over every (model, person, answer), nested:
    length          1, log n, (log n)^2
    + person        whose answer it is
    + model         which model scored it
    + model x person
  and, the other way round, the model x person cells first, then length; and the cells plus one
  intercept per answer (everything that is the same answer, length and content alike).
- Surface features: log words, mean word length, questions per sentence, first-person singular
  and plural per word, fillers, hedges and Pipeline 2's "like" per word (regexes below).
"""

from __future__ import annotations

import math
import random
import re
import statistics as st
from collections import Counter

import numpy as np

LENGTH_EDGES = (0, 32, 64, 128, 256, math.inf)
LENGTH_LABELS = ("up to 32", "33-64", "65-128", "129-256", "over 256")
FIRST_N = (16, 32)
POSITIONS = 128
TOP = 30
MIN_COUNT = 10
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")                       # brady-gpt eval_context.WORD
HABITS = {"like": r"\blike\b", "I think": r"\bi think\b",       # brady-gpt eval_context.HABITS
          "So at sentence start": r"(?:^|[.?!]\s+)so\b", "yeah / yep": r"\b(yeah|yep)\b"}
FILLERS = r"\b(um+|uh+|erm|you know|i mean|kind of|sort of|kinda|sorta)\b"
HEDGES = r"\b(maybe|probably|perhaps|possibly|i think|i guess|i feel like|might|seems?|somewhat)\b"
FIRST_SINGULAR = r"\b(i|me|my|mine|myself)\b"
FIRST_PLURAL = r"\b(we|us|our|ours|ourselves)\b"
MASK = re.compile(r"\[[A-Z_]+\]")                                # the masker's labels, e.g. [NAME]


def bin_of(n):
    for k in range(len(LENGTH_EDGES) - 1):
        if LENGTH_EDGES[k] < n <= LENGTH_EDGES[k + 1]:
            return k
    return 0


def words(text):
    """Words, the masker's labels removed first (they are upper case: remove before lower-casing)."""
    return WORD.findall(MASK.sub(" ", text).lower())


def per_k(pattern, texts, k=1000):
    """Matches of `pattern` per k words over all texts (eval_context.per_1000 for k = 1000)."""
    n = sum(len(words(t)) for t in texts)
    return k * sum(len(re.findall(pattern, MASK.sub(" ", t), re.I)) for t in texts) / max(1, n)


# ----------------------------------------------------------------------------- A. length controls


def loss_by_length(L, n_tok):
    """{model: {person: {bin label: {"answers", "loss"}}}}, prompts as written, end token included."""
    out = {}
    for (m, s, v), t in L.items():
        if v != "as_written":
            continue
        cells = {}
        for r, x in t.items():
            cells.setdefault(bin_of(n_tok[(s, r)]), []).append(x[0])
        out.setdefault(m, {})[s] = {LENGTH_LABELS[b]: {"answers": len(xs), "loss": st.mean(xs)}
                                    for b, xs in sorted(cells.items())}
    return out


def length_correlation(L, n_tok):
    out = {}
    for (m, s, v), t in L.items():
        if v == "as_written" and len(t) > 2:
            x = np.log([n_tok[(s, r)] for r in t])
            y = np.array([t[r][0] for r in t])
            out.setdefault(m, {})[s] = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None
    return out


def _r2(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return 1 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())


def _dummies(labels, drop_first=True):
    levels = sorted(set(labels))
    levels = levels[1:] if drop_first else levels
    return np.array([[lab == lev for lev in levels] for lab in labels], dtype=float).reshape(len(labels), len(levels))


def variance_decomposition(L, n_tok, models):
    """R^2 of the nested least-squares fits in the module docstring, on every (model, person, answer)."""
    rows = [(m, s, r, x[0]) for (m, s, v), t in L.items() if v == "as_written" and m in models for r, x in t.items()]
    if len({r[0] for r in rows}) < 2 or len({r[1] for r in rows}) < 2:
        return None
    y = np.array([r[3] for r in rows])
    ln = np.log([n_tok[(r[1], r[2])] for r in rows])
    one = np.ones((len(rows), 1))
    length = np.column_stack([one, ln, ln ** 2])
    person = _dummies([r[1] for r in rows])
    model = _dummies([r[0] for r in rows])
    cell = _dummies([f"{r[0]}|{r[1]}" for r in rows])
    fits = {"length": _r2(length, y),
            "length + person": _r2(np.column_stack([length, person]), y),
            "length + person + model": _r2(np.column_stack([length, person, model]), y),
            "length + model x person": _r2(np.column_stack([length, cell]), y),
            "model x person": _r2(np.column_stack([one, cell]), y),
            "model x person + length": _r2(np.column_stack([one, cell, ln, ln ** 2]), y)}
    # one intercept per answer plus the cells, by demeaning within each answer (Frisch-Waugh-Lovell)
    keys = [(r[1], r[2]) for r in rows]
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    yd, cd = y.copy(), _dummies([f"{r[0]}|{r[1]}" for r in rows], drop_first=False)
    for idx in groups.values():
        yd[idx] -= yd[idx].mean()
        cd[idx] -= cd[idx].mean(axis=0)
    beta, *_ = np.linalg.lstsq(cd, yd, rcond=None)
    resid = yd - cd @ beta
    fits["answer + model x person"] = 1 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())
    return {"r2": fits, "observations": len(rows), "models": sorted({r[0] for r in rows}),
            "added_by": {"person, after length": fits["length + person"] - fits["length"],
                         "model, after length and person": fits["length + person + model"] - fits["length + person"],
                         "model x person, after the rest": fits["length + model x person"] - fits["length + person + model"],
                         "length, after the model x person cells": fits["model x person + length"] - fits["model x person"]}}


def first_n(T, n):
    """{(model, person, variant): {row: mean -log p of the first n answer tokens}}, end token excluded."""
    out = {}
    for key, t in T.items():
        out[key] = {r: -float(lp[:n].mean()) for r, lp in t.items() if len(lp) - 1 >= n}
    return out


def length_weights(n_tok, sets=("brady", "watson")):
    """w[(person, row)] that give each person the pooled length-bin distribution."""
    rows = [k for k in n_tok if k[0] in sets]
    pooled = Counter(bin_of(n_tok[k]) for k in rows)
    total = sum(pooled.values())
    w = {}
    for s in sets:
        mine = [k for k in rows if k[0] == s]
        own = Counter(bin_of(n_tok[k]) for k in mine)
        for k in mine:
            b = bin_of(n_tok[k])
            w[k] = (pooled[b] / total) / (own[b] / len(mine))
    return w


def weighted_mean(t, w, s):
    num = sum(w[(s, r)] * x for r, x in t.items())
    return num / sum(w[(s, r)] for r in t)


def weighted_paired(a, b, class_of, w, s, reps=2000, seed=0):
    """Weighted mean of a - b over the rows both have, with a 95% interval resampling whole classes
    (the class_bootstrap scheme, with weights)."""
    rows = sorted(set(a) & set(b))
    if not rows:
        return None
    by = {}
    for r in rows:
        g = by.setdefault(class_of[r], [0.0, 0.0])
        g[0] += w[(s, r)] * (a[r] - b[r])
        g[1] += w[(s, r)]
    groups, rng, draws = list(by.values()), random.Random(seed), []
    for _ in range(reps):
        pick = [rng.choice(groups) for _ in groups]
        draws.append(sum(g[0] for g in pick) / sum(g[1] for g in pick))
    draws.sort()
    return {"answers": len(rows), "difference": sum(g[0] for g in groups) / sum(g[1] for g in groups),
            "ci95": [draws[int(0.025 * reps)], draws[int(0.975 * reps) - 1]]}


def position_curves(T, positions=POSITIONS):
    """{model: {person: {"mean_logprob": [...], "answers": [...]}}}: answer token 1..positions,
    end token excluded, over the answers that reach each position."""
    out = {}
    for (m, s, v), t in T.items():
        if v != "as_written":
            continue
        sums, counts = np.zeros(positions), np.zeros(positions)
        for lp in t.values():
            body = lp[:-1][:positions]
            sums[:len(body)] += body
            counts[:len(body)] += 1
        keep = counts > 0
        out.setdefault(m, {})[s] = {"mean_logprob": [float(x) for x in sums[keep] / counts[keep]],
                                    "answers": [int(c) for c in counts[keep]]}
    return out


# ----------------------------------------------------------------------------- B. simple baselines


def surface(text):
    w = words(text)
    n = max(1, len(w))
    sentences = [x for x in re.split(r"(?<=[.?!])\s+", text.strip()) if x]
    return [math.log(1 + len(w)), st.mean(len(x) for x in w) if w else 0.0,
            sum(x.rstrip().endswith("?") for x in sentences) / max(1, len(sentences)),
            len(re.findall(FIRST_SINGULAR, text, re.I)) / n, len(re.findall(FIRST_PLURAL, text, re.I)) / n,
            len(re.findall(FILLERS, text, re.I)) / n, len(re.findall(HEDGES, text, re.I)) / n,
            len(re.findall(HABITS["like"], text, re.I)) / n]


SURFACE_NAMES = ("log words", "mean word length", "questions per sentence", "first person singular per word",
                 "first person plural per word", "fillers per word", "hedges per word", "'like' per word")


def _logistic():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


def feature_baselines(auc_ci, train_texts, test_texts, test_classes, test_tokens):
    """Who said it from length and surface features alone. Fitted on the train split's real turns
    (Brady 1, Watson 0), scored on the test turns, like the word baselines. Also the raw length,
    unfitted, with the orientation declared in advance: shorter says Brady."""
    out = {}
    pos_t, neg_t = test_texts["brady"], test_texts["watson"]
    pc, nc = test_classes["brady"], test_classes["watson"]
    out["tokens, raw (shorter says Brady)"] = auc_ci([-x for x in test_tokens["brady"]], [-x for x in test_tokens["watson"]], pc, nc)
    out["words, raw (shorter says Brady)"] = auc_ci([-len(words(t)) for t in pos_t], [-len(words(t)) for t in neg_t], pc, nc)
    y = [1] * len(train_texts["brady"]) + [0] * len(train_texts["watson"])
    Xtr = [surface(t) for t in train_texts["brady"] + train_texts["watson"]]
    for name, cols in (("length only, fitted (log words)", [0]), ("surface features, fitted", list(range(len(SURFACE_NAMES))))):
        clf = _logistic().fit([[x[c] for c in cols] for x in Xtr], y)
        p = {s: clf.predict_proba([[x[c] for c in cols] for x in map(surface, test_texts[s])])[:, 1].tolist() for s in ("brady", "watson")}
        out[name] = auc_ci(p["brady"], p["watson"], pc, nc)
    out["features"] = list(SURFACE_NAMES)
    return out


def _auc(pos, neg):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score([1] * len(pos) + [0] * len(neg), list(pos) + list(neg)))


def within_length(auc_ci, s_pos, s_neg, n_pos, n_neg, c_pos, c_neg, seed=0):
    """A score's AUC (pos over neg) with length held fixed: per length bin; stratified (only pairs
    in the same bin are compared: the bins' AUCs weighted by their number of pairs); and matched
    (in each bin the larger side is cut down, seeded, to the smaller one), with its interval."""
    bins = {}
    for x, n, c in zip(s_pos, n_pos, c_pos):
        bins.setdefault(bin_of(n), ([], []))[0].append((x, c))
    for x, n, c in zip(s_neg, n_neg, c_neg):
        bins.setdefault(bin_of(n), ([], []))[1].append((x, c))
    per, num, den, mp, mn = {}, 0.0, 0.0, [], []
    rng = random.Random(seed)
    for b, (p, q) in sorted(bins.items()):
        if len(p) < 5 or len(q) < 5:
            per[LENGTH_LABELS[b]] = {"n": [len(p), len(q)], "auc": None}
            continue
        a = _auc([x for x, _ in p], [x for x, _ in q])
        per[LENGTH_LABELS[b]] = {"n": [len(p), len(q)], "auc": a}
        num += a * len(p) * len(q)
        den += len(p) * len(q)
        k = min(len(p), len(q))
        mp += rng.sample(p, k)
        mn += rng.sample(q, k)
    matched = auc_ci([x for x, _ in mp], [x for x, _ in mn], [c for _, c in mp], [c for _, c in mn]) if mp else None
    return {"by_length": per, "stratified_auc": num / den if den else None, "matched": matched}


def length_detector(auc_ci, detector_auc, gen_texts, real_texts, classes, seed=0):
    """Detector baselines: length alone (log words, logistic regression, the same 5 folds by class
    as detector_auc), and the text detector's AUC on a length-matched subset (per word-length bin,
    equal numbers of generated and real answers, seeded)."""
    from sklearn.model_selection import GroupKFold

    if len(set(classes)) < 5:
        return None
    X = [[math.log(1 + len(words(t)))] for t in list(gen_texts) + list(real_texts)]
    y = [1] * len(gen_texts) + [0] * len(real_texts)
    g = list(classes) + list(classes)
    scores = [0.0] * len(X)
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        clf = _logistic().fit([X[i] for i in tr], [y[i] for i in tr])
        for i, v in zip(te, clf.decision_function([X[i] for i in te])):
            scores[i] = float(v)
    length_only = auc_ci(scores[:len(gen_texts)], scores[len(gen_texts):], classes, classes)
    # length-matched: only the prompts whose generated and real answers fall in the same word-length
    # bin (words, same edges as tokens), so the pairs by prompt and the folds by class are kept
    keep = [i for i, (a, b) in enumerate(zip(gen_texts, real_texts)) if bin_of(len(words(a))) == bin_of(len(words(b)))]
    matched = detector_auc([gen_texts[i] for i in keep], [real_texts[i] for i in keep], [classes[i] for i in keep])
    return {"length_only": length_only, "length_matched_prompts": len(keep), "length_matched": matched}


# ----------------------------------------------------------------------------- C. characterising speech


def ngrams(text, n_max=2):
    w = words(text)
    return [" ".join(w[i:i + n]) for n in range(1, n_max + 1) for i in range(len(w) - n + 1)]


def fightin_words(texts_a, texts_b, prior_texts, top=TOP, min_count=MIN_COUNT):
    """Log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi and Quinn 2008), unigrams
    and bigrams: the n-grams most characteristic of a over b and of b over a, by z-score. The prior
    is the two people's train-split turns; mask labels are removed before counting."""
    ca = Counter(g for t in texts_a for g in ngrams(t))
    cb = Counter(g for t in texts_b for g in ngrams(t))
    prior = Counter(g for t in prior_texts for g in ngrams(t))
    na, nb, a0 = sum(ca.values()), sum(cb.values()), sum(prior.values())
    scale = 1.0  # the prior counts as observed: alpha_w = prior count of w
    rows = []
    for g in set(ca) | set(cb):
        if ca[g] + cb[g] < min_count:
            continue
        aw = scale * prior[g] + 0.01
        la = math.log((ca[g] + aw) / (na + scale * a0 - ca[g] - aw))
        lb = math.log((cb[g] + aw) / (nb + scale * a0 - cb[g] - aw))
        z = (la - lb) / math.sqrt(1 / (ca[g] + aw) + 1 / (cb[g] + aw))
        rows.append((z, g, ca[g], cb[g]))
    rows.sort()
    fmt = lambda r: {"ngram": r[1], "z": round(r[0], 2), "count_a": r[2], "count_b": r[3]}  # noqa: E731
    return {"a": [fmt(r) for r in reversed(rows[-top:])], "b": [fmt(r) for r in rows[:top]],
            "ngrams_scored": len(rows), "min_count": min_count}


def masked_piece(text):
    return "[" in text or "]" in text or "NAME" in text


def token_gains(T, ids_tok, m_a, m_b, set_name, decode, top=TOP, min_count=MIN_COUNT):
    """On one person's real answers (prompts as written): per token type, how much more log-probability
    model a gives the realised token than model b, summed over its occurrences (so frequent tokens
    count more) and averaged. The end token is included as "<end>"; mask pieces are dropped."""
    a, b = T.get((m_a, set_name, "as_written")), T.get((m_b, set_name, "as_written"))
    if not (a and b):
        return None
    tot, cnt = Counter(), Counter()
    for r in set(a) & set(b):
        ids = ids_tok[(set_name, r)]
        d = a[r] - b[r]
        for i, x in zip(ids[:-1], d[:-1]):
            tot[int(i)] += float(x)
            cnt[int(i)] += 1
        tot[-1] += float(d[-1])
        cnt[-1] += 1
    rows = []
    for i, c in cnt.items():
        if c < min_count:
            continue
        text = "<end>" if i == -1 else decode(i)
        if i != -1 and masked_piece(text):
            continue
        rows.append({"token": text, "count": c, "sum": round(tot[i], 2), "mean": round(tot[i] / c, 3)})
    rows.sort(key=lambda r: r["sum"])
    return {"a_over_b": list(reversed(rows[-top:])), "b_over_a": rows[:top], "token_types": len(rows),
            "total": round(sum(tot.values()), 2), "tokens": sum(cnt.values())}


def rates(texts):
    w = [len(words(t)) for t in texts]
    return {"answers": len(texts), "median_words": st.median(w) if w else None, "mean_words": st.mean(w) if w else None,
            "questions_per_100_words": per_k(r"\?", texts, 100),
            "first_person_singular_per_100_words": per_k(FIRST_SINGULAR, texts, 100),
            "first_person_plural_per_100_words": per_k(FIRST_PLURAL, texts, 100),
            "fillers_per_1000_words": per_k(FILLERS, texts), "hedges_per_1000_words": per_k(HEDGES, texts),
            **{f"'{h}' per 1000 words": per_k(p, texts) for h, p in HABITS.items()}}
