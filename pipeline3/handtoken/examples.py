"""What would Brady say here, and would he raise his hand? Real moments neither model trained on.

    python -m handtoken.examples --run private/runs/fold0 --generations FILE [--rows FILE] \
        --out private/runs/examples [--label "validation rows"]

For every one of my turns that Brady-GPT has answered (a generations file from Pipeline 2 or
from `watson.wgsample`) in a class the hand token was tested on:
  1. the turn is found in the class by its first words, which gives its start time;
  2. the hand token's score is read in the 2 to 15 s before I started speaking (the window the
     label is defined on) and placed among the scores of the validation classes;
  3. whether my hand really went up before I spoke comes from the hand-icon episodes.
Writes `examples.parquet` and `examples.md` (both hold class text: private) and
`examples_summary.json` (numbers only). Context is shown as the professor's and my words;
a classmate's words are replaced by a count.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import stream

TABLES = stream.REPO / "pipeline1/data/tables"
LEAD = (2.0, 15.0)          # the label's window, seconds before the turn
RAISE_BACK_S = 45.0         # a raise this long before the turn counts as "raised, then spoke"
KEY = 6                     # words used to find a turn


def _norm_words(text: str) -> list[str]:
    out = [stream.causal.clean_token(stream.p1text.normalise(w)) for w in str(text).split()]
    return [w for w in out if w]


def load_generations(path: Path, rows: Path | None = None) -> pd.DataFrame:
    """id, class_id, real (my actual turn), answer (Brady-GPT's), from either file format."""
    g = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    if "samples" in g[0]:                                   # Pipeline 2's generation files
        return pd.DataFrame({"id": [r["id"] for r in g], "class_id": [int(r["class_id"]) for r in g],
                             "real": [r["real"] for r in g], "answer": [r["samples"][0] for r in g]})
    assert rows is not None, "--rows (the test rows with the real turns) is needed for this file"
    real = [json.loads(x) for x in Path(rows).read_text().splitlines() if x.strip()]
    keep = [r for r in g if r.get("prompt_tag") == "own" and r.get("set", "brady") in ("brady", "brady_test", "own")]
    return pd.DataFrame({"id": [r["id"] for r in keep], "class_id": [int(r["class_id"]) for r in keep],
                         "real": [" ".join(real[r["row"]]["completion"]) if isinstance(real[r["row"]]["completion"], list)
                                  else real[r["row"]]["completion"] for r in keep],
                         "answer": [r["answer"] for r in keep]})


def locate(real: str, toks: np.ndarray, start: np.ndarray, used: set) -> tuple[float, int]:
    """(start time, index) of the turn among my words of the class, or (nan, -1)."""
    key = _norm_words(real)[:KEY]
    if len(key) < 3:
        return float("nan"), -1
    k = len(key)
    for i in np.flatnonzero(toks[: len(toks) - k + 1] == key[0]):
        if i not in used and list(toks[i:i + k]) == key:
            used.add(int(i))
            return float(start[i]), int(i)
    return float("nan"), -1


def context(words: pd.DataFrame, t: float, n: int = 45) -> str:
    """The last words before t: the professor's and mine; a classmate's as a count."""
    w = words[words["end_s"] <= t].tail(n)
    if not len(w):
        return ""
    role = w["role"].astype(str).to_numpy()
    run = np.r_[0, np.cumsum(role[1:] != role[:-1])]
    out = []
    for _, g in w.groupby(run):
        r = g["role"].iloc[0]
        text = " ".join(g["text_masked"].astype(str))
        out.append(f"Professor: {text}" if r == stream.p1.ROLE_PROF else f"Brady: {text}" if r == stream.p1.ROLE_ME
                   else f"[a classmate speaks, {len(g)} words]")
    return "\n".join(out)


def run(run_dir: Path, generations: Path, out: Path, rows: Path | None = None, label: str = "",
        data: Path = Path("private/data/handtoken"), tables: Path = TABLES) -> dict:
    from oncue import baselines

    run_dir, out = Path(run_dir), Path(out)
    split = json.loads((Path(data) / "split.json").read_text())
    gen = load_generations(generations, rows)
    scores = pd.read_parquet(run_dir / "scores_test.parquet")
    scores = scores[scores["counted"]]
    val = pd.read_parquet(run_dir / "scores_val.parquet")
    val_z = np.sort(val.loc[val["counted"], "z"].to_numpy())
    pct = lambda z: float(np.searchsorted(val_z, z, side="right") / len(val_z))  # noqa: E731
    classes = sorted(set(gen["class_id"]) & set(split["test"]) & set(scores["class_id"]))
    onsets = baselines.onsets(Path(tables), classes)
    recs = []
    for cid in classes:
        w = pq.read_table(Path(tables) / "words.parquet", filters=[("class_id", "in", [cid])],
                          columns=["class_id", "w_idx", "start_s", "end_s", "text_masked", "text_norm", "role"]
                          ).to_pandas().sort_values(["start_s", "w_idx"]).reset_index(drop=True)
        me = w[w["role"].astype(str) == stream.p1.ROLE_ME]
        tok = np.array([stream.causal.clean_token(x) for x in me["text_norm"].astype(str)], object)
        ok = tok != ""
        tok, st = tok[ok], me["start_s"].to_numpy(float)[ok]
        s = scores[scores["class_id"] == cid]
        up = np.sort(onsets.loc[onsets["class_id"] == cid, "onset_s"].to_numpy(float))
        used: set = set()
        for r in gen[gen["class_id"] == cid].itertuples():
            t, _ = locate(r.real, tok, st, used)
            if not np.isfinite(t):
                recs.append({"id": r.id, "class_id": cid, "found": False})
                continue
            m = s[(s["t_s"] >= t - LEAD[1]) & (s["t_s"] < t - LEAD[0])]
            before = up[(up >= t - RAISE_BACK_S) & (up <= t + 2.0)]
            recs.append({"id": r.id, "class_id": cid, "found": True, "t_s": t,
                         "raised": bool(len(before)), "raise_lead_s": float(t - before[-1]) if len(before) else np.nan,
                         "moments": int(len(m)), "z": float(m["z"].max()) if len(m) else np.nan,
                         "val_percentile": pct(m["z"].max()) if len(m) else np.nan,
                         "label_in_window": int(m["y"].max()) if len(m) else -1,
                         "context": context(w, t), "real": r.real, "answer": r.answer,
                         "real_words": len(str(r.real).split()), "answer_words": len(str(r.answer).split())})
    df = pd.DataFrame(recs)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "examples.parquet", index=False)
    f = df[df["found"] & df["moments"].gt(0)].copy() if len(df) else df
    if len(f):
        f["raised"] = f["raised"].astype(bool)
    a, b = f[f["raised"]], f[~f["raised"]]
    summ = {"label": label, "generations": str(generations), "rows": int(len(gen)), "classes": len(classes),
            "turns_in_those_classes": int(len(df)), "found": int(df["found"].sum()) if len(df) else 0,
            "with_scored_moments": int(len(f)), "raised_before_speaking": int(len(a)),
            "spoke_without_a_raise": int(len(b)),
            "median_percentile_raised": float(a["val_percentile"].median()) if len(a) else None,
            "median_percentile_not_raised": float(b["val_percentile"].median()) if len(b) else None,
            "share_in_top_10pct_raised": float((a["val_percentile"] >= .9).mean()) if len(a) else None,
            "share_in_top_10pct_not_raised": float((b["val_percentile"] >= .9).mean()) if len(b) else None}
    if len(a) and len(b):
        from sklearn.metrics import roc_auc_score
        summ["auc_raised_vs_not"] = float(roc_auc_score(f["raised"].astype(int), f["z"]))
        rng = np.random.default_rng(156)
        cl = f["class_id"].unique()
        by = {c: f[f["class_id"] == c] for c in cl}
        draws = []
        for _ in range(2000):
            d = pd.concat([by[c] for c in rng.choice(cl, len(cl))])
            if 0 < d["raised"].sum() < len(d):
                draws.append(roc_auc_score(d["raised"].astype(int), d["z"]))
        summ["auc_95"] = [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]
    (out / "examples_summary.json").write_text(json.dumps(summ, indent=1))

    # a few to read: the model was sure and I raised; I raised and it missed; it was sure and I did not
    pick = []
    if len(f):
        pick += [("The model saw it coming, and my hand did go up", x) for x in a.nlargest(2, "z").itertuples()]
        pick += [("My hand went up, and the model missed it", x) for x in a.nsmallest(1, "z").itertuples()]
        pick += [("The model expected a raise, and I just spoke", x) for x in b.nlargest(2, "z").itertuples()]
        pick += [("No raise expected, none came", x) for x in b.nsmallest(1, "z").itertuples()]
    md = [f"# What would Brady say, and would he raise his hand? ({label})", "",
          "Private: holds class text. Brady-GPT's answers are AI-generated.", ""]
    for title, x in pick:
        md += [f"## {title}", "",
               f"Class {x.class_id}, {int(x.t_s // 60)}:{int(x.t_s % 60):02d}. Hand token in the 2-15 s before I spoke: "
               f"top {max(1, int(np.ceil(100 * (1 - x.val_percentile))))}% of class moments. "
               + (f"My hand went up {x.raise_lead_s:.0f} s before I spoke." if x.raised else "My hand did not go up."), "",
               "**Just before:**", "", "```", x.context, "```", "",
               f"**What I said ({int(x.real_words)} words):** {x.real}", "",
               f"**What Brady-GPT said ({int(x.answer_words)} words, AI-generated):** {x.answer}", ""]
    (out / "examples.md").write_text("\n".join(md))
    return summ


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--generations", type=Path, required=True)
    ap.add_argument("--rows", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    print(json.dumps(run(a.run, a.generations, a.out, a.rows, a.label), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
