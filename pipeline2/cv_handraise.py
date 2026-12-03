"""Pipeline 2, hand-raise side: Pipeline 1's models under 5-fold cross-validation.

Pipeline 1 trained on its train classes, chose every setting on validation and scored test
once (533 raises in 86 sessions). Here the same models, with those settings FROZEN, are scored
out-of-fold on every QA-passing class: 5 outer folds by whole class, stratified by course.
Nothing is tuned on the folds.

Inside each outer-training set the protocol is Pipeline 1's (`oncue.flex`):
  * 4 inner folds grouped by class x 5 seeds give out-of-fold specialist scores (MLP, TCN);
  * the logistic combiner (`mlp_tcn_lr`, the final pipeline) is fitted on those scores only;
  * every held-out class is scored by ONE inner-fold model (`flex.val_folds`);
  * the "yes as often as the truth" threshold comes from the out-of-fold training scores.

Models: gbt, mlp, tcn, mlp_tcn_lr (flex) and the naive R, QT, TFIDF (baselines; fitted on the
outer-training rows, threshold from their in-sample training scores, as in Pipeline 1).

Run from the repo root with the project environment (`.venv/bin/python`):

    pipeline2/cv_handraise.py view        # a stable read-only view of pipeline1/data/tables
    pipeline2/cv_handraise.py check-p1    # reproduce Pipeline 1's test scores with this code
    pipeline2/cv_handraise.py run         # the 5 outer folds (resumable; --fold K for one)
    pipeline2/cv_handraise.py naive       # the naive models on the same folds
    pipeline2/cv_handraise.py report      # out-of-fold table, metrics, session bootstrap

Another embedding (for example bge-large): build its tables and vector store elsewhere, then
pass `--tables DIR --vectors DIR --emb-dim 1024 --tag bge-large` to every command.

Reads pipeline1/data only. Writes pipeline1/data/results/cv5/ (gitignored). Aggregates only:
no transcript text and no names are printed or saved.
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parents[1]
P1 = REPO / "pipeline1"
sys.path.insert(0, str(P1))

from oncue import baselines, config, flex, metrics  # noqa: E402

CV_DIR = P1 / "data" / "results" / "cv5"
VIEW = CV_DIR / "tables_view"
P1_RESULTS = P1 / "data" / "results"

# Pipeline 1's choices (data/logs/flex_all.log, data/results/flex/*.pkl, naive_models.pkl).
GBT_SETTING, GBT_TREES = {"max_leaf_nodes": 15, "min_samples_leaf": 200}, 80
MLP_EPOCHS, TCN_EPOCHS, LR_C = 4, 4, 0.01
NAIVE_SETTINGS = {"R": None, "QT": 10.0, "TFIDF": 0.1}
FLEX_MODELS = ("gbt", "mlp", "tcn", flex.FINAL)
N_OUTER = 5
MIN_FREE_GB = 0.3                      # refuse to start below this much free disk

# The view: files no later stage rewrites are linked; files the ingest rewrites are copied.
LINKED = ("points.parquet", "features.parquet", "features_emb.npy", "frames.parquet",
          "frames_emb.npy", "windows.parquet")
COPIED = ("classes.parquet", "words.parquet", "hand_episodes.parquet")

quiet = lambda *_, **__: None  # noqa: E731


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- data


def make_view(src: Path, view: Path = VIEW) -> None:
    view.mkdir(parents=True, exist_ok=True)
    for name in LINKED:
        dst = view / name
        if not dst.exists():
            dst.symlink_to((src / name).resolve())
    for name in COPIED:
        dst = view / name
        if not dst.exists():
            shutil.copy2(src / name, dst)
            pd.read_parquet(dst, columns=["class_id"])          # readable, not caught mid-write
    if not (view / "split.csv").exists():
        shutil.copy2(src.parent / "03_split" / "split.csv", view / "split.csv")
    say(f"view ready: {view}")


def set_dim(dim: int) -> None:
    config.EMB_DIM = int(dim)
    flex.DIM = int(dim)


def load_frame(args) -> pd.DataFrame:
    set_dim(args.emb_dim)
    df = flex.load(args.tables, args.split)
    say(f"{len(df):,} counting moments, {df['class_id'].nunique()} classes, "
        f"{int(df['y'].sum()):,} positive")
    return df


FOLDS_FILE: Path | None = None           # --outer-folds: reuse another run's assignment


def outer_folds(df: pd.DataFrame, split_csv: Path, n: int = N_OUTER) -> pd.DataFrame:
    """class_id -> outer fold: whole classes, stratified by course, seeded. With
    `--outer-folds FILE` the assignment is read from that run's outer_folds.csv instead."""
    cls = pd.DataFrame({"class_id": np.sort(df["class_id"].unique())})
    if FOLDS_FILE is not None:
        given = pd.read_csv(FOLDS_FILE)
        assert set(given["class_id"]) == set(cls["class_id"]), "outer-folds file: other classes"
        return cls.merge(given, on="class_id", how="left")
    meta = pd.read_csv(split_csv, usecols=["class_id", "course_code", "split"])
    cls = cls.merge(meta, on="class_id", how="left")
    skf = StratifiedKFold(n_splits=n, shuffle=True, random_state=config.SEED)
    fold = np.empty(len(cls), int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # courses with fewer than n classes
        for k, (_, te) in enumerate(skf.split(cls, cls["course_code"].fillna("?"))):
            fold[te] = k
    return cls.assign(outer_fold=fold).rename(columns={"split": "old_split"})


# --------------------------------------------------------------------------- one train / held-out pass
# Two phases, so the MLP's vector inputs and the TCN's step inputs are never in memory together
# (a 16 GB Mac swaps otherwise). Phase A: trees + MLP. Phase B: TCN + the logistic combiner.


def _seed(seed_off: int, k: int, r: int) -> int:
    return config.SEED + seed_off + 10 * k + 100 * r + 1          # seed_off = 0: Pipeline 1's seeds


def score_trees_mlp(df: pd.DataFrame, V: dict, tr: np.ndarray, held: np.ndarray, *,
                    seed_off: int = 0, log=say) -> dict:
    """Phase A of Pipeline 1's protocol with `tr` as the training rows and `held` as the rows
    to score: out-of-fold training scores and held-out scores for the trees and the MLP."""
    y, cid = df["y"].to_numpy(), df["class_id"].to_numpy()
    folds, vf = flex.fold_labels(cid[tr]), flex.val_folds(cid[held])
    K, S = flex.N_FOLDS, flex.N_SEEDS
    out_tr, out_he, secs = {}, {}, {}

    t0 = time.time()
    X = df[flex.gbt_inputs(df.columns)]
    out_tr["gbt"], out_he["gbt"] = flex.fit_gbt_oof(X.iloc[tr], y[tr], folds, GBT_SETTING, GBT_TREES,
                                                   X.iloc[held], vf, log=quiet)
    del X
    secs["gbt"] = time.time() - t0
    log(f"  gbt done ({secs['gbt']:.0f} s)")

    t0 = time.time()
    m_tr, m_he = np.zeros(len(tr)), np.zeros(len(held))
    for k in range(K):
        fit_rows = tr[folds != k]
        for r in range(S):
            net, _, _ = flex.train_mlp(V, fit_rows, y[fit_rows], epochs=MLP_EPOCHS, log=quiet,
                                       seed=_seed(seed_off, k, r))
            m_tr[folds == k] += flex.predict_mlp(net, V, tr[folds == k]) / S
            m_he[vf == k] += flex.predict_mlp(net, V, held[vf == k]) / S
    out_tr["mlp"], out_he["mlp"] = m_tr, m_he
    secs["mlp"] = time.time() - t0
    log(f"  mlp done ({secs['mlp']:.0f} s)")
    return {"held": out_he, "train_oof": out_tr, "secs": secs}


def score_tcn_combine(df: pd.DataFrame, steps: dict, tr: np.ndarray, held: np.ndarray, part: dict, *,
                      seed_off: int = 0, log=say) -> dict:
    """Phase B: the TCN, then the logistic combiner on the MLP and TCN scores of `part`
    (phase A's result); thresholds from the out-of-fold training scores."""
    y, cid = df["y"].to_numpy(), df["class_id"].to_numpy()
    folds, vf = flex.fold_labels(cid[tr]), flex.val_folds(cid[held])
    K, S = flex.N_FOLDS, flex.N_SEEDS
    out_tr, out_he, secs = dict(part["train_oof"]), dict(part["held"]), dict(part["secs"])

    t0 = time.time()
    st = flex.TCN_SETTINGS
    tr_c, he_c = sorted(set(cid[tr])), sorted(set(cid[held]))
    fold_of = dict(zip(cid[tr], folds))
    fold_of.update(zip(he_c, flex.val_folds(he_c)))
    get = lambda cs, j: [steps[c][j] for c in cs]  # noqa: E731
    by = {}
    for k in range(K):
        fit_c = [c for c in tr_c if fold_of[c] != k]
        score_c = [c for c in tr_c + he_c if fold_of[c] == k]
        enc = flex._StepEncoder(st["pca_dim"], st["pca_sample"]).fit([steps[c][0] for c in fit_c])
        Xf = [enc.transform(steps[c][0]) for c in fit_c]
        Xs = [enc.transform(steps[c][0]) for c in score_c]
        acc = [np.zeros(int(steps[c][2].sum())) for c in score_c]
        for r in range(S):
            rk = flex._tcn_fit(Xf, get(fit_c, 1), get(fit_c, 2), epochs=TCN_EPOCHS,
                               seed=_seed(seed_off, k, r))
            for j, c in enumerate(score_c):
                acc[j] += flex._tcn_predict(rk.net, [Xs[j]], [steps[c][2]]) / S
        by.update(zip(score_c, acc))
        del Xf, Xs
    out_tr["tcn"] = np.concatenate([by[c] for c in tr_c])
    out_he["tcn"] = np.concatenate([by[c] for c in he_c])
    assert len(out_tr["tcn"]) == len(tr) and len(out_he["tcn"]) == len(held)
    secs["tcn"] = time.time() - t0
    log(f"  tcn done ({secs['tcn']:.0f} s)")

    t0 = time.time()
    Z = lambda d: pd.DataFrame({"mlp_logit": flex._logit(d["mlp"]),  # noqa: E731
                                "tcn_logit": flex._logit(d["tcn"])})
    Ztr, Zhe = Z(out_tr), Z(out_he)
    c_tr, c_he = np.zeros(len(tr)), np.zeros(len(held))
    for k in range(K):
        m = flex._lr_pipeline(Ztr, LR_C).fit(Ztr[folds != k], y[tr][folds != k])
        c_tr[folds == k] = m.predict_proba(Ztr[folds == k])[:, 1]
        if (vf == k).any():
            c_he[vf == k] = m.predict_proba(Zhe[vf == k])[:, 1]
    out_tr[flex.FINAL], out_he[flex.FINAL] = c_tr, c_he
    secs[flex.FINAL] = time.time() - t0
    taus = {m: baselines.tau_like_truth(y[tr], p) for m, p in out_tr.items()}
    return {"held": out_he, "train_oof": out_tr, "tau": taus, "secs": secs}


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 2 ** 30


def dump(obj, path: Path) -> None:
    """Write through a temp file, so a full disk never leaves half a result behind."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh)
    tmp.replace(path)


def run_passes(df: pd.DataFrame, args, passes: dict, work: Path) -> dict:
    """`passes`: name -> (train rows, held rows, seed offset). Phase A for every pass, then the
    vector inputs are dropped and phase B runs. Each phase's result is saved under `work`
    (`<name>_a.pkl`, `<name>.pkl`), so an interrupted run resumes where it stopped."""
    import gc

    work.mkdir(parents=True, exist_ok=True)
    if free_gb(work) < MIN_FREE_GB:
        raise SystemExit(f"only {free_gb(work):.2f} GB free on disk: need {MIN_FREE_GB} GB. Nothing was run.")
    todo = {n: v for n, v in passes.items() if not (work / f"{n}.pkl").exists()}
    need_a = [n for n in todo if not (work / f"{n}_a.pkl").exists()]
    if need_a:
        t0 = time.time()
        V = flex.vector_inputs(df, args.tables, args.vectors)
        say(f"vector inputs ready ({time.time() - t0:.0f} s)")
        for n in need_a:
            tr, held, off = todo[n]
            say(f"{n}, phase A")
            t0 = time.time()
            part = score_trees_mlp(df, V, tr, held, seed_off=off)
            part["wall_s"] = time.time() - t0
            dump(part, work / f"{n}_a.pkl")
        del V
        gc.collect()
    if todo:
        t0 = time.time()
        steps = flex.tcn_steps(df, args.tables, log=quiet)
        say(f"step inputs ready ({time.time() - t0:.0f} s)")
        for n, (tr, held, off) in todo.items():
            with open(work / f"{n}_a.pkl", "rb") as fh:
                part = pickle.load(fh)
            say(f"{n}, phase B")
            t0 = time.time()
            res = score_tcn_combine(df, steps, tr, held, part, seed_off=off)
            res.pop("train_oof")                          # only the thresholds are needed later
            res.update(rows=held, wall_s=part["wall_s"] + time.time() - t0)
            dump(res, work / f"{n}.pkl")
            (work / f"{n}_a.pkl").unlink()
            say(f"{n} done ({res['wall_s']:.0f} s of model time)")
    out = {}
    for n in passes:
        with open(work / f"{n}.pkl", "rb") as fh:
            out[n] = pickle.load(fh)
    return out


def fit_score_naive(data: pd.DataFrame, tr: np.ndarray, held: np.ndarray, log=say) -> dict:
    """The naive models with Pipeline 1's settings: fit on `tr`, threshold from the in-sample
    training scores (as Pipeline 1 did for these), score `held`."""
    dtr, dhe = data.iloc[tr], data.iloc[held]
    out_he, taus, secs = {}, {}, {}
    for mid, setting in NAIVE_SETTINGS.items():
        t0 = time.time()
        m = baselines.make(mid, setting)
        m.fit(dtr, dtr["y"])
        taus[mid] = baselines.tau_like_truth(dtr["y"].to_numpy(), baselines.proba(m, dtr))
        out_he[mid] = baselines.proba(m, dhe)
        secs[mid] = time.time() - t0
        log(f"  {mid} done ({secs[mid]:.0f} s)")
    return {"held": out_he, "tau": taus, "secs": secs}


# --------------------------------------------------------------------------- commands


def cmd_view(args) -> None:
    make_view(P1 / "data" / "tables")


def cmd_check(args) -> None:
    """Old train -> old test with Pipeline 1's seeds: the scores must equal the saved ones."""
    df = load_frame(args)
    split = df["split"].to_numpy()
    tr, te = np.flatnonzero(split == "train"), np.flatnonzero(split == "test")
    y, cid = df["y"].to_numpy(), df["class_id"].to_numpy()
    work = args.out / "check_p1"
    for f in work.glob("p1*.pkl"):                       # always recomputed
        f.unlink()
    res = run_passes(df, args, {"p1": (tr, te, 0)}, work)["p1"]
    with open(P1_RESULTS / "flex" / "test_final.pkl", "rb") as fh:
        saved = pickle.load(fh)
    rows = []
    for mine, theirs in (("mlp", "mlp_test"), ("tcn", "tcn_test"), (flex.FINAL, "test")):
        a, b = res["held"][mine], np.asarray(saved[theirs])
        rows.append({"model": mine, "corr": float(np.corrcoef(a, b)[0, 1]),
                     "max_abs_diff": float(np.abs(a - b).max()),
                     "AP_w here": metrics.ap_within(y[te], a, cid[te]),
                     "AP_w saved": metrics.ap_within(y[te], b, cid[te])})
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"tau {flex.FINAL}: here {res['tau'][flex.FINAL]:.6f}, saved {saved['tau']:.6f}")
    print(f"one train/held-out pass: {res['wall_s']:.0f} s; parts {({k: round(v) for k, v in res['secs'].items()})}")
    shutil.rmtree(work)


def cmd_run(args) -> None:
    df = load_frame(args)
    cls = outer_folds(df, args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    cls.to_csv(args.out / "outer_folds.csv", index=False)
    say("classes per outer fold: " + str(cls["outer_fold"].value_counts().sort_index().to_dict()))
    fold_of = df["class_id"].map(cls.set_index("class_id")["outer_fold"]).to_numpy()
    passes = {f"fold_{k}": (np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k), 1000 * (k + 1))
              for k in ([args.fold] if args.fold is not None else range(N_OUTER))}
    for n, (tr, held, _) in passes.items():
        c = df["class_id"].to_numpy()
        say(f"{n}: train {len(set(c[tr]))} classes / {len(tr):,} moments, held out {len(set(c[held]))} / {len(held):,}"
            + (" (already done)" if (args.out / f"{n}.pkl").exists() else ""))
    run_passes(df, args, passes, args.out)


def cmd_naive(args) -> None:
    set_dim(args.emb_dim)
    data = baselines.load(Path(args.tables), Path(args.split))
    df_keys = flex.load(args.tables, args.split)[["class_id", "t_s"]].to_numpy()
    assert (data[["class_id", "t_s"]].to_numpy() == df_keys).all(), "row order differs from flex.load"
    cls = outer_folds(data, args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    fold_of = data["class_id"].map(cls.set_index("class_id")["outer_fold"]).to_numpy()
    if args.check:                      # old train -> old test against the saved fitted models
        split = data["split"].to_numpy()
        tr, te = np.flatnonzero(split == "train"), np.flatnonzero(split == "test")
        res = fit_score_naive(data, tr, te)
        with open(P1_RESULTS / "naive_models.pkl", "rb") as fh:
            fitted = pickle.load(fh)["fitted"]
        for mid in NAIVE_SETTINGS:
            b = baselines.proba(fitted[mid][0], data.iloc[te])
            print(mid, "corr with saved model on test:", round(float(np.corrcoef(res["held"][mid], b)[0, 1]), 6),
                  "| test AP here", round(float(average_precision_score(data["y"].to_numpy()[te], res["held"][mid])), 4))
        return
    for k in ([args.fold] if args.fold is not None else range(N_OUTER)):
        path = args.out / f"naive_fold_{k}.pkl"
        if path.exists():
            continue
        t0 = time.time()
        tr, held = np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)
        say(f"naive, outer fold {k}")
        res = fit_score_naive(data, tr, held)
        res.update(fold=k, rows=held, wall_s=time.time() - t0)
        dump(res, path)


# --------------------------------------------------------------------------- report


def assemble(args, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Per-moment out-of-fold table: keys, label, outer fold, old split, and per model the
    score `p_<m>` and the threshold `tau_<m>` of the outer fold that scored the row."""
    cls = pd.read_csv(args.out / "outer_folds.csv")
    oof = df[["class_id", "t_s", "y"]].copy()
    oof = oof.merge(cls[["class_id", "outer_fold", "old_split", "course_code"]], on="class_id", how="left")
    assert (oof[["class_id", "t_s"]].to_numpy() == df[["class_id", "t_s"]].to_numpy()).all()
    models = []
    for prefix in ("fold", "naive_fold"):
        parts = [args.out / f"{prefix}_{k}.pkl" for k in range(N_OUTER)]
        if not all(p.exists() for p in parts):
            continue
        cols: dict = {}
        for p in parts:
            with open(p, "rb") as fh:
                r = pickle.load(fh)
            for m, s in r["held"].items():
                cols.setdefault(f"p_{m}", np.full(len(oof), np.nan))[r["rows"]] = s
                cols.setdefault(f"tau_{m}", np.full(len(oof), np.nan))[r["rows"]] = r["tau"][m]
        for c, v in cols.items():
            assert not np.isnan(v).any(), c
            oof[c] = v
        models += [c[2:] for c in cols if c.startswith("p_")]
    return oof, models


def _class_counts(sub: pd.DataFrame, said: np.ndarray, raises: pd.DataFrame) -> pd.DataFrame:
    """Per class: warnings, warnings right, raises, raises warned, yes moments, moments. Same
    definitions as `baselines.warning_runs` / `raises_warned`; used only for the bootstrap."""
    H, G = baselines.H_S, baselines.G_S
    t, yb = sub["t_s"].to_numpy(float), sub["y"].to_numpy().astype(bool)
    on = {c: g["onset_s"].to_numpy(float) for c, g in raises.groupby("class_id")}
    rows = []
    for c, ix in sub.groupby("class_id", sort=False).indices.items():
        s_, tc, yc = said[ix], t[ix], yb[ix]
        n = right = 0
        if s_.any():
            cont = np.r_[False, s_[:-1] & (np.diff(tc) <= 2.0 + 1e-6)]
            ids = np.cumsum(s_ & ~cont)[s_]
            n, right = int(ids.max()), int(len(np.unique(ids[yc[s_]])))
        ft, o = tc[s_], on.get(c, np.zeros(0))
        warned = int(sum(bool(np.any((ft >= x - H) & (ft < x - G))) for x in o))
        rows.append((n, right, len(o), warned, int(s_.sum()), len(ix)))
    return pd.DataFrame(rows, columns=["warnings", "right", "raises", "warned", "yes", "moments"])


def _warn_ci(cc: pd.DataFrame, B: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    a = cc.to_numpy(float)
    pick = rng.integers(0, len(a), (B, len(a)))
    s = a[pick].sum(1)                                   # B x 6 column sums
    with np.errstate(divide="ignore", invalid="ignore"):
        stats = {"warnings_per_session": s[:, 0] / len(a), "pct_warnings_right": s[:, 1] / s[:, 0],
                 "share_raises_warned": s[:, 3] / s[:, 2], "pct_moments_yes": s[:, 4] / s[:, 5]}
    return {k: [float(x) for x in np.nanquantile(v, [0.025, 0.975])] for k, v in stats.items()}


def subset_metrics(sub: pd.DataFrame, models: list[str], raises: pd.DataFrame, B: int) -> dict:
    sub = sub.reset_index(drop=True)
    y, cid = sub["y"].to_numpy(), sub["class_id"].to_numpy()
    preds = {m: sub[f"p_{m}"].to_numpy() for m in models}
    t0 = time.time()
    ci, diff = flex.session_bootstrap(sub, preds, ref=flex.FINAL, B=B)
    say(f"  bootstrap: {B} resamples of {sub['class_id'].nunique()} sessions ({time.time() - t0:.0f} s)")
    out = {"sessions": int(sub["class_id"].nunique()), "moments": int(len(sub)), "positives": int(y.sum()),
           "random_AP": float(y.mean()),
           "random_AP_w": float(metrics.ap_within(y, np.full(len(sub), 0.5), cid)), "models": {}}
    for m in models:
        p = preds[m]
        g = baselines.guess_scores(sub, p - sub[f"tau_{m}"].to_numpy(), 0.0, raises)
        cc = _class_counts(sub, p >= sub[f"tau_{m}"].to_numpy(), raises)
        assert (int(cc["warnings"].sum()), int(cc["right"].sum()), int(cc["warned"].sum()),
                int(cc["raises"].sum())) == (g["warnings"], g["warnings_right"], g["raises_warned"], g["raises"])
        row = {"AP_w": float(metrics.ap_within(y, p, cid)), "AP": float(average_precision_score(y, p)),
               "AP_w_ci": [float(ci.loc[m, "AP_w low"]), float(ci.loc[m, "AP_w high"])],
               "AP_ci": [float(ci.loc[m, "AP low"]), float(ci.loc[m, "AP high"])],
               "warnings_per_session": g["warnings_per_class"], "pct_warnings_right": g["pct_warnings_right"],
               "warnings": g["warnings"], "warnings_right": g["warnings_right"],
               "raises": g["raises"], "raises_warned": g["raises_warned"], "perfect_warned": g["perfect_warned"],
               "pct_moments_yes": float((p >= sub[f"tau_{m}"].to_numpy()).mean()),
               "warn_ci": _warn_ci(cc, 2000, config.SEED)}
        if m != flex.FINAL:
            row["final_minus_this_AP_w"] = [float(diff.loc[m, "AP_w gain"]), float(diff.loc[m, "AP_w low"]),
                                            float(diff.loc[m, "AP_w high"])]
            row["final_better_in"] = float(diff.loc[m, "AP_w: ref better in"])
        out["models"][m] = row
    return out


def _table(res: dict) -> str:
    f = lambda v, d=3: f"{v:.{d}f}"  # noqa: E731
    lines = ["| model | AP_w (95%) | AP (95%) | warnings / session | % warnings right (95%) | raises warned (95% share) | % moments yes |",
             "|---|---|---|---|---|---|---|"]
    for m, r in res["models"].items():
        w = r["warn_ci"]
        lines.append(
            f"| {m} | {f(r['AP_w'])} ({f(r['AP_w_ci'][0])}-{f(r['AP_w_ci'][1])}) "
            f"| {f(r['AP'], 4)} ({f(r['AP_ci'][0], 4)}-{f(r['AP_ci'][1], 4)}) "
            f"| {r['warnings_per_session']:.1f} "
            f"| {100 * r['pct_warnings_right']:.1f}% ({100 * w['pct_warnings_right'][0]:.1f}-{100 * w['pct_warnings_right'][1]:.1f}) "
            f"| {r['raises_warned']} of {r['raises']} ({100 * w['share_raises_warned'][0]:.1f}-{100 * w['share_raises_warned'][1]:.1f}%) "
            f"| {100 * r['pct_moments_yes']:.2f}% |")
    return "\n".join(lines)


def cmd_report(args) -> None:
    df = load_frame(args)
    oof, models = assemble(args, df)
    oof.to_parquet(args.out / "oof_scores.parquet", index=False)
    say(f"wrote {args.out / 'oof_scores.parquet'}: {len(oof):,} rows, models {models}")
    raises = baselines.onsets(Path(args.tables), oof["class_id"].unique())
    subsets = {"all classes (out-of-fold)": np.ones(len(oof), bool),
               "old test classes": (oof["old_split"] == "test").to_numpy(),
               "old validation + test classes": oof["old_split"].isin(["validation", "test"]).to_numpy()}
    results = {"settings": {"gbt": [GBT_SETTING, GBT_TREES], "mlp_epochs": MLP_EPOCHS, "tcn_epochs": TCN_EPOCHS,
                            "lr_C": LR_C, "naive": NAIVE_SETTINGS, "outer_folds": N_OUTER,
                            "inner_folds": flex.N_FOLDS, "seeds": flex.N_SEEDS, "emb_dim": args.emb_dim,
                            "tag": args.tag, "B": args.B}}
    for name, mask in subsets.items():
        say(name)
        results[name] = subset_metrics(oof[mask], models, raises, args.B)
    y, cid = oof["y"].to_numpy(), oof["class_id"].to_numpy()
    per_fold = {}
    for k in range(N_OUTER):
        m = (oof["outer_fold"] == k).to_numpy()
        per_fold[k] = {"sessions": int(oof.loc[m, "class_id"].nunique()), "positives": int(y[m].sum()),
                       **{mm: float(metrics.ap_within(y[m], oof.loc[m, f"p_{mm}"].to_numpy(), cid[m]))
                          for mm in models}}
    results["AP_w per outer fold"] = per_fold
    wall = {}
    for k in range(N_OUTER):
        with open(args.out / f"fold_{k}.pkl", "rb") as fh:
            r = pickle.load(fh)
        wall[k] = {"wall_s": r["wall_s"], **r["secs"]}
    results["wall"] = wall
    with open(args.out / "metrics.json", "w") as fh:
        json.dump(results, fh, indent=1)
    for name in subsets:
        r = results[name]
        print(f"\n### {name}: {r['sessions']} sessions, {r['moments']:,} moments, {r['positives']:,} positive; "
              f"random AP_w {r['random_AP_w']:.3f}, random AP {r['random_AP']:.4f}")
        print(_table(r))
    print("\n### AP_w per outer fold")
    print(pd.DataFrame(per_fold).T.round(3).to_string())
    print("\n### seconds per outer fold")
    print(pd.DataFrame(wall).T.round(0).to_string())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("view", "check-p1", "run", "naive", "report"))
    ap.add_argument("--tables", type=Path, default=VIEW, help="tables dir (default: the view)")
    ap.add_argument("--vectors", type=Path, default=P1 / "data" / "vectors")
    ap.add_argument("--split", type=Path, default=None, help="split.csv (default: the view's copy)")
    ap.add_argument("--emb-dim", type=int, default=384)
    ap.add_argument("--tag", default="bge-small", help="names the output folder")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fold", type=int, default=None, help="only this outer fold")
    ap.add_argument("--check", action="store_true", help="naive: old train -> old test check")
    ap.add_argument("--B", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--outer-folds", type=Path, default=None,
                    help="an earlier run's outer_folds.csv: score the same classes in the same folds")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for torch (shared machines)")
    ap.add_argument("--device", default=None, choices=("cuda",),
                    help="train the MLP and TCN on a CUDA GPU (Pipeline 1's code knows only mps and cpu)")
    args = ap.parse_args(argv)
    if args.device == "cuda":
        import torch
        from oncue import gru

        flex._device = lambda: torch.device("cuda")
        gru._device = lambda device=None: torch.device("cuda")
    global FOLDS_FILE
    FOLDS_FILE = args.outer_folds
    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    args.split = args.split or Path(args.tables) / "split.csv"
    args.out = args.out or CV_DIR / args.tag
    {"view": cmd_view, "check-p1": cmd_check, "run": cmd_run, "naive": cmd_naive,
     "report": cmd_report}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
