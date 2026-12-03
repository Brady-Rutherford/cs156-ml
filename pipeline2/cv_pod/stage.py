"""Stage what the bge-large rerun of the hand-raise models needs on a rented GPU, and scan it.

Writes pipeline1/data/results/cv5/pod_stage/cs156-ml/ (gitignored), mirroring the repo layout:
  pipeline1/oncue/*.py, pipeline2/cv_handraise.py, pipeline2/cv_pod/*.py
  pipeline1/data/tables_src/*.parquet   the masked tables the features stage reads
  pipeline1/data/tables_src/prep.parquet  learning outcomes + study-guide text per class, built
                                          here so the pod never needs data/scribe/raw
  pipeline1/data/vectors_src/items.parquet  the content store's items (my words, course material)
  pipeline1/data/ref/features_mac.parquet   the 18 Oct features, to check the pod's rebuild
  pipeline1/data/ref/{split.csv,outer_folds.csv}

Never staged: raw Forum files, video, .env, the Forum cookie, embeddings of any kind.
Per-class tables are cut to the classes that have decision points (the 18 Oct population).

The tables are masked per class roster, so a name from ANOTHER class's roster can remain. Two
steps close that before anything leaves the Mac:
  1. text no stage reads is blanked (chat text, the cased word text, segment titles, poll prompts);
  2. every remaining match of the project's privacy needles (oncue.privacy: every roster name
     from every class, the ID salt) is deleted from the text columns that are read, the way the
     normaliser already deletes masked names.
Then the scan runs again over every string column of every staged table and must find 0.
Hashed speaker ids are pseudonyms the tables carry by design, so they are not hits. Code files
and split.csv are already public in the repo; their matches (words such as a statistician's
name) are listed, not removed.

Run from the repo root:  .venv/bin/python pipeline2/cv_pod/stage.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
P1 = REPO / "pipeline1"
sys.path.insert(0, str(P1))

from oncue import config, features, privacy  # noqa: E402

STAGE = P1 / "data" / "results" / "cv5" / "pod_stage" / "cs156-ml"
TABLES = P1 / "data" / "tables"
WHOLE = ("classes", "pcw_blocks", "pcw_status", "points")          # reference pools need every class
PER_CLASS = ("words", "voice", "segments", "chat", "polls", "presence", "hand_frames",
             "hand_episodes", "speech_onsets", "frames")
BLANKED = (("chat", "text_masked"), ("words", "text_masked"), ("segments", "title_masked"),
           ("segments", "section_masked"), ("polls", "prompt_masked"))
_SRC = STAGE / "pipeline1" / "data" / "tables_src"
CLEANED = ((_SRC, "words", "text_norm"), (_SRC, "frames", "text_norm"), (_SRC, "pcw_blocks", "prompt_text"),
           (_SRC, "pcw_blocks", "answer_text"), (_SRC, "polls", "my_answer_text"), (_SRC, "prep", "text"),
           (STAGE / "pipeline1" / "data" / "vectors_src", "items", "text"))


def main() -> int:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    src = STAGE / "pipeline1" / "data" / "tables_src"
    src.mkdir(parents=True)
    pts = pd.read_parquet(TABLES / "points.parquet", columns=["class_id"])
    ids = sorted(int(c) for c in pts["class_id"].unique())
    print(f"{len(ids)} classes with decision points")

    for name in WHOLE:
        shutil.copy2(TABLES / f"{name}.parquet", src / f"{name}.parquet")
    for name in PER_CLASS:
        df = pd.read_parquet(TABLES / f"{name}.parquet")
        keep = df[df["class_id"].isin(ids)].reset_index(drop=True)
        keep.to_parquet(src / f"{name}.parquet", index=False)
        print(f"  {name}: {len(keep):,} of {len(df):,} rows")
    prep = pd.concat([features._prep_from_raw(c) for c in ids], ignore_index=True)
    prep.to_parquet(src / "prep.parquet", index=False)
    print(f"  prep: {len(prep):,} rows for {prep['class_id'].nunique()} classes")

    vec = STAGE / "pipeline1" / "data" / "vectors_src"
    vec.mkdir(parents=True)
    shutil.copy2(P1 / "data" / "vectors" / "items.parquet", vec / "items.parquet")
    ref = STAGE / "pipeline1" / "data" / "ref"
    ref.mkdir(parents=True)
    shutil.copy2(TABLES / "features.parquet", ref / "features_mac.parquet")
    shutil.copy2(P1 / "data" / "results" / "cv5" / "tables_view" / "split.csv", ref / "split.csv")
    shutil.copy2(P1 / "data" / "results" / "cv5" / "bge-small" / "outer_folds.csv", ref / "outer_folds.csv")

    code = STAGE / "pipeline1" / "oncue"
    code.mkdir(parents=True)
    for f in sorted((P1 / "oncue").glob("*.py")):
        shutil.copy2(f, code / f.name)
    (STAGE / "pipeline2" / "cv_pod").mkdir(parents=True)
    shutil.copy2(REPO / "pipeline2" / "cv_handraise.py", STAGE / "pipeline2" / "cv_handraise.py")
    for f in sorted((REPO / "pipeline2" / "cv_pod").glob("*.py")) + sorted((REPO / "pipeline2" / "cv_pod").glob("*.sh")):
        shutil.copy2(f, STAGE / "pipeline2" / "cv_pod" / f.name)

    # ---- second masking pass, then the privacy scan ---------------------------------------
    config.load_env()
    try:
        salt = config.id_salt()
    except RuntimeError:
        salt = None
    roster = privacy.load_roster()
    nd = privacy._needles(roster, [], salt=salt, extra_terms=[], exclude=list(config.BRADY_VARIANTS), allow=[])

    def word_sequence(tokens) -> tuple[np.ndarray, str]:
        """(start offset of every token, the tokens joined by single spaces)."""
        lens = np.array([len(t) for t in tokens], dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(lens + 1)[:-1]]) if len(lens) else np.zeros(0, np.int64)
        return starts, " ".join(tokens)

    def strip_names(text: str) -> tuple[str, int]:
        found = sorted(nd.find(text), key=lambda h: h[2])
        if not found:
            return text, 0
        out, last = [], 0
        for _kind, term, pos in found:
            out.append(text[last:pos])
            last = pos + len(term)
        out.append(text[last:])
        return " ".join("".join(out).split()), len(found)

    changes = {}
    for name, col in BLANKED:
        path = src / f"{name}.parquet"
        df = pd.read_parquet(path)
        df[col] = pd.array([""] * len(df), dtype="string")
        df.to_parquet(path, index=False)
        changes[f"{name}.{col}"] = "blanked (no stage reads it)"
    for folder, name, col in CLEANED:
        path = folder / f"{name}.parquet"
        df = pd.read_parquet(path)
        if name == "words":            # one token per row: scan each class's word sequence, so a
            df = df.sort_values(["class_id", "w_idx"]).reset_index(drop=True)   # two-word name is seen
            tok = df[col].fillna("").astype(str).to_numpy(dtype=object)
            n_rows = n_names = 0
            for _cid, ix in df.groupby("class_id", sort=False).indices.items():
                starts, joined = word_sequence(tok[ix])
                for _kind, term, pos in nd.find(joined):
                    a = np.searchsorted(starts, pos, side="right") - 1
                    b = np.searchsorted(starts, pos + len(term) - 1, side="right") - 1
                    tok[ix[a:b + 1]] = ""
                    n_rows += b - a + 1
                    n_names += 1
            df[col] = pd.array(tok, dtype="string")
            df.to_parquet(path, index=False)
            changes[f"{name}.{col}"] = {"rows_changed": int(n_rows), "names_removed": int(n_names)}
            continue
        vals = df[col]
        fixed = {v: strip_names(v) for v in vals.dropna().astype(str).unique()}
        hit = {v: f for v, (f, n) in fixed.items() if n}
        if hit:
            df[col] = vals.map(lambda v: hit.get(v, v) if isinstance(v, str) else v).astype(vals.dtype)
            df.to_parquet(path, index=False)
        changes[f"{name}.{col}"] = {"rows_changed": int(vals.isin(list(hit)).sum()),
                                    "names_removed": int(sum(n for _, n in fixed.values()))}
    print("second pass:", json.dumps(changes))
    report, total = [], 0
    files = sorted(p for p in STAGE.rglob("*") if p.is_file())
    for p in files:
        rel = str(p.relative_to(STAGE))
        if p.suffix == ".parquet":
            df = pd.read_parquet(p)
            for c in df.columns:
                if not (pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object):
                    continue
                vals = df[c].dropna().astype(str)
                uniq = vals.unique()
                if p.name == "words.parquet" and c == "text_norm":       # in spoken order, per class
                    d = df.sort_values(["class_id", "w_idx"])
                    hits = [h for _cid, g in d.groupby("class_id", sort=False)
                            for h in privacy._text_hits(rel, " ".join(g[c].fillna("").astype(str)), nd)]
                else:                    # value by value: joining values could invent a two-word name
                    hits = [h for v in uniq for h in privacy._text_hits(rel, v, nd)]
                kinds = sorted({h.kind for h in hits})
                report.append({"file": rel, "column": c, "values": int(len(vals)), "distinct": int(len(uniq)),
                               "hits": len(hits), "kinds": kinds})
                total += len(hits)
        elif p.suffix in privacy.TEXT_SUFFIXES or p.suffix == ".sh":
            hits = privacy._text_hits(rel, p.read_text(encoding="utf-8", errors="replace"), nd)
            report.append({"file": rel, "column": None, "hits": len(hits), "kinds": sorted({h.kind for h in hits})})
            total += len(hits)
        else:
            report.append({"file": rel, "column": None, "hits": None, "kinds": ["not scanned"]})
    out = STAGE.parent / "privacy_scan.json"
    table_hits = sum(r["hits"] or 0 for r in report if r["file"].endswith(".parquet"))
    out.write_text(json.dumps({"roster_terms": len(roster), "salt_checked": bool(nd.salt),
                               "files": len(files), "total_hits": total, "hits_in_tables": table_hits,
                               "second_pass": changes, "rows": report}, indent=1))
    print(f"hits left in the staged tables: {table_hits}")
    size = sum(p.stat().st_size for p in files) / 2 ** 20
    print(f"staged {len(files)} files, {size:.0f} MB -> {STAGE}")
    print(f"privacy scan: {len(roster)} roster terms, salt checked: {bool(nd.salt)}; {total} hits")
    for r in report:
        if r["hits"]:
            print(f"  HITS {r['hits']:>6}  {r['file']}  column={r['column']}  kinds={r['kinds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
