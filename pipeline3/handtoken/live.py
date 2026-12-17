"""Would Brady raise his hand? The trained hand token reads a debate as it is spoken.

    python -m handtoken.live --data DIR --run DIR --debate cand_seed0.jsonl \
        --configs 1.toml 2.toml 3.toml [--durations lines.json] --out hand_seed0.json

The debate is laid out as a class in the format the model was trained on (`stream.py`): the
header (course, outcomes, study guide, pre-class work), a "[segment]" line at each change of
topic, speaker lines of lower-case words that arrive at speaking pace, and one decision moment
every 2 s. The hand row is read at every moment.

Raises are placed in order, causally. For each of the professor's turns that Brady answers,
the model reads the class up to the end of that turn (earlier raises included, as hand markers)
and the moment with the highest score in the turn is where he would raise his hand. The raise
is shown only if that score is at least as high as the top `--show-top` share of moments in
the validation classes; otherwise he just answers when the turn ends. The hand goes up
`--lead` seconds after the moment (the label is "the hand goes up 2 to 15 s later").

Timing comes from `--durations` (seconds per line, from the synthesised audio) when given,
otherwise from the two speakers' measured speaking rates in class.

`layout` and `debate_stream` need no model and run anywhere; scoring needs the GPU box.
Prints numbers only. The debate text is model output about an invented class.
"""

from __future__ import annotations

import argparse
import json
import re
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import stream
from .stream import DELTA_S, HAND, _PRIO, Stream, _assemble, _clip_words, _norm, _word_rows, header_text

ROLE = {"watson": stream.p1.ROLE_PROF, "brady": stream.p1.ROLE_ME}
# names are masked and deleted in the training text, so the debaters' names go too
NAMES = frozenset({"brady", "bradys", "watson", "watsons"})
# words per second inside runs of speech, measured on four classes (Deepgram word times)
WPS = {"watson": 3.66, "brady": 3.77}


@dataclass
class LiveCfg:
    gap_s: float = 0.6            # silence between two lines
    start_s: float = 4.0          # the class "starts" this long before the first word
    seg_type: str = "activity"    # the type written on each "[segment]" line
    lead_s: float = 2.0           # hand up this long after the chosen moment
    tail_s: float = 1.0           # ...but at least this long before the turn ends
    min_in_s: float = 2.0         # no raise in a turn's first seconds
    show_top: float = 0.10        # show a raise if its score is in this top share of validation
    course: str = "CS156"
    session: int | None = None


def spoken_words(text: str) -> list[tuple[int, str]]:
    """(index among the line's space-separated words, the stream's word) for words that stay."""
    out = []
    for i, w in enumerate(text.split()):
        t = stream.causal.clean_token(stream.p1text.normalise(w))
        if t and t not in NAMES:
            out.append((i, t))
    return out


def layout(turns: list[dict], cfg: LiveCfg, durations: dict | None = None) -> pd.DataFrame:
    """start_s / end_s of every line."""
    t, rows = cfg.start_s, []
    for k, r in enumerate(turns):
        n = max(len(r["text"].split()), 1)
        d = float(durations[str(k)]) if durations and str(k) in durations else n / WPS[r["speaker"]]
        rows.append({"turn": k, "speaker": r["speaker"], "segment": int(r.get("segment", 1)),
                     "segment_title": r.get("segment_title") or "", "n_words": n,
                     "start_s": round(t, 3), "end_s": round(t + d, 3)})
        t += d + cfg.gap_s
    return pd.DataFrame(rows)


def debate_stream(turns: list[dict], lay: pd.DataFrame, header: str, cfg: LiveCfg,
                  hands: list[float] = ()) -> Stream:
    """The debate as a class stream, with a hand marker at each time in `hands`."""
    words = []
    for r, L in zip(turns, lay.itertuples()):
        step = (L.end_s - L.start_s) / L.n_words
        for i, tok in spoken_words(r["text"]):
            words.append({"start_s": L.start_s + i * step, "end_s": L.start_s + (i + 1) * step,
                          "text_norm": tok, "role": ROLE[r["speaker"]], "spk_hash": r["speaker"],
                          "w_idx": len(words)})
    rows = _word_rows(pd.DataFrame(words))
    t_end = float(lay["end_s"].max()) + DELTA_S
    first = lay.drop_duplicates("segment")
    for k, L in enumerate(first.itertuples()):
        label = " ".join(x for x in (_clip_words(_norm(L.segment_title), 12),
                                     f"({cfg.seg_type})" if cfg.seg_type else "") if x)
        at = 0.0 if k == 0 else L.start_s - cfg.gap_s / 2
        rows.append((at, _PRIO["segment"], k, "segment", "", "", f"\n[segment] {label}".rstrip()))
    for k, m in enumerate(np.arange(0.0, t_end + 1e-9, stream.MINUTE_EVERY_S)):
        rows.append((float(m), _PRIO["minute"], k, "minute", "", "", f"\n[minute {int(m // 60)}]"))
    for k, up in enumerate(sorted(hands)):
        rows.append((float(up), _PRIO["hand"], k, "hand", stream.p1.ROLE_ME, "", HAND))
    grid = np.arange(DELTA_S, t_end + 1e-9, DELTA_S)
    pts = pd.DataFrame({"t_s": grid, "excl_reason": "", "at_risk": True})
    emit, text, kind, role, dec = _assemble(rows, pts)
    return Stream(0, emit, text, kind, role, dec, header)


def header_from(config: dict, cfg: LiveCfg) -> str:
    s = config["session"]
    mats = {"learning_outcomes": [" ".join(str(x) for x in lo) for lo in s.get("los", [])],
            "study_guide": [s.get("study_guide", "")]}
    pcw = s.get("brady_pcw") or ""
    blocks = pd.DataFrame({"answer_text": [pcw]}) if pcw.strip() else None
    return header_text({"course_code": cfg.course, "session_no": cfg.session}, mats, blocks)


def _sentence_after(text: str, word_index: int) -> int:
    """How many sentences of the line are complete at that word (0 = inside the first)."""
    ends = [m.end() for m in re.finditer(r"[.!?…]+(?=\s|$)", text)]
    pos = len(" ".join(text.split()[: word_index + 1]))
    return int(sum(e <= pos for e in ends))


def place(turns: list[dict], lay: pd.DataFrame, header: str, cfg: LiveCfg, score_fn,
          val_z: np.ndarray) -> dict:
    """Raises in turn order; `score_fn(Stream) -> DataFrame(t_s, z, lp_now)`."""
    val_z = np.sort(np.asarray(val_z, float))
    pct = lambda z: float(np.searchsorted(val_z, z, side="right") / len(val_z))  # noqa: E731
    tau = float(np.quantile(val_z, 1 - cfg.show_top))
    hands, out = [], []
    for k in range(len(turns) - 1):
        if turns[k]["speaker"] != "watson" or turns[k + 1]["speaker"] != "brady":
            continue
        L = lay.iloc[k]
        st = debate_stream(turns, lay, header, cfg, hands).prefix(L.end_s + 1e-6)
        s = score_fn(st)
        m = s[(s["t_s"] >= L.start_s + cfg.min_in_s) & (s["t_s"] <= L.end_s)]
        row = {"turn": int(k), "segment": int(L.segment), "start_s": float(L.start_s),
               "end_s": float(L.end_s), "moments": int(len(m)), "raise": False}
        if len(m):
            b = m.loc[m["z"].idxmax()]
            up = max(min(float(b["t_s"]) + cfg.lead_s, L.end_s - cfg.tail_s), L.start_s + 1.0)
            w = int(min(max((up - L.start_s) / (L.end_s - L.start_s) * L.n_words, 0), L.n_words - 1))
            row |= {"best_t_s": float(b["t_s"]), "z": float(b["z"]), "val_percentile": pct(b["z"]),
                    "raise": bool(b["z"] >= tau), "hand_up_s": round(up, 2),
                    "hand_up_after_s": round(up - float(L.start_s), 2), "hand_up_at_word": w,
                    "after_sentence": _sentence_after(turns[k]["text"], w),
                    "turn_mean_z": float(m["z"].mean())}
            if row["raise"]:
                hands.append(up)
        out.append(row)
    final = score_fn(debate_stream(turns, lay, header, cfg, hands))
    idx = np.searchsorted(lay["start_s"].to_numpy(), final["t_s"].to_numpy(), side="right") - 1
    final["turn"] = np.clip(idx, 0, len(lay) - 1)
    final["speaker"] = lay["speaker"].to_numpy()[final["turn"]]
    final["val_percentile"] = [pct(z) for z in final["z"]]
    return {"settings": asdict(cfg), "threshold_z": tau, "lines": lay.to_dict("records"),
            "turns": out, "hands_s": [round(h, 2) for h in hands],
            "moments": final[["t_s", "turn", "speaker", "z", "lp_now", "val_percentile"]]
            .round(4).to_dict("records")}


# --------------------------------------------------------------------------- the GPU side


def model_scorer(data: Path, run_dir: Path, weights: str = "best.pt"):
    import torch
    from transformers import AutoTokenizer

    from . import encode
    from .chunks import assemble, collate, plan
    from .model import ModelCfg, build, to_device
    from .train import autocast, pick_device

    meta = json.loads((Path(data) / "meta.json").read_text())
    cfg = json.loads((Path(run_dir) / "config.json").read_text())
    device = pick_device()
    model = build(ModelCfg(**cfg["model"]), meta["markers"]["hand_first"], cfg["prior"], device)
    model.load_trainable(torch.load(Path(run_dir) / weights, map_location="cpu", weights_only=False)["trainable"])
    model.eval()
    tok = AutoTokenizer.from_pretrained(meta["tokenizer"])
    window, pad = cfg["train"]["window"], meta["markers"]["pad"]

    @torch.no_grad()
    def score(st: Stream) -> pd.DataFrame:
        a = encode.encode(st, tok)
        parts = []
        for c in plan(0, len(a["ids"]), len(a["header"]), window):
            b = collate([assemble(a, c)], pad)
            with autocast(device):
                s = model.score(to_device(b, device))
            parts.append(pd.DataFrame({"t_s": b["dec_t"], "z": s["z"], "lp_now": s["lp_now"]}))
        return pd.concat(parts, ignore_index=True).sort_values("t_s").reset_index(drop=True)

    return score


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, required=True, help="the encoded folder (meta.json)")
    ap.add_argument("--run", type=Path, required=True, help="the trained run (best.pt, scores_val.parquet)")
    ap.add_argument("--debate", type=Path, nargs="+", required=True, help="cand_seed*.jsonl files")
    ap.add_argument("--configs", type=Path, nargs="+", required=True, help="the segments' session files, in order")
    ap.add_argument("--durations", type=Path, default=None, help='{"<line index>": seconds}, for ONE debate')
    ap.add_argument("--out", type=Path, required=True, help="a folder: hand_<debate file name>.json")
    for f, d in asdict(LiveCfg()).items():
        if isinstance(d, float):
            ap.add_argument("--" + f.replace("_", "-"), type=float, default=d)
    ap.add_argument("--course", default=LiveCfg.course)
    a = ap.parse_args(argv)
    cfg = LiveCfg(**{f: getattr(a, f) for f, d in asdict(LiveCfg()).items() if isinstance(d, float)},
                  course=a.course)
    header = header_from(tomllib.loads(a.configs[0].read_text()), cfg)
    v = pd.read_parquet(a.run / "scores_val.parquet")
    val_z = v.loc[v["counted"], "z"].to_numpy()
    score = model_scorer(a.data, a.run)
    dur = json.loads(a.durations.read_text()) if a.durations else None
    a.out.mkdir(parents=True, exist_ok=True)
    for f in a.debate:
        turns = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        res = place(turns, layout(turns, cfg, dur), header, cfg, score, val_z)
        (a.out / f"hand_{f.stem}.json").write_text(json.dumps(res, indent=1))
        t = [r for r in res["turns"] if "z" in r]
        print(json.dumps({"debate": f.name, "lines": len(turns), "seconds": round(res["lines"][-1]["end_s"]),
                          "professor_turns_scored": len(t), "raises_shown": int(sum(r["raise"] for r in t)),
                          "best_percentiles": [round(r["val_percentile"], 3) for r in t],
                          "moments_in_top_5pct": int(sum(m["val_percentile"] >= .95 for m in res["moments"])),
                          "moments": len(res["moments"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
