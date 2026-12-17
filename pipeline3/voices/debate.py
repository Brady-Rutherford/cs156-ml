"""The debate, final: several takes per line, every take scored, the best passing one picked.

Run by `pod/run.sh speak` (one command; see there). The steps, each in the environment it needs:

    PY=~/p3v/envs/voxcpm/bin/python  EV=~/p3v/envs/eval/bin/python  AC=~/p3v/envs/accent/bin/python
    $PY -m voices.debate takes  --root ~/p3v --script FILE [--brady SPEC] [--watson SPEC] [--round R] [--lines 3,7]
    $EV -m voices.debate score  --root ~/p3v --script FILE     # Whisper WER, WavLM similarity, voicing, rate
    $AC -m voices.debate accent --root ~/p3v --script FILE     # Brady's takes: accent distance
    $PY -m voices.debate pick   --root ~/p3v --script FILE [--override 12=take3,20=take1] [--no-accent]
                                                               # exit 3 (needs.json) if a line has no passing take
    Single lines again (a script edited after voicing): add --revoice 20 to every step (in
    <script>@revoice/), pull, then on the Mac (no GPU):
    .venv/bin/python pipeline3/voices/debate.py merge --root pipeline3/private/voices/pod --script <name>

Voices (decided by the owner, by ear, 14-15 Dec 2026):
  Brady   SPEC "ft:r2:650:accent+long": his fine-tuned VoxCPM2 LoRA (run r2, step 650, the owner's
          final choice) with the accent-picked long reference. Step 704 of r1 with the default
          reference is refused (it sounded overfitted).
  Watson  SPEC "voxcpm2@heyman": VoxCPM2 zero-shot with the short "hey man" clip as reference;
          "ft:r1:650:heyman" (or ":long") uses his own fine-tune once it exists.
Takes per line: 4 per voice, split over its references (--seeds-* overrides, per reference);
another round of new seeds for any line without a passing take (run.sh MAX_ROUNDS).

Text spoken (light, documented normalisation; words are never rewritten):
  * "..." and "…" become a comma pause mid-line and a full stop at the end;
  * immediate repeats of the same word ("the the", "I I", "so so") are thinned to one, except
    intensifiers (very, really, no, yeah, ...): transcript-style stutters make cloned speech sound broken
    and make the WER check ambiguous; deliberate emphasis is kept;
  * "[name]"/"[me]" placeholders from the masked training text are dropped (never read out);
  * the first letter is capitalised, a final full stop added when the line has no end mark;
  * a line opening with "hey man" becomes "Hey man, <rest>" with the rest kept as the same
    sentence (lower-case start, no full stop after "man"), so it is said briskly as an opener;
  * a forced_prefix missing from the text is put in front.

Scores per take: WER of Whisper large-v3 against the spoken text; WavLM-large speaker similarity to
the person's real held-out clips; voicing (voiced share, HNR, longest active-but-unvoiced run,
share of whisper-like runs, voicing of the first 2 s); speaking rate (words per second of active
speech); raw level before normalisation; Brady: accent JS distance to his real classroom profile
and the Indian / US / British masses (Vox-Profile).

Pick, per line, among passing takes:
  pass = WER <= --max-wer (0.15) and not whispered/breathy (see breath_reasons) and a plausible
         rate (0.6-1.6x the person's real median)
  rank = WER in steps of 0.05, then Brady: accent JS (lower first); Watson: "snappy" (rate up
         to 1.15x his real median, faster first), then HNR, then similarity.
Outputs in ~/p3v/out/speak/<script>/: AIGEN_line_<iii>_<speaker>.wav (the chosen take, mono,
the model's rate, loudness -20 LUFS for both voices), durations.json, manifest.jsonl (scores of the
chosen take, the choice, the label), picks.csv (every take, its scores, why it failed, which was
chosen: the table for hand overrides), takes/ (every take, kept), and AIGEN_debate_<script>.wav
(all lines in order after the tone marker). Every generated file carries the AI-generated INFO tag.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from voices import audio, tts  # noqa: E402

DEFAULT_SPEC = {"brady": "ft:r2:650:accent+long", "watson": "voxcpm2@heyman"}
TAKES = 4                                          # takes per line, split over the voice's references
DEFAULT_SEEDS = {"brady": None, "watson": None}    # None: TAKES / number of references
REFUSED = {("brady", "r1", 704, "default")}        # (person, run, step, reference) heard as overfitted
KEEP_REPEATS = {"very", "really", "no", "yeah", "yes", "bye", "ha", "much", "many", "more", "far", "long"}
LUFS = -20.0
EXIT_NEEDS = 3


# --------------------------------------------------------------------------- script and text


def read_debate(path: Path) -> list[dict]:
    """Lines in file order. Rows: speaker (brady|watson, aliases accepted), text, and optional
    turn, segment, segment_title, forced_prefix, line (an explicit index; else the row number)."""
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    out = []
    for k, r in enumerate(rows):
        sp = tts.SPEAKERS.get(str(r.get("speaker", "")).strip().lower())
        if sp is None:
            raise SystemExit(f"script row {k + 1}: unknown speaker {r.get('speaker')!r}")
        out.append({"line": int(r.get("line", k)), "speaker": sp, "text": str(r.get("text", "")),
                    "turn": r.get("turn"), "segment": r.get("segment"), "segment_title": r.get("segment_title"),
                    "forced_prefix": r.get("forced_prefix") or ""})
    if len({r["line"] for r in out}) != len(out):
        raise SystemExit("line indices repeat in the script")
    return out


_HEYMAN = re.compile(r"^\s*hey[\s,]+man\b[\s,.!?;:…\-]*", re.IGNORECASE)


def spoken_text(text: str, forced_prefix: str = "") -> tuple[str, dict]:
    """The text the model is given, and what was changed (counts only)."""
    t = " ".join(str(text).split())
    notes = {"ellipses": 0, "repeats_thinned": 0, "placeholders_dropped": 0, "prefix_added": False}
    fp = " ".join(str(forced_prefix).split())
    if fp and not t.lower().startswith(fp.lower().rstrip(",. ")):
        t = f"{fp} {t}"
        notes["prefix_added"] = True
    n = len(re.findall(r"\[(?:name|me)\]", t, re.IGNORECASE))
    t = re.sub(r"\s*\[(?:name|me)\]\s*", " ", t, flags=re.IGNORECASE)
    notes["placeholders_dropped"] = n
    notes["ellipses"] = len(re.findall(r"\.{2,}|…", t))
    t = re.sub(r"\s*(?:\.{2,}|…)\s*$", ".", t)                   # at the end: a full stop
    t = re.sub(r"\s*(?:\.{2,}|…)\s*", ", ", t)                   # mid-line: a comma pause
    words, out = t.split(), []
    for w in words:
        key = re.sub(r"[^\w']", "", w).lower()
        prev = re.sub(r"[^\w']", "", out[-1]).lower() if out else None
        if out and key and key == prev and key not in KEEP_REPEATS and not re.search(r"[.!?,;:]$", out[-1]):
            notes["repeats_thinned"] += 1             # keep the first, drop the repeat ...
            end = re.search(r"[.!?,;:]+$", w)
            if end:                                   # ... but not the punctuation it carried
                out[-1] = out[-1] + end.group(0)
            continue
        out.append(w)
    t = " ".join(out)
    t = re.sub(r"\s+([,.!?;:])", r"\1", t)
    t = re.sub(r",\s*,+", ",", t)
    t = re.sub(r"^[,\s]+", "", t)
    m = _HEYMAN.match(t)
    if m:
        rest = t[m.end():].strip()
        if rest and rest[0].isupper() and not re.match(r"^(I\b|I'|[A-Z]{2,})", rest):
            rest = rest[0].lower() + rest[1:]
        t = "Hey man, " + rest if rest else "Hey man!"
    elif t:
        t = t[0].upper() + t[1:]
    if t and not re.search(r"[.!?]$", t):
        t = t.rstrip(",;:") + "."
    return t, notes


# --------------------------------------------------------------------------- voices


def seeds_per_ref(spec: dict, given: int | None) -> int:
    return given if given else -(-TAKES // max(1, len(spec["refs"])))


def parse_spec(spec: str, person: str = "brady") -> dict:
    """'ft:<run>:<step>[:<ref>,<ref>]' (the person's fine-tuned VoxCPM2 LoRA from
    runs/ft/<person>/<run>) or '<model>[@<variant>]' (zero-shot)."""
    if spec.startswith("ft:"):
        parts = spec.split(":")
        if len(parts) < 3:
            raise SystemExit(f"bad voice spec {spec!r}: ft:<run>:<step>[:<refs>]")
        refs = [r for r in (parts[3].split(",") if len(parts) > 3 and parts[3] else ["default"]) if r]
        run, step = parts[1], int(parts[2])
        for r in refs:
            if (person, run, step, r) in REFUSED:
                raise SystemExit(f"{person} {run} step {step} with the {r} reference is refused (heard as overfitted)")
        return {"kind": "ft", "run": run, "step": step, "refs": refs, "model": "voxcpm2"}
    model, _, variant = spec.partition("@")
    return {"kind": "zero", "model": model, "refs": [variant or "default"]}


def backend_for(root: Path, person: str, spec: dict, fake: bool, device: str = "cuda"):
    if fake:
        be = tts.Fake(sr=24000)
        return be
    if spec["kind"] == "ft":
        from voices import ft
        ckpt = ft.run_dir(root, person, spec["run"]) / "ckpt" / f"step_{spec['step']:07d}"
        if not (ckpt / "lora_config.json").exists():
            raise SystemExit(f"no checkpoint {ckpt}")
        return ft.LoRAVoxCPM2(root, ckpt, device)
    return tts.BACKENDS[spec["model"]](root, device=device, variant=tts.Variant())


# --------------------------------------------------------------------------- files


def speak_dir(root: Path, script: Path, revoice: bool = False) -> Path:
    """out/speak/<script>/, or out/speak/<script>@revoice/ when single lines are voiced again (kept
    apart so a pull never overwrites the full debate's files; `merge` folds them in on the Mac)."""
    return Path(root) / "out" / "speak" / (Path(script).stem + ("@revoice" if revoice else ""))


def take_id(line: int, take: str) -> str:
    return f"{line}:{take}"


def _jsonl(path: Path) -> list[dict]:
    return tts.read_jsonl(path) if path.exists() else []


def _append(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


# --------------------------------------------------------------------------- takes


def purge_stale(d: Path, rows: list[dict]) -> int:
    """Drop takes (and their scores) whose spoken text is no longer the line's: a line edited in the
    script is voiced from scratch. Returns how many takes went."""
    now = {r["line"]: spoken_text(r["text"], r["forced_prefix"])[0] for r in rows}
    takes = _jsonl(d / "takes.jsonl")
    stale = [t for t in takes if now.get(t["line"]) != t["text_spoken"]]
    if not stale:
        return 0
    gone = {take_id(t["line"], t["take"]) for t in stale}
    for t in stale:
        (d / t["file"]).unlink(missing_ok=True)
    tts.write_jsonl(d / "takes.jsonl", [t for t in takes if take_id(t["line"], t["take"]) not in gone])
    for name in ("scores.jsonl", "accent.jsonl"):
        if (d / name).exists():
            tts.write_jsonl(d / name, [x for x in _jsonl(d / name) if x["take_id"] not in gone])
    return len(stale)


def cmd_takes(root: Path, script: Path, specs: dict[str, str], seeds: dict[str, int | None], rnd: int = 0,
              lines: set[int] | None = None, fake: bool = False, max_gpu_gb: float = 20.0,
              revoice: bool = False) -> dict:
    d = speak_dir(root, script, revoice)
    rows = read_debate(script)
    index = tts.load_index(root)
    purged = purge_stale(d, rows)
    existing = _jsonl(d / "takes.jsonl")
    done = {(t["line"], t["ref"], t["seed"]) for t in existing}
    count = {}
    for t in existing:
        count[t["line"]] = count.get(t["line"], 0) + 1
    gpu = {"device": "cpu"} if fake else tts.gpu_setup(max_gpu_gb)
    made = []
    for person in tts.PEOPLE:
        mine = [r for r in rows if r["speaker"] == person and (lines is None or r["line"] in lines)]
        if not mine:
            continue
        spec = parse_spec(specs[person], person)
        n_seeds = seeds_per_ref(spec, seeds.get(person))
        missing = [(r["line"], v, tts.seed_for("debate", Path(script).stem, r["line"], v, s, rnd))
                   for r in mine for v in spec["refs"] for s in range(n_seeds)]
        if all(m in done for m in missing):
            continue                                  # nothing new for this voice: no model load
        refs = {v: tts.build_refs(root, index, spec["model"], tts.parse_variant(v, spec["model"]))[person]
                for v in spec["refs"]}
        be = backend_for(root, person, spec, fake, gpu.get("device", "cuda"))
        be.tag = "speak"
        for r in mine:
            text, notes = spoken_text(r["text"], r["forced_prefix"])
            for v, ref in refs.items():
                for s in range(n_seeds):
                    seed = tts.seed_for("debate", Path(script).stem, r["line"], v, s, rnd)
                    if (r["line"], v, seed) in done:
                        continue
                    count[r["line"]] = count.get(r["line"], 0) + 1
                    tk = f"take{count[r['line']]}"
                    t0 = time.monotonic()
                    x, sr, chunks = tts.synth_text(be, text, ref, seed)
                    wall = time.monotonic() - t0
                    name = f"AIGEN_take_{r['line']:03d}_{person}_{tk}.wav"
                    audio.write_wav(d / "takes" / name, x, sr, audio.ai_info(
                        f"debate line {r['line']}, {tk}, {person} voice", f"spec={specs[person]}; ref={v}"))
                    act = audio.voicing(x, sr)["active_dbfs"]
                    row = {"line": r["line"], "speaker": person, "take": tk, "round": rnd, "spec": specs[person],
                           "ref": v, "ref_clips": list(ref.clip_ids), "seed": seed, "file": f"takes/{name}",
                           "text_spoken": text, "notes": notes, "sr": sr, "dur_s": round(len(x) / sr, 3),
                           "level_raw_dbfs": act, "chunks": chunks, "synth_s": round(wall, 2),
                           "label": audio.AI_LABEL, "ai_generated": True}
                    _append(d / "takes.jsonl", [row])
                    made.append(row)
        del be
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
    return {"takes_made": len(made), "stale_takes_removed": purged, "lines": len({m["line"] for m in made}), "round": rnd,
            "audio_s": round(sum(m["dur_s"] for m in made), 1), "gpu_peak_gb": None if fake else tts.gpu_peak_gb()}


# --------------------------------------------------------------------------- scores


def real_stats(root: Path) -> dict:
    """Per person, from the real reference and held-out clips: voicing percentiles and the median
    speaking rate (words per second of active speech), the yardsticks of the pick rules."""
    out = {}
    for p in tts.PEOPLE:
        v, rates = [], []
        for r in tts.load_index(root, extra=False):
            if r["person"] != p or r["split"] not in ("ref", "heldout"):
                continue
            x, sr = audio.read_wav(Path(r["path"]))
            f = audio.voicing(x, sr)
            v.append([f["voiced_share"], f["hnr_db"], f["unvoiced_run_max_s"], f["voiced_share_head"]])
            span = active_span(x, sr)
            if span > 0 and r.get("n_words"):
                rates.append(r["n_words"] / span)
        v = np.array(v, float)
        out[p] = {"voiced_p5": float(np.nanpercentile(v[:, 0], 5)), "hnr_p5": float(np.nanpercentile(v[:, 1], 5)),
                  "hnr_med": float(np.nanmedian(v[:, 1])), "uv_run_p95": float(np.nanpercentile(v[:, 2], 95)),
                  "head_p5": float(np.nanpercentile(v[:, 3], 5)),
                  "rate_med": float(np.median(rates)) if rates else float("nan"), "n": int(len(v))}
    return out


def active_span(x: np.ndarray, sr: int) -> float:
    """Seconds from the first to the last active 10 ms frame."""
    p = audio.frame_power(x, sr)
    act, _ = audio.activity(p)
    idx = np.flatnonzero(act)
    return float((idx[-1] - idx[0] + 1) * 0.01) if len(idx) else 0.0


def cmd_score(root: Path, script: Path, embedders: list, asr, revoice: bool = False) -> dict:
    """Whisper WER, similarity, voicing and rate for every take not scored yet."""
    from voices import checks

    d = speak_dir(root, script, revoice)
    takes = _jsonl(d / "takes.jsonl")
    scored = {s["take_id"] for s in _jsonl(d / "scores.jsonl")}
    if not (d / "real_stats.json").exists():
        tts.write_json(d / "real_stats.json", real_stats(root))
    index = tts.load_index(root, extra=False)
    held = {p: [r for r in index if r["person"] == p and r["split"] == "heldout"] for p in tts.PEOPLE}
    emb = {e.name: {p: [checks.unit(e(checks.load16(Path(r["path"])))) for r in held[p]] for p in tts.PEOPLE}
           for e in embedders}
    new = []
    for t in takes:
        tid = take_id(t["line"], t["take"])
        if tid in scored:
            continue
        x, sr = audio.read_wav(d / t["file"])
        x16 = audio.resample(x, sr, 16000)
        row = {"take_id": tid, "line": t["line"], "take": t["take"], "speaker": t["speaker"]}
        row.update(checks.wer_both(t["text_spoken"], asr(x16), asr))
        for e in embedders:
            g = checks.unit(e(x16))
            row[f"{e.name}.sim_heldout"] = round(float(np.mean([checks.cos(g, h) for h in emb[e.name][t["speaker"]]])), 4)
        row.update(audio.voicing(x, sr))
        span = active_span(x, sr)
        row["rate_wps"] = round(len(t["text_spoken"].split()) / span, 3) if span > 0 else None
        new.append(row)
    _append(d / "scores.jsonl", new)
    return {"scored": len(new)}


def cmd_accent(root: Path, script: Path, model, revoice: bool = False) -> dict:
    """Brady's takes: JS distance to his real classroom profile and the group masses."""
    from voices import checks

    d = speak_dir(root, script, revoice)
    done = {s["take_id"] for s in _jsonl(d / "accent.jsonl")}
    takes = [t for t in _jsonl(d / "takes.jsonl") if t["speaker"] == "brady" and take_id(t["line"], t["take"]) not in done]
    if not takes:
        return {"scored": 0}
    index = tts.load_index(root, extra=False)
    real = [model(checks.load16(Path(r["path"])))[0] for r in index
            if r["person"] == "brady" and r["split"] in ("ref", "heldout")]
    profile = np.mean(real, 0)
    rows = []
    for t in takes:
        p, _ = model(checks.load16(d / t["file"]))
        rows.append({"take_id": take_id(t["line"], t["take"]), "accent_js": checks._js(p, profile),
                     **checks._group_mass(p, tuple(model.labels), model.groups)})
    _append(d / "accent.jsonl", rows)
    return {"scored": len(rows)}


# --------------------------------------------------------------------------- pick


def breath_reasons(s: dict, real: dict, line_loudest_dbfs: float, level_raw: float, opens_heyman: bool) -> list[str]:
    """Why a take counts as whispered or breathy (empty: it does not). Thresholds from the
    person's real clips (real_stats): calibrated on 14 Dec on Watson's 31 real clips and the nine
    "hey man" takes: no real clip has an active-but-unvoiced run over 0.25 s (p95), and the
    long-reference takes he heard as breathy are the ones 4-6 dB quieter with a below-median HNR."""
    out = []
    if s.get("unvoiced_run_max_s", 0) > max(0.35, real["uv_run_p95"] + 0.1):
        out.append("whispered stretch")
    if s.get("whisper_share", 0) > 0.10:
        out.append("whisper share")
    if s.get("voiced_share", 1) < real["voiced_p5"] - 0.08:
        out.append("low voicing")
    if s.get("hnr_db", 99) < real["hnr_p5"] - 1.0:
        out.append("low HNR")
    if opens_heyman and s.get("voiced_share_head", 1) < real["head_p5"] - 0.08:
        out.append("breathy opening")
    if level_raw <= line_loudest_dbfs - 4.0 and s.get("hnr_db", 99) < real["hnr_med"]:
        out.append("breathy (quiet, low HNR)")
    return out


def evaluate(root: Path, script: Path, max_wer: float = 0.15, revoice: bool = False,
             need_accent: bool = True) -> list[dict]:
    """Every take with its scores, pass/fail reasons and rank key."""
    d = speak_dir(root, script, revoice)
    takes = _jsonl(d / "takes.jsonl")
    sc = {s["take_id"]: s for s in _jsonl(d / "scores.jsonl")}
    ac = {s["take_id"]: s for s in _jsonl(d / "accent.jsonl")}
    real = json.loads((d / "real_stats.json").read_text())
    loudest = {}
    for t in takes:
        loudest[t["line"]] = max(loudest.get(t["line"], -999.0), t["level_raw_dbfs"])
    rows = []
    for t in takes:
        tid = take_id(t["line"], t["take"])
        s, a = sc.get(tid), ac.get(tid, {})
        r = {**t, **(s or {}), **a, "take_id": tid}
        reasons = []
        if s is None:
            reasons.append("not scored")
        else:
            w = s.get("wer_whisper_norm", s.get("wer"))
            r["wer_used"] = w
            if w is None or w > max_wer:
                reasons.append(f"WER {w}")
            rr = real[t["speaker"]]
            reasons += breath_reasons(s, rr, loudest[t["line"]], t["level_raw_dbfs"],
                                      t["text_spoken"].startswith("Hey man"))
            rate = s.get("rate_wps")
            if rr["rate_med"] == rr["rate_med"] and (rate is None or not (0.6 * rr["rate_med"] <= rate <= 1.6 * rr["rate_med"])):
                reasons.append(f"implausible rate {rate}")
            if t["speaker"] == "brady" and need_accent and "accent_js" not in a:
                reasons.append("no accent score")
        r["fail"] = "; ".join(reasons)
        rr = real[t["speaker"]]
        snappy = min((r.get("rate_wps") or 0) / rr["rate_med"], 1.15) if rr["rate_med"] == rr["rate_med"] else 0
        sim = r.get("wavlm_large_sv.sim_heldout") or r.get("fake_mfcc.sim_heldout") or 0.0
        person_key = (r.get("accent_js", 9.0),) if t["speaker"] == "brady" else (-snappy, -(r.get("hnr_db") or 0))
        r["rank"] = [round((r.get("wer_used") if r.get("wer_used") is not None else 9) / 0.05)] + list(person_key) + [-sim]
        rows.append(r)
    return rows


def parse_overrides(s: str) -> dict[int, str]:
    out = {}
    for part in (s or "").split(","):
        if part.strip():
            k, _, v = part.partition("=")
            out[int(k)] = v.strip()
    return out


def cmd_pick(root: Path, script: Path, overrides: dict[int, str], max_wer: float = 0.15, gap_s: float = 0.6,
             revoice: set[int] | None = None, need_accent: bool = True) -> int:
    """Choose a take per line and write the outputs. With `revoice`, only those lines, in the
    @revoice folder, without the combined track (`merge` on the Mac folds them in)."""
    d = speak_dir(root, script, bool(revoice))
    lines = [ln for ln in read_debate(script) if not revoice or ln["line"] in revoice]
    rows = evaluate(root, script, max_wer, bool(revoice), need_accent)
    chosen, needs = {}, []
    for ln in lines:
        mine = [r for r in rows if r["line"] == ln["line"]]
        if ln["line"] in overrides:
            pick = next((r for r in mine if r["take"] == overrides[ln["line"]]), None)
            if pick is None:
                raise SystemExit(f"override: line {ln['line']} has no {overrides[ln['line']]}")
            chosen[ln["line"]] = {**pick, "chosen_by": "override"}
            continue
        ok = sorted([r for r in mine if not r["fail"]], key=lambda r: r["rank"])
        if ok:
            chosen[ln["line"]] = {**ok[0], "chosen_by": "rules"}
        else:
            needs.append(ln["line"])
    with open(d / "picks.csv", "w", newline="") as f:
        cols = ["line", "speaker", "take", "round", "ref", "seed", "dur_s", "wer_used", "accent_js", "indian", "us",
                "british", "rate_wps", "voiced_share", "hnr_db", "unvoiced_run_max_s", "whisper_share", "voiced_share_head",
                "level_raw_dbfs", "wavlm_large_sv.sim_heldout", "fail", "chosen"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["line"], r["rank"])):
            w.writerow({**r, "chosen": chosen.get(r["line"], {}).get("take") == r["take"]})
    if needs:
        tts.write_json(d / "needs.json", {"lines": needs})
        print(json.dumps({"no_passing_take": needs}))
        return EXIT_NEEDS
    (d / "needs.json").unlink(missing_ok=True)
    durations, manifest, xs, sr0 = {}, [], [], None
    for ln in lines:
        c = chosen[ln["line"]]
        x, sr = audio.read_wav(d / c["file"])
        x, gain = audio.normalise_loudness(x, sr, LUFS)
        sr0 = sr0 or sr
        if sr != sr0:
            raise SystemExit("takes came back at different sample rates")
        name = f"AIGEN_line_{ln['line']:03d}_{ln['speaker']}.wav"
        audio.write_wav(d / name, x, sr, audio.ai_info(f"debate line {ln['line']}, {ln['speaker']} voice",
                                                       f"spec={c['spec']}; ref={c['ref']}; {c['take']}"))
        durations[str(ln["line"])] = round(len(x) / sr, 3)
        manifest.append({"line": ln["line"], "speaker": ln["speaker"], "turn": ln["turn"], "segment": ln["segment"],
                         "segment_title": ln["segment_title"], "text": ln["text"], "text_spoken": c["text_spoken"],
                         "notes": c.get("notes"), "file": name, "dur_s": durations[str(ln["line"])], "sr": sr,
                         "take": c["take"], "chosen_by": c["chosen_by"], "spec": c["spec"], "ref": c["ref"],
                         "seed": c["seed"], "gain_db": round(gain, 2),
                         "scores": {k: c.get(k) for k in ("wer_used", "wer", "wer_whisper_norm", "accent_js", "indian", "us",
                                                          "british", "south_african", "rate_wps", "voiced_share", "hnr_db",
                                                          "unvoiced_run_max_s", "whisper_share", "voiced_share_head",
                                                          "level_raw_dbfs", "wavlm_large_sv.sim_heldout")},
                         "fail_if_override": c.get("fail") or "", "label": audio.AI_LABEL, "ai_generated": True})
        xs.append(x)
    tts.write_json(d / "durations.json", durations)
    tts.write_jsonl(d / "manifest.jsonl", manifest)
    if revoice:
        summary = {"revoiced_lines": sorted(revoice), "seconds": round(sum(durations.values()), 1), "takes": len(rows),
                   "takes_failed": sum(bool(r["fail"]) for r in rows),
                   "next": "pull, then on the Mac: python pipeline3/voices/debate.py merge --script <name>"}
        tts.write_json(d / "summary.json", summary)
        print(json.dumps(summary))
        return 0
    track, spans = audio.combine(xs, sr0, gap_s, marker=audio.tone_marker(sr0))
    tname = f"AIGEN_debate_{Path(script).stem}.wav"
    audio.write_wav(d / tname, track, sr0, audio.ai_info(f"debate '{Path(script).stem}'",
                                                          "voices of Brady and Watson, cloned with consent"))
    tts.write_json(d / "combined.json", {"file": tname, "lines": len(xs), "gap_s": gap_s, "label": audio.AI_LABEL,
                                         "spans": [{"line": ln["line"], "speaker": ln["speaker"], **sp}
                                                   for ln, sp in zip(lines, spans, strict=True)]})
    summary = {"lines": len(lines), "seconds": round(sum(durations.values()), 1),
               "overrides": sorted(overrides), "takes": len(rows), "takes_failed": sum(bool(r["fail"]) for r in rows),
               "brady_refs_chosen": {v: sum(1 for c in chosen.values() if c["speaker"] == "brady" and c["ref"] == v)
                                     for v in sorted({c["ref"] for c in chosen.values() if c["speaker"] == "brady"})}}
    tts.write_json(d / "summary.json", summary)
    print(json.dumps(summary))
    return 0


# --------------------------------------------------------------------------- CLI


def merge(pod_root: Path, stem: str, gap_s: float | None = None) -> dict:
    """On the Mac, no GPU: fold re-voiced lines (out/speak/<stem>@revoice/, pulled) into the full
    debate (out/speak/<stem>/): the replaced line files go to replaced/<time>/, manifest.jsonl and
    durations.json are updated, and AIGEN_debate_<stem>.wav and combined.json are rebuilt from every
    line file in script order."""
    main_d = Path(pod_root) / "out" / "speak" / stem
    rv = Path(pod_root) / "out" / "speak" / f"{stem}@revoice"
    if not (main_d / "manifest.jsonl").exists() or not (rv / "manifest.jsonl").exists():
        raise SystemExit(f"need both {main_d.name}/manifest.jsonl and {rv.name}/manifest.jsonl (pull first)")
    man = {r["line"]: r for r in tts.read_jsonl(main_d / "manifest.jsonl")}
    new = tts.read_jsonl(rv / "manifest.jsonl")
    durations = json.loads((main_d / "durations.json").read_text())
    backup = main_d / "replaced" / time.strftime("%Y%m%d-%H%M%S")
    backup.mkdir(parents=True, exist_ok=True)
    for r in new:
        if r["line"] not in man:
            raise SystemExit(f"line {r['line']} is not in the voiced debate")
        old = main_d / man[r["line"]]["file"]
        if old.exists():
            old.replace(backup / old.name)
        x, sr = audio.read_wav(rv / r["file"])
        audio.write_wav(main_d / r["file"], x, sr, audio.read_info(rv / r["file"]))
        man[r["line"]] = {**r, "revoiced": time.strftime("%Y-%m-%d %H:%M")}
        durations[str(r["line"])] = r["dur_s"]
    order = sorted(man)
    tts.write_jsonl(main_d / "manifest.jsonl", [man[k] for k in order])
    tts.write_json(main_d / "durations.json", {str(k): durations[str(k)] for k in order})
    old_comb = json.loads((main_d / "combined.json").read_text()) if (main_d / "combined.json").exists() else {}
    gap = gap_s if gap_s is not None else old_comb.get("gap_s", 0.6)
    xs, sr0 = [], None
    for k in order:
        x, sr = audio.read_wav(main_d / man[k]["file"])
        sr0 = sr0 or sr
        if sr != sr0:
            raise SystemExit("line files at different sample rates")
        xs.append(x)
    track, spans = audio.combine(xs, sr0, gap, marker=audio.tone_marker(sr0))
    tname = f"AIGEN_debate_{stem}.wav"
    if (main_d / tname).exists():
        (main_d / tname).replace(backup / tname)
    audio.write_wav(main_d / tname, track, sr0, audio.ai_info(f"debate '{stem}'", "voices of Brady and Watson, cloned with consent"))
    tts.write_json(main_d / "combined.json", {"file": tname, "lines": len(xs), "gap_s": gap, "label": audio.AI_LABEL,
                                              "spans": [{"line": k, "speaker": man[k]["speaker"], **sp}
                                                        for k, sp in zip(order, spans, strict=True)]})
    return {"merged_lines": [r["line"] for r in new], "lines": len(order), "seconds": round(len(track) / sr0, 1),
            "replaced_kept_in": str(backup.relative_to(main_d))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["takes", "score", "accent", "pick", "text", "merge"])
    ap.add_argument("--root", type=Path, required=True, help="~/p3v on the pod; for merge on the Mac: "
                                                             "pipeline3/private/voices/pod")
    ap.add_argument("--script", type=Path, required=True)
    ap.add_argument("--brady", default=DEFAULT_SPEC["brady"])
    ap.add_argument("--watson", default=DEFAULT_SPEC["watson"])
    ap.add_argument("--seeds-brady", type=int, default=DEFAULT_SEEDS["brady"], help="seeds per reference")
    ap.add_argument("--seeds-watson", type=int, default=DEFAULT_SEEDS["watson"])
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--lines", default="", help="only these line indices (comma-separated)")
    ap.add_argument("--revoice", default="", help="voice only these lines again, in <script>@revoice/")
    ap.add_argument("--override", default="", help="e.g. 12=take3,20=take1")
    ap.add_argument("--max-wer", type=float, default=0.15)
    ap.add_argument("--no-accent", action="store_true", help="pick: no accent scores (no accent environment)")
    ap.add_argument("--max-gpu-gb", type=float, default=20.0)
    ap.add_argument("--fake", action="store_true", help="plumbing tests: fake voices, checks and accent model")
    args = ap.parse_args(argv)
    root = args.root.expanduser()
    if args.command == "merge":
        print(json.dumps(merge(root, Path(args.script).stem)))
        return 0
    script = args.script if args.script.exists() else root / "data" / "scripts" / args.script
    if not script.exists():
        raise SystemExit(f"no script {args.script}")
    revoice = {int(x) for x in args.revoice.split(",") if x.strip()} or None
    rv = bool(revoice)
    if args.command == "text":                       # what would be spoken: counts of changes only
        rows = read_debate(script)
        notes = [spoken_text(r["text"], r["forced_prefix"])[1] for r in rows]
        print(json.dumps({"lines": len(rows), "words": sum(len(spoken_text(r["text"], r["forced_prefix"])[0].split()) for r in rows),
                          **{k: sum(n[k] for n in notes) for k in ("ellipses", "repeats_thinned", "placeholders_dropped")},
                          "prefixes_added": sum(n["prefix_added"] for n in notes),
                          "heyman_lines": sum(spoken_text(r["text"], r["forced_prefix"])[0].startswith("Hey man") for r in rows)}))
        return 0
    if args.command == "takes":
        lines = {int(x) for x in args.lines.split(",") if x.strip()} or revoice
        if revoice and lines - revoice:
            raise SystemExit("--lines must lie within --revoice")
        res = cmd_takes(root, script, {"brady": args.brady, "watson": args.watson},
                        {"brady": args.seeds_brady, "watson": args.seeds_watson}, args.round, lines, args.fake,
                        args.max_gpu_gb, rv)
    elif args.command == "score":
        from voices import checks
        d = speak_dir(root, script, rv)
        scored = {x["take_id"] for x in _jsonl(d / "scores.jsonl")}
        if all(take_id(t["line"], t["take"]) in scored for t in _jsonl(d / "takes.jsonl")):
            print(json.dumps({"scored": 0}))
            return 0
        if args.fake:
            embedders, asr = [checks.FakeEmbed()], PerfectASR(root, script, rv)
        else:
            gpu = tts.gpu_setup(args.max_gpu_gb)
            embedders, asr = checks.load_models(root, gpu.get("device", "cuda"))
        res = cmd_score(root, script, embedders, asr, rv)
    elif args.command == "accent":
        from voices import checks
        d = speak_dir(root, script, rv)
        done = {x["take_id"] for x in _jsonl(d / "accent.jsonl")}
        if all(take_id(t["line"], t["take"]) in done for t in _jsonl(d / "takes.jsonl") if t["speaker"] == "brady"):
            print(json.dumps({"scored": 0}))
            return 0
        model = checks.FakeAccent() if args.fake else checks.load_accent(root, tts.gpu_setup(args.max_gpu_gb).get("device", "cuda"))
        res = cmd_accent(root, script, model, rv)
    else:
        return cmd_pick(root, script, parse_overrides(args.override), args.max_wer, revoice=revoice,
                        need_accent=not args.no_accent)
    print(json.dumps(res))
    return 0


class PerfectASR:
    """For plumbing tests: hears each take's own text (looked up by the audio's content)."""
    name = "perfect_asr"
    normalise = None

    @staticmethod
    def _key(x16: np.ndarray) -> str:
        import hashlib
        return hashlib.md5(np.asarray(x16, np.float32).tobytes()).hexdigest()

    def __init__(self, root: Path, script: Path, revoice: bool = False):
        self.by_key = {}
        d = speak_dir(root, script, revoice)
        for t in _jsonl(d / "takes.jsonl"):
            x, sr = audio.read_wav(d / t["file"])
            self.by_key[self._key(audio.resample(x, sr, 16000))] = t["text_spoken"]

    def __call__(self, x16: np.ndarray) -> str:
        return self.by_key.get(self._key(x16), "")


if __name__ == "__main__":
    sys.exit(main())
