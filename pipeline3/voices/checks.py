"""Objective checks of the cloned voices, run on the pod next to synthesis (the `eval` env).

    ~/p3v/envs/eval/bin/python -m voices.checks --root ~/p3v refs     # before synthesis
    ~/p3v/envs/eval/bin/python -m voices.checks --root ~/p3v score    # after it

refs   Speaker embeddings of every real clip. Per clip: cosine to the person's reference
       centroid (leave-one-out for reference clips) and to the other person's centroid; a clip
       closer to the other person, or far below the person's typical score, is flagged (listen
       to it; drop it with --ref on tts.py if needed). The reference clip for cloning is the
       unflagged 7-12 s clip closest to its person's leave-one-out centroid (chosen_refs.json).
       Ceiling and floor for the similarity scores: real held-out clips against each other and
       against the reference prompt (same person), and Brady's against Watson's. Whisper's WER
       on the real held-out clips is the ASR's own error on this audio.
score  For every generated file (smoke, listen, speak lines; combined tracks are skipped):
       sim_prompt   cosine to the reference clip the model was given (Seed-TTS-eval's SIM)
       sim_heldout  mean cosine to the person's real held-out clips (other classes)
       sim_same     listen only: cosine to the real held-out clip with the same words
       sim_other    mean cosine to the other person's held-out clips (should stay low)
       wer          Whisper large-v3 transcript against the input text, two normalisers
       The real held-out clips are scored the same way as a "real" row.

Speaker models: Seed-TTS-eval's WavLM-large + ECAPA-TDNN (`wavlm_large_sv`, the scale published
SIM numbers use; loaded with the open-tts-leaderboard scorer) and microsoft/wavlm-base-plus-sv
(`wavlm_base_plus_sv`, a compressed scale: different speakers often score 0.8). Outputs (numbers,
plus Whisper's transcripts of generated audio) go to ROOT/out/checks/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from voices import audio, pins, tts  # noqa: E402

SR = 16000
PEOPLE = tts.PEOPLE


def other(person: str) -> str:
    return PEOPLE[1 - PEOPLE.index(person)]


def load16(path: Path) -> np.ndarray:
    x, sr = audio.read_wav(path)
    return audio.resample(x, sr, SR)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


# --------------------------------------------------------------------------- models


class SVLarge:
    """Seed-TTS-eval's speaker model through the pinned open-tts-leaderboard scorer."""
    name = "wavlm_large_sv"

    def __init__(self, root: Path, device: str):
        import torch

        vendor = Path(root) / "vendor"
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        import score_similarity as ss  # pinned copy fetched by setup.sh

        e = pins.EVAL["sv_ckpt"]
        ckpt = Path(root) / "models" / "sv_ckpt" / e["file"]
        h = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        if h != e["sha256"]:
            raise RuntimeError("speaker checkpoint checksum mismatch")
        self.e = ss.WavLMSeedTtsEmbedder(str(ckpt), str(Path(root) / "models" / "wavlm_large"), device, torch.float32)

    def __call__(self, x16: np.ndarray) -> np.ndarray:
        return self.e([np.asarray(x16, np.float32)])[0].numpy()


class XVector:
    name = "wavlm_base_plus_sv"

    def __init__(self, root: Path, device: str):
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector

        d = str(Path(root) / "models" / "xvector")
        self.torch, self.device = torch, device
        self.fe = AutoFeatureExtractor.from_pretrained(d)
        self.m = WavLMForXVector.from_pretrained(d).to(device).eval()

    def __call__(self, x16: np.ndarray) -> np.ndarray:
        inp = self.fe([np.asarray(x16, np.float32)], sampling_rate=SR, return_tensors="pt", padding=True)
        with self.torch.no_grad():
            emb = self.m(**{k: v.to(self.device) for k, v in inp.items()}).embeddings
        return unit(emb[0].float().cpu().numpy())


class Whisper:
    name = "whisper-large-v3"

    def __init__(self, root: Path, device: str):
        import torch
        from transformers import pipeline

        d = str(Path(root) / "models" / "whisper")
        dt = torch.float16 if device == "cuda" else torch.float32
        try:
            self.p = pipeline("automatic-speech-recognition", model=d, dtype=dt, device=device)
        except TypeError:
            self.p = pipeline("automatic-speech-recognition", model=d, torch_dtype=dt, device=device)
        tok = self.p.tokenizer
        self.normalise = tok.normalize if hasattr(tok, "normalize") else None

    def __call__(self, x16: np.ndarray) -> str:
        kw = {"generate_kwargs": {"language": "english", "task": "transcribe"}}
        if len(x16) > 30 * SR:                        # Whisper's long-form mode beyond its 30 s window
            kw["return_timestamps"] = True
        out = self.p({"raw": np.asarray(x16, np.float32), "sampling_rate": SR}, **kw)
        return str(out["text"]).strip()


class FakeEmbed:
    """For tests: MFCC statistics as a 'speaker embedding'. No model."""
    name = "fake_mfcc"

    def __call__(self, x16: np.ndarray) -> np.ndarray:
        return unit(np.nan_to_num(audio.mfcc_stats(x16, SR)))


class FakeASR:
    """For tests: returns the text registered for an audio length (or '')."""
    name = "fake_asr"
    normalise = None

    def __init__(self, texts: dict[int, str] | None = None):
        self.texts = texts or {}

    def __call__(self, x16: np.ndarray) -> str:
        return self.texts.get(len(x16), "")


class VoxProfileAccent:
    """Vox-Profile's narrow English accent classifier (Whisper large-v3 encoder with LoRA and a
    16-way head; tiantiaf/whisper-large-v3-narrow-accent, pinned). It has separate classes for
    South African, South Asian, North American and English (England) accents; its authors'
    confusion matrix puts 4% of South African clips in South Asia and 0.6% the other way.
    Clips are cut to 15 s (its limit); the 256-d pooled feature is the accent embedding."""
    name = "voxprofile_narrow_accent"
    labels = ("East Asia", "English", "Germanic", "Irish", "North America", "Northern Irish", "Oceania", "Other",
              "Romance", "Scottish", "Semitic", "Slavic", "South African", "Southeast Asia", "South Asia", "Welsh")
    groups = {"south_african": ("South African",), "indian": ("South Asia",), "us": ("North America",),
              "british": ("English",)}

    def __init__(self, root: Path, device: str):
        import torch

        code = Path(root) / "vendor" / "vox-profile"
        if not code.exists():
            raise SystemExit("Vox-Profile code missing: run pod/setup_accent.sh")
        for p in (code, code / "src" / "model"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        from src.model.accent.whisper_accent import WhisperWrapper

        self.torch, self.device = torch, device
        self.m = WhisperWrapper.from_pretrained(pins.ACCENT_HUB["narrow_accent"]["repo"]).to(device).eval()
        with torch.no_grad():
            logits = self.m(torch.zeros(1, 3 * SR, device=device))
        logits = logits[0] if isinstance(logits, tuple) else logits
        if logits.shape[-1] != len(self.labels):
            raise SystemExit(f"accent model has {logits.shape[-1]} classes, expected {len(self.labels)}")

    def __call__(self, x16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x16, np.float32)[: 15 * SR]
        t = self.torch.from_numpy(x).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            logits, feat = self.m(t, return_feature=True)
        p = self.torch.softmax(logits.float(), dim=-1)[0].cpu().numpy()
        return p, unit(feat[0].float().cpu().numpy().reshape(-1))


def load_accent(root: Path, device: str):
    """The accent instrument: Vox-Profile narrow accent (see README for why, and for how its
    reliability on these two speakers is checked before it judges any clone)."""
    if device != "cuda":
        raise SystemExit("the Vox-Profile wrapper needs a CUDA device")
    return VoxProfileAccent(root, device)


def load_models(root: Path, device: str, only: str | None = None) -> tuple[list, object]:
    embedders = []
    for cls in (SVLarge, XVector):
        if only and cls.name != only:
            continue
        try:
            embedders.append(cls(root, device))
        except Exception as e:  # noqa: BLE001 - one scale failing must not stop the other
            print(f"!! {cls.name} unavailable: {type(e).__name__}: {str(e)[:200]}", flush=True)
    if not embedders:
        raise SystemExit("no speaker model could be loaded")
    return embedders, Whisper(root, device)


# --------------------------------------------------------------------------- refs


def embed_real(root: Path, index: list[dict], embedders: list) -> dict[str, dict[str, np.ndarray]]:
    """{embedder name: {clip_id: unit embedding}} for every real clip."""
    out: dict[str, dict[str, np.ndarray]] = {e.name: {} for e in embedders}
    for r in index:
        x = load16(Path(r["path"]))
        for e in embedders:
            out[e.name][r["clip_id"]] = unit(e(x))
    return out


def ids(index: list[dict], person: str, split: str) -> list[str]:
    return [r["clip_id"] for r in index if r["person"] == person and r["split"] == split]


def mean_pairwise(E: dict[str, np.ndarray], a: list[str], b: list[str] | None = None) -> float | None:
    vals = []
    if b is None:
        for i in range(len(a)):
            for j in range(i + 1, len(a)):
                vals.append(cos(E[a[i]], E[a[j]]))
    else:
        vals = [cos(E[x], E[y]) for x in a for y in b]
    return round(float(np.mean(vals)), 4) if vals else None


def ref_report(index: list[dict], emb: dict[str, dict[str, np.ndarray]], primary: str,
               z_flag: float = -3.0) -> dict:
    """Per-clip consistency, ceilings, floor and the chosen reference clip per person."""
    rep: dict = {"embedders": list(emb), "primary": primary, "clips": [], "ceiling": {}, "floor": {}}
    by_id = {r["clip_id"]: r for r in index}
    for name, E in emb.items():
        cent = {p: unit(np.mean([E[c] for c in ids(index, p, "ref")], 0)) for p in PEOPLE}
        for p in PEOPLE:
            refs = ids(index, p, "ref")
            own_scores = {}
            for c in refs + ids(index, p, "heldout"):
                if c in refs and len(refs) > 1:
                    loo = unit(np.mean([E[x] for x in refs if x != c], 0))
                    own = cos(E[c], loo)
                else:
                    own = cos(E[c], cent[p])
                own_scores[c] = own
                rep["clips"].append({"embedder": name, "clip_id": c, "person": p, "split": by_id[c]["split"],
                                     "dur_s": by_id[c]["dur_s"], "cos_own": round(own, 4),
                                     "cos_other": round(cos(E[c], cent[other(p)]), 4)})
            arr = np.array([own_scores[c] for c in refs])
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med))) * 1.4826 or 1e-6
            for row in rep["clips"]:
                if row["embedder"] == name and row["person"] == p:
                    row["z_own"] = round((row["cos_own"] - med) / mad, 2)
                    row["flag"] = bool(row["cos_own"] <= row["cos_other"] or row["z_own"] < z_flag)
            held = ids(index, p, "heldout")
            rep["ceiling"].setdefault(name, {})[p] = {
                "heldout_vs_heldout": mean_pairwise(E, held),
                "heldout_vs_ref_clips": mean_pairwise(E, held, refs),
                "heldout_vs_ref_centroid": round(float(np.mean([cos(E[h], cent[p]) for h in held])), 4) if held else None}
        rep["floor"][name] = {"brady_vs_watson_heldout": mean_pairwise(E, ids(index, "brady", "heldout"),
                                                                        ids(index, "watson", "heldout")),
                              "brady_vs_watson_ref_centroids": round(cos(cent["brady"], cent["watson"]), 4)}
    chosen = {}
    for p in PEOPLE:
        rows = [r for r in rep["clips"] if r["embedder"] == primary and r["person"] == p and r["split"] == "ref"
                and not r["flag"]]
        fit = [r for r in rows if tts.REF_MIN_S <= r["dur_s"] <= tts.REF_MAX_S] or rows
        if fit:
            best = max(fit, key=lambda r: (r["cos_own"], r["clip_id"]))
            chosen[p] = {"clip_id": best["clip_id"], "cos_own": best["cos_own"], "dur_s": best["dur_s"],
                         "rule": "unflagged reference clip of 7-12 s closest to its person's leave-one-out centroid"}
    rep["chosen"] = chosen
    rep["flagged"] = sorted({(r["clip_id"]) for r in rep["clips"] if r["flag"]})
    return rep


def asr_rows(index: list[dict], asr) -> list[dict]:
    """Whisper on the real held-out clips against their transcripts."""
    out = []
    for r in index:
        if r["split"] != "heldout":
            continue
        hyp = asr(load16(Path(r["path"])))
        out.append({"clip_id": r["clip_id"], "person": r["person"], **wer_both(r["text"], hyp, asr)})
    return out


def wer_both(ref_text: str, hyp: str, asr) -> dict:
    w = audio.wer(ref_text, hyp)
    out = {"wer": w["wer"], "n_ref": w["n_ref"], "hyp": hyp}
    norm = getattr(asr, "normalise", None)
    if norm is not None:
        out["wer_whisper_norm"] = audio.wer(ref_text, hyp, normaliser=lambda s: norm(s))["wer"]
    return out


def cmd_refs(root: Path, embedders: list, asr) -> dict:
    index = tts.load_index(root)
    emb = embed_real(root, index, embedders)
    rep = ref_report(index, emb, embedders[0].name)
    real = asr_rows(index, asr)
    rep["asr_real_heldout"] = {p: audio.corpus_wer([(next(i["text"] for i in index if i["clip_id"] == r["clip_id"]),
                                                     r["hyp"]) for r in real if r["person"] == p]) for p in PEOPLE}
    d = Path(root) / "out" / "checks"
    tts.write_json(d / "refs.json", {k: v for k, v in rep.items()})
    tts.write_json(d / "chosen_refs.json", rep["chosen"])
    tts.write_jsonl(d / "asr_real_heldout.jsonl", real)
    return rep


# --------------------------------------------------------------------------- score


def generated_rows(root: Path, models: list[str], tasks: list[str]) -> list[dict]:
    """Manifest rows of generated files (combined debate tracks excluded)."""
    rows = []
    for m in models:
        for t in tasks:
            base = tts.out_dir(root, m, t)
            mans = sorted(base.glob("*/manifest.jsonl")) if t == "speak" else [base / "manifest.jsonl"]
            for man in mans:
                if not man.exists():
                    continue
                for r in tts.read_jsonl(man):
                    rows.append({**r, "path": str(man.parent / r["file"])})
    return rows


def score_rows(rows: list[dict], index: list[dict], emb: dict[str, dict[str, np.ndarray]], embedders: list, asr
               ) -> list[dict]:
    held = {p: ids(index, p, "heldout") for p in PEOPLE}
    out = []
    for r in rows:
        x = load16(Path(r["path"]))
        rec = {k: r.get(k) for k in ("model", "task", "person", "file", "ref_clip", "real_clip", "item", "line", "dur_s",
                                     "text")}
        for e in embedders:
            E = emb[e.name]
            g = unit(e(x))
            p = r["person"]
            used = [c for c in (r.get("ref_clips") or [r.get("ref_clip")]) if c in E]
            rec[f"{e.name}.sim_prompt"] = round(float(np.mean([cos(g, E[c]) for c in used])), 4) if used else None
            rec[f"{e.name}.sim_heldout"] = round(float(np.mean([cos(g, E[h]) for h in held[p]])), 4)
            rec[f"{e.name}.sim_other"] = round(float(np.mean([cos(g, E[h]) for h in held[other(p)]])), 4)
            if r.get("real_clip") in E:
                rec[f"{e.name}.sim_same"] = round(cos(g, E[r["real_clip"]]), 4)
        rec.update(wer_both(r["text"], asr(x), asr))
        out.append(rec)
    return out


def real_rows(index: list[dict], emb: dict[str, dict[str, np.ndarray]], chosen: dict, real_asr: list[dict]) -> list[dict]:
    """The real held-out clips scored like generated ones: sim_prompt against the chosen
    reference clip, sim_heldout against the person's other held-out clips."""
    asr_by = {r["clip_id"]: r for r in real_asr}
    out = []
    for r in index:
        if r["split"] != "heldout":
            continue
        p = r["person"]
        rec = {"model": "real", "task": "heldout", "person": p, "file": r["file"], "dur_s": r["dur_s"]}
        for name, E in emb.items():
            g = E[r["clip_id"]]
            others = [h for h in ids(index, p, "heldout") if h != r["clip_id"]]
            ref_id = (chosen.get(p) or {}).get("clip_id")
            rec[f"{name}.sim_prompt"] = round(cos(g, E[ref_id]), 4) if ref_id in E else None
            rec[f"{name}.sim_heldout"] = round(float(np.mean([cos(g, E[h]) for h in others])), 4) if others else None
            rec[f"{name}.sim_other"] = round(float(np.mean([cos(g, E[h]) for h in ids(index, other(p), "heldout")])), 4)
        if r["clip_id"] in asr_by:
            rec.update({k: v for k, v in asr_by[r["clip_id"]].items() if k.startswith("wer") or k == "n_ref"})
        out.append(rec)
    return out


def summarise(scored: list[dict], embedders: list[str]) -> list[dict]:
    """Mean, sd and n per (model, task, person) and per (model, task); corpus WER by words."""
    groups: dict[tuple, list[dict]] = {}
    for r in scored:
        for key in ((r["model"], r["task"], r["person"]), (r["model"], r["task"], "both")):
            groups.setdefault(key, []).append(r)
    out = []
    for (m, t, p), g in sorted(groups.items()):
        row = {"model": m, "task": t, "person": p, "n": len(g)}
        for e in embedders:
            for s in ("sim_prompt", "sim_heldout", "sim_same", "sim_other"):
                v = [x[f"{e}.{s}"] for x in g if x.get(f"{e}.{s}") is not None]
                if v:
                    row[f"{e}.{s}"] = round(float(np.mean(v)), 4)
                    row[f"{e}.{s}_sd"] = round(float(np.std(v)), 4)
        n_ref = sum(x.get("n_ref") or 0 for x in g)
        if n_ref:
            row["wer"] = round(sum((x.get("wer") or 0) * (x.get("n_ref") or 0) for x in g) / n_ref, 4)
            if all("wer_whisper_norm" in x for x in g):
                row["wer_whisper_norm"] = round(sum(x["wer_whisper_norm"] * (x.get("n_ref") or 0) for x in g) / n_ref, 4)
        out.append(row)
    return out


def cmd_score(root: Path, embedders: list, asr, models: list[str], tasks: list[str], suffix: str = "") -> dict:
    index = tts.load_index(root)
    emb = embed_real(root, index, embedders)
    d = Path(root) / "out" / "checks"
    chosen = json.loads((d / "chosen_refs.json").read_text()) if (d / "chosen_refs.json").exists() else {}
    real_asr = tts.read_jsonl(d / "asr_real_heldout.jsonl") if (d / "asr_real_heldout.jsonl").exists() else []
    scored = score_rows(generated_rows(root, models, tasks), index, emb, embedders, asr)
    scored += real_rows(index, emb, chosen, real_asr)
    names = [e.name for e in embedders]
    summary = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "embedders": names, "asr": getattr(asr, "name", ""),
               "table": summarise(scored, names)}
    refs_path = d / "refs.json"
    if refs_path.exists():
        rj = json.loads(refs_path.read_text())
        summary.update(ceiling=rj.get("ceiling"), floor=rj.get("floor"), chosen=rj.get("chosen"),
                       flagged_real=rj.get("flagged"), asr_real_heldout=rj.get("asr_real_heldout"))
    tts.write_jsonl(d / f"scores{suffix}.jsonl", scored)
    tts.write_json(d / f"summary{suffix}.json", summary)
    return summary


# --------------------------------------------------------------------------- extra recordings


def cmd_transcribe_extra(root: Path, asr) -> dict:
    """Whisper transcripts for the person's own extra recordings (data/clips/extra_index.jsonl),
    written back into that index; the in-context cloning modes need them."""
    p = tts.clips_dir(root) / "extra_index.jsonl"
    if not p.exists():
        return {"clips": 0, "note": "no extra recordings pushed"}
    rows = tts.read_jsonl(p)
    for r in rows:
        r["text"] = asr(load16(tts.clips_dir(root) / r["file"]))
        r["text_source"] = getattr(asr, "name", "asr")
    tts.write_jsonl(p, rows)
    return {"clips": len(rows), "seconds": round(sum(r["dur_s"] for r in rows), 1),
            "words": sum(len(r["text"].split()) for r in rows)}


# --------------------------------------------------------------------------- accent

# Accent groups the report names explicitly; a model's labels are mapped onto them (unmapped
# labels count only in the full posterior).
GROUPS = ("south_african", "indian", "us", "british")


class FakeAccent:
    """For tests: 'accent' posteriors from where the second formant sits (band energy around
    1.5 kHz against 1.1 kHz), so the synthetic voices of conftest get different accents and a
    planted formant shift reads as an accent change. Embedding: log band energies."""
    name = "fake_accent"
    labels = ("african", "indian", "us", "england")
    groups = {"south_african": ("african",), "indian": ("indian",), "us": ("us",), "british": ("england",)}

    def __call__(self, x16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from scipy import signal as sg

        f, pw = sg.welch(np.asarray(x16, np.float64), SR, nperseg=1024)
        band = lambda a, b: float(pw[(f >= a) & (f < b)].sum()) + 1e-12  # noqa: E731
        e = np.log([band(300, 700), band(900, 1300), band(1300, 1700), band(2000, 2800)])
        z = 4.0 * (e[2] - e[1])                      # F2 high: 'african'; F2 low: 'us'
        logits = np.array([z, -2.0, -z, -1.0])
        pr = np.exp(logits - logits.max())
        return pr / pr.sum(), unit(e - e.mean())


def _group_mass(p: np.ndarray, labels: tuple, groups: dict) -> dict:
    idx = {l: i for i, l in enumerate(labels)}
    return {g: round(float(sum(p[idx[l]] for l in groups.get(g, ()) if l in idx)), 4) for g in GROUPS}


def _auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def _js(p: np.ndarray, q: np.ndarray) -> float:
    p, q = np.asarray(p, float) + 1e-12, np.asarray(q, float) + 1e-12
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    return round(float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m))), 4)


def _top(mean: np.ndarray, labels: tuple, k: int = 5) -> dict:
    o = np.argsort(-mean)[:k]
    return {labels[i]: round(float(mean[i]), 4) for i in o}


def accent_separation(real: dict[str, list[dict]], top: dict[str, str], labels: tuple) -> dict:
    """Can the instrument tell real Brady from real Watson by accent? Posterior score per clip:
    log P(Brady's top label) - log P(Watson's top label); AUC and sign accuracy over all real
    clips; and leave-one-out nearest-centroid accuracy in the accent embedding."""
    out: dict = {"brady_top": top["brady"], "watson_top": top["watson"]}
    idx = {l: i for i, l in enumerate(labels)}
    if top["brady"] == top["watson"]:
        out.update(auc=None, sign_acc=None,
                   verdict="unreliable: it puts both real speakers in the same accent class, so it cannot judge the clones")
    else:
        sc = {p: [float(np.log(r["p"][idx[top["brady"]]] + 1e-9) - np.log(r["p"][idx[top["watson"]]] + 1e-9))
                  for r in real[p]] for p in PEOPLE}
        out["auc"] = _auc(sc["brady"], sc["watson"])
        out["sign_acc"] = round((sum(v > 0 for v in sc["brady"]) + sum(v < 0 for v in sc["watson"]))
                                / max(1, len(sc["brady"]) + len(sc["watson"])), 4)
    embs = [(p, r["e"]) for p in PEOPLE for r in real[p]]
    hits = 0
    for i, (p, e) in enumerate(embs):
        cents = {q: unit(np.mean([x for j, (qq, x) in enumerate(embs) if qq == q and j != i], 0)) for q in PEOPLE}
        hits += max(PEOPLE, key=lambda q: cos(e, cents[q])) == p
    out["emb_loo_acc"] = round(hits / max(1, len(embs)), 4)
    if "verdict" not in out:
        good = (out["auc"] or 0) >= 0.9 and (out["sign_acc"] or 0) >= 0.85
        weak = (out["auc"] or 0) >= 0.75
        out["verdict"] = ("separates the two real speakers by accent" if good else
                          "weak: separates them only partly" if weak else
                          "unreliable: cannot tell the real speakers apart by accent, so it cannot judge the clones")
    return out


def accent_report(index: list[dict], real_out: dict[str, tuple[np.ndarray, np.ndarray]], gen: list[dict],
                  labels: tuple, groups: dict, name: str) -> dict:
    """real_out: clip_id -> (posterior, embedding). gen: rows with 'p', 'e', 'tag', 'task', 'person'."""
    by_id = {r["clip_id"]: r for r in index}
    mk = lambda c: {"clip_id": c, "split": by_id[c]["split"], "dur_s": by_id[c]["dur_s"], "p": real_out[c][0],  # noqa: E731
                    "e": real_out[c][1]}
    real = {p: [mk(c) for c in real_out if by_id[c]["person"] == p and by_id[c]["split"] in ("ref", "heldout")]
            for p in PEOPLE}
    clean = {p: [mk(c) for c in real_out if by_id[c]["person"] == p and by_id[c]["split"] == "extra"] for p in PEOPLE}
    rep: dict = {"instrument": name, "labels": list(labels), "real": {}, "generated": []}
    top, cent, mean_held, margin_real = {}, {}, {}, {}
    for p in PEOPLE:
        P = np.stack([r["p"] for r in real[p]])
        m = P.mean(0)
        t = labels[int(np.argmax(m))]
        top[p] = t
        held = [r for r in real[p] if r["split"] == "heldout"] or real[p]
        mean_held[p] = np.mean([r["p"] for r in held], 0)
        cent[p] = unit(np.mean([r["e"] for r in real[p] if r["split"] == "ref"] or [r["e"] for r in real[p]], 0))
        ti = labels.index(t)
        rep["real"][p] = {"n": len(real[p]), "top": t, "mean_post": _top(m, labels),
                          "groups": _group_mass(m, labels, groups),
                          "top_share": round(float(np.mean(np.argmax(P, 1) == ti)), 4),
                          "p_top_heldout": round(float(np.mean([r["p"][ti] for r in held])), 4),
                          "p_top_ref": round(float(np.mean([r["p"][ti] for r in real[p] if r["split"] == "ref"] or [np.nan])), 4)}
        if p == "brady" and t in groups.get("indian", ()):
            rep["real"][p]["warning"] = "the instrument calls real Brady Indian: it cannot judge his clones"
        if clean[p]:                                   # the same person on clean audio: channel effect
            C = np.stack([r["p"] for r in clean[p]])
            cm = C.mean(0)
            rep["real"][p]["clean"] = {
                "n": len(clean[p]), "top": labels[int(np.argmax(cm))], "mean_post": _top(cm, labels),
                "groups": _group_mass(cm, labels, groups), "p_top_classroom_label": round(float(C[:, ti].mean()), 4),
                "js_to_classroom": _js(cm, m),
                "note": "same person, quiet room: a different answer here means the channel, not the accent, drives the check"}
    for p in PEOPLE:
        o = PEOPLE[1 - PEOPLE.index(p)]
        held = [r for r in real[p] if r["split"] == "heldout"] or real[p]
        margin_real[p] = round(float(np.mean([cos(r["e"], cent[p]) - cos(r["e"], cent[o]) for r in held])), 4)
        rep["real"][p]["emb_margin_heldout"] = margin_real[p]
    rep["separation"] = accent_separation(real, top, labels)
    groups_seen: dict[tuple, list[dict]] = {}
    for r in gen:
        groups_seen.setdefault((r["tag"], r["task"], r["person"]), []).append(r)
        groups_seen.setdefault((r["tag"], "all", r["person"]), []).append(r)
    # the same person on clean audio (their own quiet-room recording), when there is one
    clean_mean = {p: np.mean([r["p"] for r in clean[p]], 0) for p in PEOPLE if clean[p]}
    clean_cent = {p: unit(np.mean([r["e"] for r in clean[p]], 0)) for p in PEOPLE if clean[p]}
    pool = [(p, r["clip_id"], r["e"]) for p in PEOPLE for r in real[p] + clean[p]]
    for p in PEOPLE:                                  # real held-out: is its nearest other real clip the same person?
        held = [r for r in real[p] if r["split"] == "heldout"] or real[p]
        hits = [max(((q, cos(r["e"], e)) for q, c, e in pool if c != r["clip_id"]), key=lambda t: t[1])[0] == p
                for r in held]
        rep["real"][p]["nn_same_heldout"] = round(float(np.mean(hits)), 4) if hits else None
    for (tg, task, p), g in sorted(groups_seen.items()):
        o = PEOPLE[1 - PEOPLE.index(p)]
        ti = labels.index(top[p])
        P = np.stack([r["p"] for r in g])
        m = P.mean(0)
        clean_ref = np.mean([all(str(c).startswith(f"{p}clean_") for c in (r.get("ref_clips") or [""])) for r in g]) > 0.5
        cond = "clean" if clean_ref and p in clean_mean else "classroom"
        base = clean_mean[p] if cond == "clean" else mean_held[p]
        base_cent = clean_cent[p] if cond == "clean" else cent[p]
        ceil = rep["real"][p]["p_top_heldout"]
        ret = float(P[:, ti].mean())
        gm, rm, bm = (_group_mass(m, labels, groups), _group_mass(mean_held[p], labels, groups),
                      _group_mass(base, labels, groups))
        own = float(np.mean([cos(r["e"], cent[p]) for r in g]))
        oth = float(np.mean([cos(r["e"], cent[o]) for r in g]))
        own_m = float(np.mean([cos(r["e"], base_cent) for r in g]))
        nn = [max(((q, cos(r["e"], e)) for q, c, e in pool), key=lambda t: t[1])[0] == p for r in g]
        dm = {k: round(gm[k] - bm[k], 4) for k in GROUPS}
        rep["generated"].append({
            "tag": tg, "task": task, "person": p, "n": len(g), "condition": cond,
            "mean_post": _top(m, labels, 4), "groups": gm,
            "js_matched": _js(m, base), "drift_matched": dm,
            "indian_drift": dm["indian"], "us_drift": dm["us"], "british_drift": dm["british"],
            "js_to_real": _js(m, mean_held[p]), "drift": {k: round(gm[k] - rm[k], 4) for k in GROUPS},
            "emb_own": round(own, 4), "emb_other": round(oth, 4), "emb_margin": round(own - oth, 4),
            "emb_margin_matched": round(own_m - oth, 4), "emb_margin_real": margin_real[p],
            "nn_same": round(float(np.mean(nn)), 4), "nn_same_real": rep["real"][p]["nn_same_heldout"],
            "retention": round(ret, 4), "retention_ceiling": ceil,
            "retention_ratio": round(ret / ceil, 4) if ceil > 0 else None,
            "top_share": round(float(np.mean(np.argmax(P, 1) == ti)), 4)})
    return rep


def accent_score(p: np.ndarray, profile: np.ndarray, labels: tuple, groups: dict) -> float:
    """How well one clip carries the person's accent as the instrument hears it: close to their
    own classroom profile, little mass on the drift directions heard in the clones (Indian, US).
    1 - JS(clip, profile) - P(Indian) - P(US); higher is better."""
    gm = _group_mass(p, labels, groups)
    return round(1.0 - _js(p, profile) - gm["indian"] - gm["us"], 4)


def accent_refs(index: list[dict], real_out: dict, top: dict[str, str], labels: tuple, root: Path,
                groups: dict | None = None) -> dict:
    """Per person: an accent score (accent_score) for every reference clip and extra recording,
    and the unflagged 7-12 s reference clip where it is highest (the `accent` variant's
    reference). A named class is not used: the instrument has no class that real Brady falls in."""
    groups = groups or {}
    flagged = set(json.loads((Path(root) / "out" / "checks" / "refs.json").read_text()).get("flagged", [])) \
        if (Path(root) / "out" / "checks" / "refs.json").exists() else set()
    out = {}
    for p in PEOPLE:
        rows = [r for r in index if r["person"] == p and r["split"] == "ref"]
        held = [r for r in index if r["person"] == p and r["split"] in ("ref", "heldout")]
        profile = np.mean([real_out[r["clip_id"]][0] for r in held], 0)
        sc = {r["clip_id"]: accent_score(real_out[r["clip_id"]][0], profile, labels, groups) for r in rows}
        ok = [r for r in rows if r["clip_id"] not in flagged and tts.REF_MIN_S <= r["dur_s"] <= tts.REF_MAX_S] or rows
        best = max(ok, key=lambda r: (sc[r["clip_id"]], r["clip_id"]))
        extra = {r["clip_id"]: accent_score(real_out[r["clip_id"]][0], profile, labels, groups)
                 for r in index if r["person"] == p and r["split"] == "extra" and r["clip_id"] in real_out}
        out[p] = {"top": top[p], "clip_id": best["clip_id"], "score": sc[best["clip_id"]], "dur_s": best["dur_s"],
                  "score_by_clip": sc, "score_by_extra": extra,
                  "rule": "unflagged 7-12 s reference clip with the highest accent score: 1 - JS(clip, the person's "
                          "classroom profile) - P(Indian) - P(US)"}
    return out


def generated_all(root: Path, tags: set[str] | None = None) -> list[dict]:
    """Every generated file under out/ (any model or variant; combined debate tracks excluded)."""
    rows = []
    base = Path(root) / "out"
    if not base.exists():
        return rows
    for d in sorted(x for x in base.iterdir() if x.is_dir() and x.name != "checks" and not x.name.startswith(".")):
        if tags is not None and d.name not in tags:
            continue
        mans = [d / t / "manifest.jsonl" for t in ("smoke", "listen", "accent", "heyman")] + \
            sorted((d / "speak").glob("*/manifest.jsonl"))
        for man in mans:
            if man.exists():
                for r in tts.read_jsonl(man):
                    rows.append({**r, "tag": d.name, "path": str(man.parent / r["file"])})
    return rows


def cmd_accent(root: Path, model, tags: set[str] | None = None, suffix: str = "") -> dict:
    index = tts.load_index(root)
    real_out = {r["clip_id"]: model(load16(Path(r["path"]))) for r in index}
    gen = []
    for r in generated_all(root, tags):
        pr, e = model(load16(Path(r["path"])))
        gen.append({"tag": r["tag"], "task": r["task"], "person": r["person"], "file": r["file"], "p": pr, "e": e,
                    "item": r.get("item"), "real_clip": r.get("real_clip"),
                    "ref_clips": r.get("ref_clips") or [r.get("ref_clip")]})
    labels = tuple(model.labels)
    rep = accent_report(index, real_out, gen, labels, model.groups, model.name)
    top = {p: rep["real"][p]["top"] for p in PEOPLE}
    d = Path(root) / "out" / "checks"
    tts.write_json(d / "accent_refs.json", accent_refs(index, real_out, top, labels, root, model.groups))
    tts.write_json(d / f"accent_summary{suffix}.json", rep)
    rows = [{"clip_id": c, "person": next(r["person"] for r in index if r["clip_id"] == c),
             "split": next(r["split"] for r in index if r["clip_id"] == c), "top3": _top(v[0], labels, 3)}
            for c, v in real_out.items()]
    by_id = {r["clip_id"]: r for r in index}
    prof = {p: np.mean([real_out[c][0] for c in real_out if by_id[c]["person"] == p and by_id[c]["split"] == "heldout"]
                       or [real_out[c][0] for c in real_out if by_id[c]["person"] == p], 0) for p in PEOPLE}
    rows += [{"tag": g["tag"], "task": g["task"], "person": g["person"], "file": g["file"], "item": g["item"],
              "real_clip": g.get("real_clip"), "top3": _top(g["p"], labels, 3),
              "js_to_real": _js(g["p"], prof[g["person"]]), **_group_mass(g["p"], labels, model.groups)} for g in gen]
    tts.write_jsonl(d / f"accent_scores{suffix}.jsonl", rows)
    return rep


# --------------------------------------------------------------------------- CLI


def all_tags(root: Path) -> list[str]:
    base = Path(root) / "out"
    return sorted(d.name for d in base.iterdir() if d.is_dir() and d.name != "checks" and not d.name.startswith("."))


def accent_brief(rep: dict) -> dict:
    """The accent summary without per-clip detail, for printing."""
    gen = [{k: g[k] for k in ("tag", "task", "person", "n", "condition", "js_matched", "indian_drift", "us_drift",
                              "british_drift", "emb_margin", "emb_margin_real", "nn_same", "nn_same_real", "groups")}
           for g in rep["generated"] if g["task"] in ("accent", "all")]
    return {"instrument": rep["instrument"], "real": rep["real"], "separation": rep["separation"], "generated": gen}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["refs", "score", "accent", "transcribe-extra"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--models", default="all", help="model[@variant] folders under out/, or 'all'")
    ap.add_argument("--tasks", default="smoke,listen,accent,heyman,speak")
    ap.add_argument("--max-gpu-gb", type=float, default=12.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fake", action="store_true", help="plumbing dry run: MFCC 'embeddings', an ASR that hears "
                                                       "nothing, a formant-based 'accent' model")
    ap.add_argument("--prefix", default="", help="accent/score: only folders whose name starts with this")
    ap.add_argument("--suffix", default="", help="accent/score: suffix for the output file names")
    args = ap.parse_args(argv)
    root = args.root.expanduser()
    gpu = {"device": "cpu"} if (args.fake or args.device != "cuda") else tts.gpu_setup(args.max_gpu_gb)
    dev = gpu.get("device", "cpu")
    t0 = time.monotonic()
    if args.command == "accent":
        model = FakeAccent() if args.fake else load_accent(root, dev)
        tags = {t for t in all_tags(root) if t.startswith(args.prefix)} if args.prefix else None
        brief = accent_brief(cmd_accent(root, model, tags, args.suffix))
    elif args.command == "transcribe-extra":
        asr = FakeASR() if args.fake else Whisper(root, dev)
        brief = cmd_transcribe_extra(root, asr)
    else:
        if args.fake:
            embedders, asr = [FakeEmbed()], FakeASR()
        else:
            embedders, asr = load_models(root, dev)
        if args.command == "refs":
            rep = cmd_refs(root, embedders, asr)
            brief = {"chosen": rep["chosen"], "flagged": rep["flagged"], "ceiling": rep["ceiling"],
                     "floor": rep["floor"], "asr_real_heldout": rep["asr_real_heldout"]}
        else:
            models = all_tags(root) if args.models == "all" else args.models.split(",")
            if args.prefix:
                models = [m for m in models if m.startswith(args.prefix)]
            s = cmd_score(root, embedders, asr, models, args.tasks.split(","), args.suffix)
            brief = {"table": s["table"]}
    brief.update(gpu=gpu, gpu_peak_gb=tts.gpu_peak_gb() if not args.fake else None,
                 wall_s=round(time.monotonic() - t0, 1))
    tts.write_json(Path(root) / "out" / "checks" / f"run_{args.command}{args.suffix}.json", brief)
    print(json.dumps(brief, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
