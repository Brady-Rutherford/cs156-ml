"""Zero-shot voice cloning of Brady and Watson on the pod, with an open model.

Two models (see README.md and pins.py): `voxcpm2` (VoxCPM2, 2.3B, tokenizer-free, 48 kHz) and
`qwen3tts` (Qwen3-TTS-12Hz-1.7B-Base, discrete codec tokens, 24 kHz). Each runs in its own
virtual environment; run from ROOT/code:

    ~/p3v/envs/voxcpm/bin/python -m voices.tts --root ~/p3v --model voxcpm2 smoke
    ~/p3v/envs/qwen/bin/python   -m voices.tts --root ~/p3v --model qwen3tts listen
    ~/p3v/envs/voxcpm/bin/python -m voices.tts --root ~/p3v --model voxcpm2 speak --script ~/p3v/data/scripts/debate.jsonl

Tasks
  smoke   one fixed sentence per person.
  listen  the words of `--n` held-out clips per person (real clips from classes the reference
          never came from), so the real and cloned audio of the same words can be compared.
  speak   a debate script, JSON lines {"speaker": "brady"|"watson", "text": ...}: one WAV per
          line, each loudness-normalised to --lufs, plus the combined track with --gap seconds
          between lines and a two-beep tone marker at its start.

Labelling: every generated file is named AIGEN_*.wav and carries a RIFF INFO comment and title
saying it is AI-generated (audio.AI_LABEL); every manifest row has "ai_generated": true; the
combined debate track starts with the audible tone marker.

Reference: one clip per person, the same for both models. By default the one `checks refs`
chose (most typical speaker embedding among the 7-12 s reference clips), else the reference clip
with the best SNR; `--ref brady=CLIP_ID,watson=CLIP_ID` overrides. Its transcript is passed as
the reference text.

GPU: one process, one model, on the card CUDA_VISIBLE_DEVICES names; `--max-gpu-gb` caps this
process's share of the card (torch's per-process memory fraction) so a shared pod's other jobs
keep theirs; the peak is recorded. Items whose WAV exists are skipped (resumable); `--force`
redoes them. Nothing is uploaded anywhere: inputs and outputs stay under ROOT.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from voices import audio, pins  # noqa: E402

PEOPLE = ("brady", "watson")
SPEAKERS = {"brady": "brady", "brady-gpt": "brady", "brady_gpt": "brady", "student": "brady",
            "watson": "watson", "watson-gpt": "watson", "watson_gpt": "watson", "prof": "watson",
            "professor": "watson"}
SMOKE_TEXT = "This is a short test of a synthetic voice, made for a class project."
REF_MIN_S, REF_MAX_S = 7.0, 12.0
TASKS = ("smoke", "listen", "accent", "heyman", "speak")
MARKER_TAG = "starts with a tone marker"


# --------------------------------------------------------------------------- files


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    tmp.replace(path)
    return path


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    tmp.replace(path)
    return path


def clips_dir(root: Path) -> Path:
    return Path(root) / "data" / "clips"


def out_dir(root: Path, model: str, task: str) -> Path:
    return Path(root) / "out" / model / task


def load_index(root: Path, extra: bool = True) -> list[dict]:
    """The clip index pushed from the Mac (clip_id, person, split, file, dur_s, text, ...), plus
    the person's own extra recordings (split "extra", data/clips/extra_index.jsonl; their text
    comes from `checks transcribe-extra`)."""
    rows = read_jsonl(clips_dir(root) / "index.jsonl")
    ex = clips_dir(root) / "extra_index.jsonl"
    if extra and ex.exists():
        rows += read_jsonl(ex)
    for r in rows:
        r["path"] = clips_dir(root) / r["file"]
    return rows


# --------------------------------------------------------------------------- references and items


@dataclass(frozen=True)
class Ref:
    """The reference given to a model. `path`/`text` is the timbre reference (one clip, or several
    joined); `prompt_path`/`prompt_text`, when set, is a separate continuation prompt (VoxCPM2's
    `longref`). `clips` lists the real clips used, in order."""
    person: str
    clip_id: str
    path: Path
    text: str
    dur_s: float
    clips: tuple[str, ...] = ()
    prompt_path: Path | None = None
    prompt_text: str | None = None

    @property
    def prompt(self) -> tuple[Path, str]:
        return (self.prompt_path or self.path), (self.prompt_text if self.prompt_text is not None else self.text)

    @property
    def clip_ids(self) -> tuple[str, ...]:
        return self.clips or (self.clip_id,)


def parse_ref_override(s: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in (s or "").split(","):
        if part.strip():
            k, _, v = part.partition("=")
            if k.strip() not in PEOPLE or not v.strip():
                raise SystemExit(f"--ref wants brady=CLIP_ID,watson=CLIP_ID (got {part!r})")
            out[k.strip()] = v.strip()
    return out


def choose_refs(root: Path, index: list[dict], override: dict[str, str] | None = None) -> dict[str, Ref]:
    """One reference clip per person: an override, else `checks refs`' choice, else the best
    reference clip by SNR (open gate) among those REF_MIN_S..REF_MAX_S long."""
    chosen = {}
    p = Path(root) / "out" / "checks" / "chosen_refs.json"
    if p.exists():
        chosen = {k: v["clip_id"] for k, v in json.loads(p.read_text()).items()}
    chosen.update(override or {})
    by_id = {r["clip_id"]: r for r in index}
    out = {}
    for person in PEOPLE:
        cid = chosen.get(person)
        if cid is not None:
            r = by_id.get(cid)
            if r is None or r["person"] != person or r["split"] != "ref":
                raise SystemExit(f"{person}: reference clip {cid} is not one of their reference clips")
        else:
            cands = [r for r in index if r["person"] == person and r["split"] == "ref"]
            fit = [r for r in cands if REF_MIN_S <= r["dur_s"] <= REF_MAX_S] or cands
            if not fit:
                raise SystemExit(f"{person}: no reference clips in the index")
            r = max(fit, key=lambda x: (round(x.get("snr_open_db") or 0.0), x.get("mean_conf") or 0.0, x["clip_id"]))
        out[person] = Ref(person, r["clip_id"], Path(r["path"]), r["text"], float(r["dur_s"]))
    return out


# --------------------------------------------------------------------------- variants


@dataclass(frozen=True)
class Variant:
    """A setting to compare against the default (which is unchanged: one clip chosen by speaker
    centroid, the model's standard cloning mode and defaults). Parts combine with '+'."""
    name: str = "default"
    choice: str = "centroid"       # centroid | accent | clean: how the (first) reference clip is chosen
                                   # (clean: the person's own quiet-room recording, not class audio)
    ref_s: float = 0.0             # > 0: join reference clips up to this many seconds (capped per model)
    prompt: str = "same"           # same | single: with joined clips, VoxCPM2's continuation prompt
    mode: str = ""                 # voxcpm2: "" | reference | prompt; qwen3tts: "" | xvec
    cfg: float | None = None       # guidance: VoxCPM2 cfg_value, F5-TTS cfg_strength
    steps: int | None = None       # VoxCPM2 inference_timesteps, F5-TTS nfe_step
    lang: str = ""                 # qwen3tts: "" (English tag) | auto (no language tag)
    temp: float | None = None      # qwen3tts sampling temperature (talker and sub-talker; default 0.9)

    @property
    def is_default(self) -> bool:
        return self.name == "default"


# the longest reference (seconds) each model is given; see README for each model's own limit
MODEL_REF_MAX_S = {"voxcpm2": 30.0, "qwen3tts": 30.0, "maskgct": 15.0, "f5tts": 12.0, "fake": 30.0}
# which parts make sense for which model
PARTS_OK = {
    "voxcpm2": {"accent", "clean", "heyman", "long", "longref", "refonly", "promptonly", "cfg", "steps"},
    "qwen3tts": {"accent", "clean", "heyman", "long", "xvec", "auto", "cool"},
    "maskgct": {"accent", "clean", "heyman", "long", "cfg", "steps"},
    "f5tts": {"accent", "clean", "heyman", "long", "cfg", "steps"},
    "fake": {"accent", "clean", "heyman", "long", "longref", "refonly", "promptonly", "xvec", "auto", "cool", "cfg", "steps"},
}


def parse_variant(spec: str | None, model: str) -> Variant:
    """'default', or parts joined by '+': accent, long, longref (VoxCPM2: joined reference for
    timbre, the single clip as continuation prompt), refonly / promptonly (VoxCPM2 modes), xvec
    (Qwen3-TTS speaker embedding only), cfgX (guidance X), stepsN."""
    spec = (spec or "default").strip()
    if spec in ("", "default"):
        return Variant()
    kw: dict = {}
    for part in spec.split("+"):
        if part == "accent":
            key, upd = "accent", {"choice": "accent"}
        elif part == "clean":
            key, upd = "clean", {"choice": "clean"}
        elif part == "heyman":
            key, upd = "heyman", {"choice": "heyman"}
        elif part == "long":
            key, upd = "long", {"ref_s": MODEL_REF_MAX_S.get(model, 30.0)}
        elif part == "longref":
            key, upd = "longref", {"ref_s": MODEL_REF_MAX_S.get(model, 30.0), "prompt": "single"}
        elif part in ("refonly", "promptonly"):
            key, upd = part, {"mode": "reference" if part == "refonly" else "prompt"}
        elif part == "xvec":
            key, upd = "xvec", {"mode": "xvec"}
        elif part == "auto":
            key, upd = "auto", {"lang": "auto"}
        elif part == "cool":
            key, upd = "cool", {"temp": 0.7}
        elif re.fullmatch(r"cfg\d+(\.\d+)?", part):
            key, upd = "cfg", {"cfg": float(part[3:])}
        elif re.fullmatch(r"steps\d+", part):
            key, upd = "steps", {"steps": int(part[5:])}
        else:
            raise SystemExit(f"unknown variant part {part!r}")
        if key not in PARTS_OK.get(model, set()):
            raise SystemExit(f"variant part {part!r} does not apply to {model}")
        kw.update(upd)
    return Variant(name=spec, **kw)


# named per-person settings; `--variant brady=X,watson=Y` gives any other combination
VARIANT_SETS = {"working": {"brady": "accent+long", "watson": "default"}}
BACKEND_FIELDS = ("mode", "cfg", "steps", "lang", "temp")


def parse_variant_map(spec: str | None, model: str) -> tuple[str, dict[str, Variant]]:
    """(name, {person: Variant}). A plain variant applies to both people; `working` or
    `brady=...,watson=...` gives each person their own. Settings of the model itself (mode,
    guidance, steps, language, temperature) must then agree, since one model serves both."""
    spec = (spec or "default").strip()
    if spec in VARIANT_SETS or "=" in spec:
        parts = VARIANT_SETS.get(spec) or dict(x.split("=", 1) for x in spec.split(",") if x.strip())
        if set(parts) - set(PEOPLE):
            raise SystemExit(f"per-person variants take {', '.join(PEOPLE)}")
        vm = {p: parse_variant(parts.get(p, "default"), model) for p in PEOPLE}
        if len({tuple(getattr(v, f) for f in BACKEND_FIELDS) for v in vm.values()}) > 1:
            raise SystemExit("per-person variants may differ only in the reference, not in the model's settings")
        name = spec if spec in VARIANT_SETS else "_".join(f"{p[0]}-{parts.get(p, 'default')}" for p in PEOPLE)
        if all(v.is_default for v in vm.values()):
            name = "default"
        return name, vm
    v = parse_variant(spec, model)
    return v.name, {p: v for p in PEOPLE}


def tag_for(model: str, variant: Variant) -> str:
    """Output folder name: the model alone for the default (unchanged paths), else model@variant."""
    return model if variant.is_default else f"{model}@{variant.name}"


def _checks_json(root: Path, name: str) -> dict:
    p = Path(root) / "out" / "checks" / name
    return json.loads(p.read_text()) if p.exists() else {}


def ref_order(root: Path, index: list[dict], person: str, choice: str) -> list[dict]:
    """The person's reference clips, best first: by accent posterior (`checks accent`) or by
    closeness to the speaker centroid (`checks refs`), else by SNR. Flagged clips are left out."""
    if choice == "heyman":                           # his "hey man" clips first, then the usual order
        rows = [r for r in index if r["person"] == person and r["split"] == "heyman"]
        rest = ref_order(root, index, person, "centroid")
        return sorted(rows, key=lambda r: (-(r.get("snr_open_db") or 0.0), r["clip_id"])) + rest
    if choice == "clean":
        rows = [r for r in index if r["person"] == person and r["split"] == "extra"]
        if not rows:
            raise SystemExit(f"variant 'clean' needs {person}'s extra recordings (push.sh sends extra_ref cuts)")
        if any(not str(r.get("text", "")).strip() for r in rows):
            raise SystemExit("variant 'clean' needs the extra clips' transcripts: run `checks transcribe-extra` first")
        a = _checks_json(root, "accent_refs.json").get(person) or {}
        acc = a.get("score_by_extra") or a.get("p_top_by_extra", {})
        return sorted(rows, key=lambda r: (-acc.get(r["clip_id"], 0.0), -(r.get("snr_open_db") or 0.0), r["clip_id"]))
    rows = [r for r in index if r["person"] == person and r["split"] == "ref"]
    flagged = set(_checks_json(root, "refs.json").get("flagged", []))
    rows = [r for r in rows if r["clip_id"] not in flagged] or rows
    if choice == "accent":
        acc = _checks_json(root, "accent_refs.json").get(person)
        if not acc:
            raise SystemExit("variant 'accent' needs `checks accent` first (out/checks/accent_refs.json)")
        score = acc.get("score_by_clip") or acc.get("p_top_by_clip", {})
        return sorted(rows, key=lambda r: (-score.get(r["clip_id"], -1.0), r["clip_id"]))
    refs = _checks_json(root, "refs.json")
    cos = {c["clip_id"]: c["cos_own"] for c in refs.get("clips", []) if c.get("embedder") == refs.get("primary")}
    if cos:
        return sorted(rows, key=lambda r: (-cos.get(r["clip_id"], -1.0), r["clip_id"]))
    return sorted(rows, key=lambda r: (-(r.get("snr_open_db") or 0.0), -(r.get("mean_conf") or 0.0), r["clip_id"]))


def join_clips(rows: list[dict], target_s: float, sr: int = 24000, gap_s: float = 0.4) -> tuple[np.ndarray, str, list[str]]:
    """Clips in the given order, joined with gap_s of silence, until the next one would pass
    target_s (the first is always used). Returns (audio, joined transcript, clip ids)."""
    parts, texts, ids, total = [], [], [], 0.0
    for r in rows:
        x, rate = audio.read_wav(Path(r["path"]))
        x = audio.resample(x, rate, sr)
        add = len(x) / sr + (gap_s if parts else 0.0)
        if parts and total + add > target_s:
            continue
        if parts:
            parts.append(np.zeros(int(gap_s * sr), np.float32))
        parts.append(x)
        texts.append(r["text"].strip())
        ids.append(r["clip_id"])
        total += add
    parts.append(np.zeros(int(0.6 * sr), np.float32))     # trailing silence (VoxCPM issue #272)
    return np.concatenate(parts), " ".join(texts), ids


def build_refs(root: Path, index: list[dict], model: str, variant: Variant,
               override: dict[str, str] | None = None) -> dict[str, Ref]:
    """References for a variant. The default is exactly `choose_refs`."""
    if variant.choice == "centroid" and variant.ref_s <= 0:
        return choose_refs(root, index, override)
    out = {}
    if variant.choice == "clean" and not any(r["split"] == "extra" for r in index):
        raise SystemExit("variant 'clean' needs the person's own extra recordings (push.sh WHAT=extra)")
    if variant.choice == "heyman" and not any(r["split"] == "heyman" for r in index):
        raise SystemExit("variant 'heyman' needs the 'hey man' clips (extract_clips.py heyman, then push clips)")
    default = choose_refs(root, index, override)
    first = default if variant.choice == "centroid" else None
    for person in PEOPLE:
        own_split = {"clean": "extra", "heyman": "heyman"}.get(variant.choice)
        if own_split and not any(r["person"] == person and r["split"] == own_split for r in index):
            out[person] = default[person]           # nothing of that kind for this person: the default reference
            continue
        order = ref_order(root, index, person, variant.choice)
        if first is not None:                       # the centroid choice leads, the rest follow by closeness
            order = [r for r in order if r["clip_id"] == first[person].clip_id] + \
                    [r for r in order if r["clip_id"] != first[person].clip_id]
        elif override and person in override:
            order = [r for r in index if r["clip_id"] == override[person]] + \
                    [r for r in order if r["clip_id"] != override[person]]
        if not order:
            raise SystemExit(f"{person}: no reference clips")
        head = order[0]
        if variant.ref_s <= 0:
            out[person] = Ref(person, head["clip_id"], Path(head["path"]), head["text"], float(head["dur_s"]))
            continue
        x, text, ids = join_clips(order, min(variant.ref_s, MODEL_REF_MAX_S.get(model, 30.0)))
        d = out_dir(root, tag_for(model, variant), "refs")
        path = audio.write_wav(d / f"REAL_ref_{person}.wav", x, 24000,
                               {"INAM": f"REAL recording excerpts ({len(ids)} clips) used as a cloning reference",
                                "ICMT": "Real speech of the person, joined from reference clips. Not AI-generated."})
        single = variant.prompt == "single"
        out[person] = Ref(person, "+".join(ids), path, text, round(len(x) / 24000, 3), tuple(ids),
                          Path(head["path"]) if single else None, head["text"] if single else None)
    return out


ACCENT_TEXTS = (
    # plain sentences rich in the vowels that mark South African English (TRAP/DRESS raising,
    # the KIT split, BATH/START backing, a fronted GOOSE, NURSE, monophthong-ish PRICE,
    # non-rhotic R), so a drift toward American or Indian English is easy to hear
    "The man in the black hat sat at the back of the bus and had a laugh with his dad.",
    "It is a bit early to visit the city, but this little kid is quick and quite fit.",
    "Her first word was heard across the water: thirty birds, nine boats and a car far off.",
)


HEYMAN_TEXTS = (
    # invented, neutral, about machine learning; each opens with his catchphrase
    "Hey man, what do you think happens to the training loss if we double the learning rate?",
    "Hey man, you said the model overfits, so which regulariser would you try first?",
    "Hey man, walk us through why the classes have to stay together when we cross-validate.",
)


def class_of(clip_id: str) -> str:
    return clip_id.split("_")[1] if clip_id.count("_") >= 2 else clip_id


def listen_items(index: list[dict], person: str, n: int) -> list[dict]:
    """n held-out clips of the person, spread over their classes (round-robin, clip id order)."""
    held = sorted([r for r in index if r["person"] == person and r["split"] == "heldout"], key=lambda r: r["clip_id"])
    by: dict[str, list[dict]] = {}
    for r in held:
        by.setdefault(class_of(r["clip_id"]), []).append(r)
    out: list[dict] = []
    k = 0
    while len(out) < n and any(len(v) > k for v in by.values()):
        for c in sorted(by):
            if len(out) < n and len(by[c]) > k:
                out.append(by[c][k])
        k += 1
    return out


def read_script(path: Path) -> list[dict]:
    """Debate lines in order: [{"i", "speaker", "text"}]. Speakers are brady or watson (also
    "brady-gpt", "watson-gpt", "prof", ...)."""
    lines = []
    for k, row in enumerate(read_jsonl(Path(path))):
        sp = SPEAKERS.get(str(row.get("speaker", "")).strip().lower())
        text = re.sub(r"\s+", " ", str(row.get("text", ""))).strip()
        if sp is None:
            raise SystemExit(f"script line {k + 1}: unknown speaker {row.get('speaker')!r}")
        if not text:
            raise SystemExit(f"script line {k + 1}: empty text")
        lines.append({"i": len(lines), "speaker": sp, "text": text})
    if not lines:
        raise SystemExit("empty script")
    return lines


def split_text(text: str, max_words: int = 40) -> list[str]:
    """Sentences grouped into chunks of at most max_words (long sentences split at commas, then
    hard). Autoregressive models drift on long inputs; each chunk is synthesised on its own."""
    sents = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    pieces: list[str] = []
    for s in sents:
        w = s.split()
        if len(w) <= max_words:
            pieces.append(s)
            continue
        cur: list[str] = []
        for part in re.split(r"(?<=,)\s+", s):
            pw = part.split()
            while len(pw) > max_words:
                if cur:
                    pieces.append(" ".join(cur))
                    cur = []
                pieces.append(" ".join(pw[:max_words]))
                pw = pw[max_words:]
            if len(cur) + len(pw) > max_words and cur:
                pieces.append(" ".join(cur))
                cur = []
            cur += pw
        if cur:
            pieces.append(" ".join(cur))
    chunks: list[str] = []
    for p in pieces:
        if chunks and len(chunks[-1].split()) + len(p.split()) <= max_words:
            chunks[-1] = chunks[-1] + " " + p
        else:
            chunks.append(p)
    return chunks


def seed_for(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) % (2 ** 31)


# --------------------------------------------------------------------------- backends


def _accepted(fn, kw: dict) -> dict:
    """kw filtered to the parameters `fn` takes (all of them if it takes **kwargs)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kw
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kw
    return {k: v for k, v in kw.items() if k in sig.parameters}


class Backend:
    name = ""
    sr = 24000

    def synth(self, text: str, ref: Ref, seed: int) -> np.ndarray:
        raise NotImplementedError

    def versions(self) -> dict:
        return {}


def _versions(*pkgs: str) -> dict:
    from importlib import metadata

    out = {}
    for p in pkgs:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def model_path(root: Path, key: str) -> Path:
    d = Path(root) / "models" / key
    if not (d / "PINNED.json").exists():
        raise SystemExit(f"{key}: weights not fetched; run setup.sh (python -m voices.fetch --what {key})")
    return d


class VoxCPM2(Backend):
    """VoxCPM2. Default "ultimate cloning": the reference clip is both the continuation prompt
    (with its exact transcript) and the timbre reference; cfg 2.0 and 10 steps (README
    defaults); the model retries a generation whose length is implausible for its text.
    Variants: `refonly` (timbre reference only, no continuation), `promptonly` (continuation
    only), `longref` (joined clips as timbre reference, the single clip as prompt), cfgX, stepsN."""
    name = "voxcpm2"

    def __init__(self, root: Path, device: str = "cuda", denoise: bool = False, variant: Variant = Variant(),
                 normalize: bool = False):
        from voxcpm import VoxCPM

        kw = dict(load_denoiser=denoise, optimize=False, local_files_only=True, device=device)
        self.m = VoxCPM.from_pretrained(str(model_path(root, "voxcpm2")), **_accepted(VoxCPM.from_pretrained, kw))
        self.sr = int(self.m.tts_model.sample_rate)
        self.mode = variant.mode
        self.gen = dict(cfg_value=variant.cfg if variant.cfg is not None else 2.0,
                        inference_timesteps=variant.steps or 10, normalize=normalize, denoise=denoise,
                        retry_badcase=True)
        self._gen_fn = getattr(self.m, "_generate", self.m.generate)
        need = {"cfg_value", "inference_timesteps", "prompt_wav_path", "reference_wav_path"}
        missing = need - set(_accepted(self._gen_fn, dict.fromkeys(need)))
        if missing:
            raise SystemExit(f"voxcpm's generate lacks {sorted(missing)}: the pinned version changed")

    def synth(self, text: str, ref: Ref, seed: int) -> np.ndarray:
        import torch

        torch.manual_seed(seed)                      # voxcpm 2.0.3's _generate takes no seed
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        p_path, p_text = ref.prompt
        kw = dict(text=text, seed=seed, **self.gen)
        if self.mode in ("", "prompt"):
            kw.update(prompt_wav_path=str(p_path), prompt_text=p_text)
        if self.mode in ("", "reference"):
            kw["reference_wav_path"] = str(ref.path)
        wav = self.m.generate(**_accepted(self._gen_fn, kw))
        return np.asarray(wav, np.float32).reshape(-1)

    def versions(self) -> dict:
        return _versions("voxcpm", "torch", "torchaudio", "transformers", "torchcodec")


class Qwen3TTS(Backend):
    """Qwen3-TTS-12Hz-1.7B-Base. Default: in-context cloning with the reference clip and its
    exact transcript. Variant `xvec`: the speaker embedding only (no transcript, no in-context
    prompt). Sampling uses the model's generation defaults; torch is seeded before each call."""
    name = "qwen3tts"

    def __init__(self, root: Path, device: str = "cuda", attn: str = "sdpa", variant: Variant = Variant()):
        import torch
        from qwen_tts import Qwen3TTSModel

        dev = "cuda:0" if device == "cuda" else device
        self.torch = torch
        self.mode = variant.mode
        self.auto = variant.lang == "auto"
        self.gen = ({"temperature": variant.temp, "subtalker_temperature": variant.temp}
                    if variant.temp is not None else {})
        self.m = Qwen3TTSModel.from_pretrained(str(model_path(root, "qwen3tts")), device_map=dev,
                                               dtype=torch.bfloat16, attn_implementation=attn)
        if self.mode == "xvec" and "x_vector_only_mode" not in _accepted(
                self.m.generate_voice_clone, {"x_vector_only_mode": True}):
            raise SystemExit("qwen_tts.generate_voice_clone has no x_vector_only_mode: the pinned version changed")

    def synth(self, text: str, ref: Ref, seed: int) -> np.ndarray:
        self.torch.manual_seed(seed)
        if self.torch.cuda.is_available():
            self.torch.cuda.manual_seed_all(seed)
        kw = dict(text=text, language="Auto" if self.auto else "English", ref_audio=str(ref.path), **self.gen)
        if self.mode == "xvec":
            kw["x_vector_only_mode"] = True
        else:
            kw["ref_text"] = ref.text
        wavs, sr = self.m.generate_voice_clone(**kw)
        self.sr = int(sr)
        w = wavs[0]
        w = w.detach().float().cpu().numpy() if hasattr(w, "detach") else np.asarray(w, np.float32)
        return w.reshape(-1).astype(np.float32)

    def versions(self) -> dict:
        return _versions("qwen-tts", "torch", "torchaudio", "transformers", "accelerate")


class MaskGCT(Backend):
    """MaskGCT (Amphion, ICLR 2025): masked generative codec transformer, text-to-semantic then
    semantic-to-acoustic, prompted in context with the reference clip and its exact transcript
    (the prompt's phones are joined to the target's). target_len is left to the code, which then
    keeps the prompt's speaking rate. The prompt plus the output must stay under 30 s, so text is
    synthesised in chunks of at most 30 words. Variants: cfgX (text-to-semantic guidance, default
    2.5; its unconditional branch drops the prompt, so higher pushes harder toward the prompt's
    style), stepsN (default 25). Runs from Amphion's folder (its paths are relative)."""
    name = "maskgct"
    sr = 24000
    max_words = 30

    def __init__(self, root: Path, device: str = "cuda", variant: Variant = Variant()):
        import os

        import safetensors.torch
        import torch
        from huggingface_hub import hf_hub_download

        amph = Path(root) / "vendor" / "Amphion"
        if not amph.exists() or not (Path(root) / "models" / "maskgct" / "PINNED.json").exists():
            raise SystemExit("MaskGCT is not set up: run pod/setup_maskgct.sh")
        os.chdir(amph)
        if str(amph) not in sys.path:
            sys.path.insert(0, str(amph))
        from models.tts.maskgct import maskgct_utils as mu
        from utils.util import load_config

        self.torch = torch
        dev = torch.device("cuda:0" if device == "cuda" else device)
        cfg = load_config("./models/tts/maskgct/config/maskgct.json")
        sm, s_mean, s_std = mu.build_semantic_model(dev)
        sc = mu.build_semantic_codec(cfg.model.semantic_codec, dev)
        enc, dec = mu.build_acoustic_codec(cfg.model.acoustic_codec, dev)
        t2s = mu.build_t2s_model(cfg.model.t2s_model, dev)
        s2a1 = mu.build_s2a_model(cfg.model.s2a_model.s2a_1layer, dev)
        s2af = mu.build_s2a_model(cfg.model.s2a_model.s2a_full, dev)
        files = pins.MASKGCT["files"]
        for mod, f in zip((sc, enc, dec, t2s, s2a1, s2af), files, strict=True):
            safetensors.torch.load_model(mod, hf_hub_download(pins.MASKGCT["repo"], filename=f,
                                                              revision=pins.MASKGCT["revision"]))
        self.pipe = mu.MaskGCT_Inference_Pipeline(sm, sc, enc, dec, t2s, s2a1, s2af, s_mean, s_std, dev)
        self.cfg_value = variant.cfg if variant.cfg is not None else 2.5
        self.steps = variant.steps or 25

    def synth(self, text: str, ref: Ref, seed: int) -> np.ndarray:
        self.torch.manual_seed(seed)
        if self.torch.cuda.is_available():
            self.torch.cuda.manual_seed_all(seed)
        wav = self.pipe.maskgct_inference(str(ref.path), ref.text, text, "en", "en", target_len=None,
                                          n_timesteps=self.steps, cfg=self.cfg_value, rescale_cfg=0.75)
        return np.asarray(wav, np.float32).reshape(-1)

    def versions(self) -> dict:
        return {**_versions("torch", "torchaudio", "transformers"), "amphion": pins.MASKGCT["commit"][:12],
                "weights": pins.MASKGCT["revision"][:12]}


class Fake(Backend):
    """For tests: a tone (pitch by person) with a noise floor, 0.3 s per word. No model. Records
    what it was given."""
    name = "fake"

    def __init__(self, root: Path | None = None, device: str = "cpu", sr: int = 16000, variant: Variant = Variant()):
        self.sr = sr
        self.variant = variant
        self.calls: list[dict] = []

    def synth(self, text: str, ref: Ref, seed: int) -> np.ndarray:
        self.calls.append({"text": text, "ref": ref.path.name, "ref_clips": ref.clip_ids, "prompt": ref.prompt[0].name,
                           "mode": self.variant.mode, "cfg": self.variant.cfg, "seed": seed})
        rng = np.random.default_rng(seed)
        n = int(0.3 * max(1, len(text.split())) * self.sr)
        f = 140.0 if ref.person == "brady" else 110.0
        t = np.arange(n) / self.sr
        env = np.clip(np.sin(2 * np.pi * t / 0.3), 0, None) ** 0.5          # one "word" every 0.3 s
        return (0.2 * env * np.sin(2 * np.pi * f * t) + 0.002 * rng.standard_normal(n)).astype(np.float32)


BACKENDS = {"voxcpm2": VoxCPM2, "qwen3tts": Qwen3TTS, "maskgct": MaskGCT, "fake": Fake}


# --------------------------------------------------------------------------- GPU


def gpu_setup(max_gb: float) -> dict:
    """Cap this process's share of the visible card; returns what was set (or a CPU note)."""
    try:
        import torch
    except ImportError:
        return {"device": "cpu"}
    if not torch.cuda.is_available():
        return {"device": "cpu", "note": "no CUDA device visible"}
    props = torch.cuda.get_device_properties(0)
    total = props.total_memory / 2 ** 30
    frac = min(1.0, max_gb / total)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    torch.cuda.reset_peak_memory_stats(0)
    return {"device": "cuda", "gpu": props.name, "total_gb": round(total, 1), "cap_gb": round(frac * total, 1)}


def gpu_peak_gb() -> float | None:
    try:
        import torch
        return round(torch.cuda.max_memory_allocated(0) / 2 ** 30, 2) if torch.cuda.is_available() else None
    except ImportError:
        return None


# --------------------------------------------------------------------------- tasks


def synth_text(backend: Backend, text: str, ref: Ref, seed: int, max_words: int = 40, join_s: float = 0.15
               ) -> tuple[np.ndarray, int, int]:
    """(audio, sample rate, chunks): long text is synthesised chunk by chunk and joined."""
    parts = []
    chunks = split_text(text, min(max_words, getattr(backend, "max_words", max_words)))
    for k, t in enumerate(chunks):
        x = backend.synth(t, ref, seed + k)
        if parts:
            parts.append(np.zeros(int(join_s * backend.sr), np.float32))
        parts.append(audio.fade(x, backend.sr, 5))
    return np.concatenate(parts), backend.sr, len(chunks)


def save_generated(path: Path, x: np.ndarray, sr: int, title: str, extra: str = "") -> dict:
    audio.write_wav(path, x, sr, audio.ai_info(title, extra))
    peak = float(np.abs(x).max()) if len(x) else 0.0
    return {"file": path.name, "sr": int(sr), "dur_s": round(len(x) / sr, 3),
            "peak_dbfs": round(float(audio.db(peak ** 2)), 2), "lufs": round(audio.loudness_lufs(x, sr), 2),
            "ai_generated": True}


def tag(backend: Backend) -> str:
    return getattr(backend, "tag", None) or backend.name


def _row(model: str, task: str, person: str, ref: Ref, text: str, seed: int) -> dict:
    return {"model": model, "task": task, "person": person, "ref_clip": ref.clip_id, "ref_clips": list(ref.clip_ids),
            "ref_dur_s": ref.dur_s, "text": text, "seed": seed, "label": audio.AI_LABEL}


def _generate(backend: Backend, d: Path, name: str, row: dict, ref: Ref, force: bool, title: str,
              max_words: int, lufs: float | None = None, marker: bool = False) -> tuple[dict, np.ndarray | None]:
    """Synthesise one item into d/name, or reuse the file. Returns (row, audio without any tone
    marker)."""
    path = d / name
    if path.exists() and not force:
        x, sr = audio.read_wav(path)
        if MARKER_TAG in audio.read_info(path).get("ICMT", ""):
            x = x[len(audio.tone_marker(sr)) + int(0.4 * sr):]
        return {**row, "file": name, "sr": sr, "dur_s": round(len(x) / sr, 3), "ai_generated": True,
                "skipped": True}, x
    t0 = time.monotonic()
    x, sr, n_chunks = synth_text(backend, row["text"], ref, row["seed"], max_words)
    wall = time.monotonic() - t0
    if lufs is not None:
        x, gain = audio.normalise_loudness(x, sr, lufs)
        row = {**row, "gain_db": round(gain, 2)}
    extra = f"model={tag(backend)}; speaker={row['person']}"
    y = x
    if marker:
        y = np.concatenate([audio.tone_marker(sr), np.zeros(int(0.4 * sr), np.float32), x])
        extra += "; " + MARKER_TAG
    meta = save_generated(path, y, sr, title, extra)
    return {**row, **meta, "chunks": n_chunks, "synth_s": round(wall, 2),
            "rtf": round(wall / max(meta["dur_s"], 1e-6), 3)}, x


def task_smoke(backend: Backend, root: Path, refs: dict[str, Ref], force: bool = False, max_words: int = 40,
               people: tuple[str, ...] = PEOPLE) -> list[dict]:
    d = out_dir(root, tag(backend), "smoke")
    rows = []
    for person in people:
        row = _row(tag(backend), "smoke", person, refs[person], SMOKE_TEXT, seed_for(backend.name, "smoke", person))
        r, _ = _generate(backend, d, f"AIGEN_smoke_{person}.wav", row, refs[person], force,
                         f"smoke test, {person} voice, {tag(backend)}", max_words)
        rows.append(r)
    write_jsonl(d / "manifest.jsonl", rows)
    return rows


def task_listen(backend: Backend, root: Path, refs: dict[str, Ref], index: list[dict], n: int = 5,
                force: bool = False, max_words: int = 40, people: tuple[str, ...] = PEOPLE) -> list[dict]:
    d = out_dir(root, tag(backend), "listen")
    rows = []
    for person in people:
        for it in listen_items(index, person, n):
            row = {**_row(tag(backend), "listen", person, refs[person], it["text"],
                          seed_for(backend.name, "listen", it["clip_id"])),
                   "real_clip": it["clip_id"], "real_file": it["file"], "real_dur_s": it["dur_s"]}
            r, _ = _generate(backend, d, f"AIGEN_listen_{it['clip_id']}.wav", row, refs[person], force,
                             f"listening test, {person} voice, {tag(backend)}", max_words)
            rows.append(r)
    write_jsonl(d / "manifest.jsonl", rows)
    return rows


def task_accent(backend: Backend, root: Path, refs: dict[str, Ref], index: list[dict], n: int = 5,
                force: bool = False, max_words: int = 40, people: tuple[str, ...] = ("brady",)) -> list[dict]:
    """The person's listening set: the same n held-out sentences as `listen` (real clip of the same
    words to compare), then Brady's 3 ACCENT_TEXTS vowel sentences or Watson's 3 HEYMAN_TEXTS
    lines (EXTRA_TEXTS)."""
    d = out_dir(root, tag(backend), "accent")
    rows = []
    for person in people:
        for it in listen_items(index, person, n):
            row = {**_row(tag(backend), "accent", person, refs[person], it["text"],
                          seed_for(backend.name, "listen", it["clip_id"])),
                   "item": f"heldout_{it['clip_id']}", "real_clip": it["clip_id"], "real_file": it["file"],
                   "real_dur_s": it["dur_s"]}
            r, _ = _generate(backend, d, f"AIGEN_accent_{it['clip_id']}.wav", row, refs[person], force,
                             f"accent test, {person} voice, {tag(backend)}", max_words)
            rows.append(r)
        kind, texts = EXTRA_TEXTS[person]
        for k, text in enumerate(texts):
            seed = (seed_for(backend.name, "accent", person, k) if kind == "vowels"
                    else seed_for(backend.name, "heyman", person, k))
            row = {**_row(tag(backend), "accent", person, refs[person], text, seed), "item": f"{kind}{k + 1}",
                   "real_clip": None}
            r, _ = _generate(backend, d, f"AIGEN_accent_{person}_{kind}{k + 1}.wav", row, refs[person], force,
                             f"accent test, {person} voice, {tag(backend)}", max_words)
            rows.append(r)
    write_jsonl(d / "manifest.jsonl", rows)
    return rows


EXTRA_TEXTS = {"brady": ("vowels", ACCENT_TEXTS), "watson": ("heyman", HEYMAN_TEXTS)}


def task_heyman(backend: Backend, root: Path, refs: dict[str, Ref], force: bool = False, max_words: int = 40,
                people: tuple[str, ...] = ("watson",)) -> list[dict]:
    """Watson's catchphrase set: HEYMAN_TEXTS (compare.py puts his real "hey man" clips first)."""
    d = out_dir(root, tag(backend), "heyman")
    rows = []
    for person in people:
        for k, text in enumerate(HEYMAN_TEXTS):
            row = {**_row(tag(backend), "heyman", person, refs[person], text, seed_for(backend.name, "heyman", person, k)),
                   "item": f"heyman{k + 1}", "real_clip": None}
            r, _ = _generate(backend, d, f"AIGEN_heyman_{person}_{k + 1}.wav", row, refs[person], force,
                             f"catchphrase test, {person} voice, {tag(backend)}", max_words)
            rows.append(r)
    write_jsonl(d / "manifest.jsonl", rows)
    return rows


def task_speak(backend: Backend, root: Path, refs: dict[str, Ref], script: Path, gap_s: float = 0.6,
               lufs: float = -20.0, marker_every_line: bool = False, force: bool = False, max_words: int = 40
               ) -> dict:
    """One WAV per script line (loudness-normalised) and the combined track (tone marker, lines in
    script order, gap_s of silence between them)."""
    lines = read_script(script)
    d = out_dir(root, tag(backend), "speak") / Path(script).stem
    rows, xs, sr = [], [], None
    for ln in lines:
        person = ln["speaker"]
        row = {**_row(tag(backend), "speak", person, refs[person], ln["text"],
                      seed_for(backend.name, "speak", Path(script).stem, ln["i"])), "line": ln["i"]}
        r, x = _generate(backend, d, f"AIGEN_line_{ln['i']:03d}_{person}.wav", row, refs[person], force,
                         f"debate line {ln['i'] + 1}, {person} voice, {tag(backend)}", max_words, lufs,
                         marker_every_line)
        rows.append(r)
        xs.append(x)
        sr = sr or r["sr"]
        if r["sr"] != sr:
            raise SystemExit("lines came back at different sample rates")
    track, spans = audio.combine(xs, sr, gap_s, marker=audio.tone_marker(sr))
    name = f"AIGEN_debate_{Path(script).stem}_{tag(backend)}.wav"
    meta = save_generated(d / name, track, sr, f"debate '{Path(script).stem}', {tag(backend)}",
                          "voices of Brady and Watson, cloned with consent")
    for r, s in zip(rows, spans, strict=True):
        r["track_start_s"], r["track_end_s"] = s["start_s"], s["end_s"]
    write_jsonl(d / "manifest.jsonl", rows)
    combined = {**meta, "model": tag(backend), "script": Path(script).name, "lines": len(rows), "gap_s": gap_s,
                "lufs_target": lufs, "marker": "two beeps, 880 and 1320 Hz, at the start",
                "label": audio.AI_LABEL, "spans": [{"line": r["line"], "speaker": r["person"],
                                                    "start_s": r["track_start_s"], "end_s": r["track_end_s"]}
                                                   for r in rows]}
    write_json(d / "combined.json", combined)
    return {"lines": rows, "combined": combined}


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--model", required=True, choices=list(BACKENDS))
    ap.add_argument("--script", type=Path, help="speak: JSON lines {speaker, text}")
    ap.add_argument("--n", type=int, default=5, help="listen: held-out clips per person")
    ap.add_argument("--ref", help="brady=CLIP_ID,watson=CLIP_ID (default: checks' choice, else best SNR)")
    ap.add_argument("--gap", type=float, default=0.6, help="speak: seconds of silence between lines")
    ap.add_argument("--lufs", type=float, default=-20.0, help="speak: loudness of every line")
    ap.add_argument("--marker-every-line", action="store_true", help="speak: tone marker on each line file too")
    ap.add_argument("--max-words", type=int, default=40, help="longer text is synthesised in chunks")
    ap.add_argument("--max-gpu-gb", type=float, default=20.0, help="cap on this process's GPU memory")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--denoise", action="store_true", help="voxcpm2: denoise the reference first (ZipEnhancer)")
    ap.add_argument("--variant", default="default",
                    help="default (unchanged), or parts joined by '+': accent, long, longref, refonly, "
                         "promptonly, xvec, cfgX, stepsN (see parse_variant)")
    ap.add_argument("--people", default="", help="comma-separated (default: both; accent task: brady)")
    ap.add_argument("--force", action="store_true", help="redo items whose WAV exists")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root.expanduser()
    if args.task == "speak" and not args.script:
        raise SystemExit("speak needs --script")
    vname, vmap = parse_variant_map(args.variant, args.model)
    variant = vmap["brady"] if vname == vmap["brady"].name else Variant(
        name=vname, **{f: getattr(vmap["brady"], f) for f in BACKEND_FIELDS})
    default_people = {"accent": ("brady",), "heyman": ("watson",)}.get(args.task, PEOPLE)
    people = tuple(p for p in args.people.split(",") if p) or default_people
    if set(people) - set(PEOPLE):
        raise SystemExit(f"--people takes {', '.join(PEOPLE)}")
    index = load_index(root)
    override = parse_ref_override(args.ref)
    refs = {p: build_refs(root, index, args.model, vmap[p], override)[p] for p in PEOPLE}
    gpu = gpu_setup(args.max_gpu_gb) if args.model != "fake" else {"device": "cpu"}
    t0 = time.monotonic()
    kw: dict = {"variant": variant}
    if args.model == "voxcpm2":
        kw["denoise"] = args.denoise
    backend = BACKENDS[args.model](root, device=gpu.get("device", "cpu") if args.model != "fake" else "cpu", **kw)
    backend.tag = tag_for(args.model, variant)
    load_s = time.monotonic() - t0
    t1 = time.monotonic()
    if args.task == "smoke":
        rows = task_smoke(backend, root, refs, args.force, args.max_words, people)
    elif args.task == "listen":
        rows = task_listen(backend, root, refs, index, args.n, args.force, args.max_words, people)
    elif args.task == "accent":
        rows = task_accent(backend, root, refs, index, args.n, args.force, args.max_words, people)
    elif args.task == "heyman":
        rows = task_heyman(backend, root, refs, args.force, args.max_words, people)
    else:
        rows = task_speak(backend, root, refs, args.script, args.gap, args.lufs, args.marker_every_line,
                          args.force, args.max_words)["lines"]
    run = {"model": args.model, "variant": vname, "variant_settings": {p: dict(v.__dict__) for p, v in vmap.items()},
           "tag": backend.tag, "task": args.task, "pins": pins.MODELS.get(args.model), "gpu": gpu,
           "gpu_peak_gb": gpu_peak_gb(), "load_s": round(load_s, 1), "run_s": round(time.monotonic() - t1, 1),
           "items": len(rows), "audio_s": round(sum(r.get("dur_s", 0) for r in rows), 1),
           "refs": {p: {"clip_id": r.clip_id, "clips": list(r.clip_ids), "dur_s": r.dur_s} for p, r in refs.items()},
           "versions": backend.versions(), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    sub = out_dir(root, backend.tag, args.task) / (args.script.stem if args.task == "speak" else "")
    write_json(sub / "run.json", run)
    print(json.dumps({k: v for k, v in run.items() if k not in ("pins", "refs")}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
