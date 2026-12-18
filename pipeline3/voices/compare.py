"""One comparison folder for listening: real speech and the clones of several models/variants.

Run on the Mac after `pod/pull.sh`:

    .venv/bin/python pipeline3/voices/compare.py --person brady            # the accent set, every variant pulled
    .venv/bin/python pipeline3/voices/compare.py --person watson --task listen --tags voxcpm2,voxcpm2@long,qwen3tts,qwen3tts@long
    .venv/bin/python pipeline3/voices/compare.py --person brady --blind      # shuffled order, key in a separate file
    .venv/bin/python pipeline3/voices/compare.py --person watson --task heyman --tags voxcpm2,voxcpm2@heyman
    .venv/bin/python pipeline3/voices/compare.py --person watson --announce \
        --tags voxcpm2-ft-watson-r1-s000000@heyman,voxcpm2-ft-watson-r1-s000650@heyman,voxcpm2-ft-watson-r1-s000650@long \
        --labels "voxcpm2-ft-watson-r1-s000000@heyman=Zero-shot, short reference;voxcpm2-ft-watson-r1-s000650@heyman=Fine-tuned 650, short reference;voxcpm2-ft-watson-r1-s000650@long=Fine-tuned 650, long reference"

Layout of the track (each segment loudness-normalised to -20 LUFS, 24 kHz, 0.8 s between
segments, a short beep before every clone):
  Part A, per held-out sentence: the REAL clip of those words, then each variant's clone.
  Part B (accent task only), per variant: the start of its reference (what it was given), then
  its clones of the vowel sentences.
Output in pipeline3/private/voices/compare/<person>_<task>/: numbered segment files (REAL_* for
real speech, AIGEN_* for clones, the latter carrying the AI-generated INFO tag), cues.csv and
cues.json (order, start/end in the track, what each segment is), and the whole track
AIGEN_compare_<person>_<task>.wav, which starts with the tone marker and is tagged as holding
AI-generated speech. With --blind the variant order inside each group is shuffled (seeded) and
the names in cues.csv are replaced by letters; key.json maps them back.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from voices import audio  # noqa: E402

PRIV = HERE.parent / "private" / "voices"
SR = 24000
GAP_S = 0.8
REF_EXCERPT_S = 8.0


def _load(path: Path) -> np.ndarray:
    x, sr = audio.read_wav(path)
    x = audio.resample(x, sr, SR)
    y, _ = audio.normalise_loudness(x, SR, -20.0)
    return y


def _beep() -> np.ndarray:
    t = np.arange(int(0.12 * SR)) / SR
    return audio.fade(0.1 * np.sin(2 * np.pi * 1000 * t), SR, 10).astype(np.float32)


def discover(pod_out: Path, task: str, person: str) -> list[str]:
    tags = []
    for d in sorted(p for p in pod_out.iterdir() if p.is_dir() and p.name != "checks"):
        man = d / task / "manifest.jsonl"
        if man.exists() and any(json.loads(x)["person"] == person for x in man.read_text().splitlines() if x.strip()):
            tags.append(d.name)
    return tags


def build(person: str, task: str, tags: list[str], pod_out: Path, clips_dir: Path, out: Path,
          blind: bool = False, seed: int = 0) -> dict:
    rows: dict[str, list[dict]] = {}
    for t in tags:
        man = pod_out / t / task / "manifest.jsonl"
        if not man.exists():
            raise SystemExit(f"no {task} results for {t} (pull first)")
        rows[t] = [json.loads(x) for x in man.read_text().splitlines() if x.strip()]
        rows[t] = [r for r in rows[t] if r["person"] == person]
    letters = {t: chr(ord("A") + i) for i, t in enumerate(tags)}
    rng = random.Random(seed)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    segs: list[dict] = []

    def add(kind: str, label: str, x: np.ndarray, group: str, ai: bool):
        segs.append({"kind": kind, "label": label, "group": group, "x": x, "ai": ai})

    def order(ts: list[str]) -> list[str]:
        ts = list(ts)
        if blind:
            rng.shuffle(ts)
        return ts

    first = rows[tags[0]]
    if task == "heyman":                     # his real "hey man" clips first (listening-only set on the Mac)
        import pandas as pd

        idx = pd.read_parquet(clips_dir / "index.parquet")
        for r in idx[(idx["person"] == person) & (idx["split"] == "heyman_real")].itertuples():
            add("real", f"REAL, him saying it ({r.clip_id})", _load(clips_dir / r.file), "real 'hey man'", False)
        for k in sorted({r["item"] for r in first}):
            for t in order(tags):
                m = next((r for r in rows[t] if r.get("item") == k), None)
                if m:
                    add("clone", f"{t} {k}", _load(pod_out / t / task / m["file"]), k, True)
    held = [r for r in first if r.get("real_clip")]
    for k, r0 in enumerate(held):
        g = f"sentence {k + 1}"
        real = clips_dir / r0["real_file"]
        add("real", f"REAL, held-out clip {r0['real_clip']}", _load(real), g, False)
        for t in order(tags):
            m = next((r for r in rows[t] if r.get("real_clip") == r0["real_clip"]), None)
            if m:
                add("clone", t, _load(pod_out / t / task / m["file"]), g, True)
    vowels = sorted({r["item"] for r in first if str(r.get("item", "")).startswith("vowels")})
    for t in order(tags):
        if task == "heyman":                 # the reference each variant was given
            r0 = rows[t][0]
            joined = pod_out / t / "refs" / f"REAL_ref_{person}.wav"
            ref = _load(joined) if joined.exists() else _find_clip((r0.get("ref_clips") or [r0["ref_clip"]])[0], clips_dir)
            add("real", f"REAL, the reference given to {t}", ref[:int(REF_EXCERPT_S * SR)],
                f"variant {letters[t] if blind else t}", False)
            continue
        if not vowels:
            break
        r0 = rows[t][0]
        g = f"variant {letters[t] if blind else t}"
        joined = pod_out / t / "refs" / f"REAL_ref_{person}.wav"
        if joined.exists():
            ref = _load(joined)
        else:
            ids = r0.get("ref_clips") or [r0["ref_clip"]]
            ref = _find_clip(ids[0], clips_dir)
        add("real", f"REAL, the reference given to {t}", ref[:int(REF_EXCERPT_S * SR)], g, False)
        for v in vowels:
            m = next((r for r in rows[t] if r.get("item") == v), None)
            if m:
                add("clone", f"{t} {v}", _load(pod_out / t / task / m["file"]), g, True)
    # write the segments, the cue sheet and the track
    marker = audio.tone_marker(SR)
    parts = [np.zeros(int(0.2 * SR), np.float32), marker, np.zeros(int(0.6 * SR), np.float32)]
    pos = sum(len(p) for p in parts)
    cues = []
    for i, sgm in enumerate(segs, 1):
        name = sgm["label"]
        if blind and sgm["kind"] == "clone":
            name = name.replace(name.split()[0], f"variant {letters[name.split()[0]]}", 1)
        prefix = "AIGEN" if sgm["ai"] else "REAL"
        fname = f"{i:03d}_{prefix}_{_slug(name.removeprefix('REAL, '))}.wav"
        info = audio.ai_info(name, "compare set") if sgm["ai"] else {"INAM": f"REAL recording: {name}",
                                                                      "ICMT": "Real speech. Not AI-generated."}
        audio.write_wav(out / fname, sgm["x"], SR, info)
        if sgm["ai"]:
            parts.append(_beep())
            parts.append(np.zeros(int(0.25 * SR), np.float32))
            pos += int(0.12 * SR) + int(0.25 * SR)
        cues.append({"n": i, "group": sgm["group"], "what": name, "ai_generated": sgm["ai"], "file": fname,
                     "start_s": round(pos / SR, 2), "end_s": round((pos + len(sgm["x"])) / SR, 2)})
        parts += [sgm["x"], np.zeros(int(GAP_S * SR), np.float32)]
        pos += len(sgm["x"]) + int(GAP_S * SR)
    track = np.concatenate(parts)
    tname = f"AIGEN_compare_{person}_{task}.wav"
    audio.write_wav(out / tname, track, SR, audio.ai_info(
        f"comparison, {person}, {task}", "Holds real recordings and AI-generated clones: see cues.csv. "
        "Every clone is preceded by a short beep."))
    with open(out / "cues.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cues[0]))
        w.writeheader()
        w.writerows(cues)
    (out / "cues.json").write_text(json.dumps(cues, indent=1))
    if blind:
        (out / "key.json").write_text(json.dumps({f"variant {v}": t for t, v in letters.items()}, indent=1))
    return {"folder": str(out), "segments": len(segs), "clones": sum(s["ai"] for s in segs),
            "minutes": round(len(track) / SR / 60, 1), "tags": tags, "blind": blind}


def _find_clip(clip_id: str, clips_dir: Path) -> np.ndarray:
    hits = list(clips_dir.glob(f"*/*/{clip_id}.wav")) + list((PRIV / "extra_ref").glob(f"*/cuts/{clip_id}.wav"))
    if not hits:
        raise SystemExit(f"reference clip {clip_id} not found on this Mac")
    return _load(hits[0])


def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "@+-." else "_" for ch in s)[:80]


# --------------------------------------------------------------------------- announced track

NUMBER_WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]


def _spoken(text: str, voice: str | None = None) -> np.ndarray:
    """A spoken label from macOS `say` (an announcer voice, not a clone), as 24 kHz mono."""
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        aiff, wav = Path(td) / "l.aiff", Path(td) / "l.wav"
        subprocess.run(["say", *(["-v", voice] if voice else []), "-o", str(aiff), text], check=True,
                       capture_output=True, timeout=60)
        subprocess.run([shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg", "-hide_banner", "-loglevel", "error",
                        "-y", "-i", str(aiff), "-ac", "1", "-ar", str(SR), str(wav)], check=True, timeout=60)
        x, sr = audio.read_wav(wav)
    y, _ = audio.normalise_loudness(x, sr, -23.0)
    return y


def parse_labels(s: str) -> dict[str, str]:
    """'tag=Label;tag=Label' (semicolons, since labels may hold commas)."""
    out = {}
    for part in (s or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def build_announced(person: str, task: str, tags: list[str], labels: dict[str, str], pod_out: Path, clips_dir: Path,
                    out: Path, voice: str | None = None, speak=_spoken) -> dict:
    """The owner's format: per sentence, "Sentence N", then for each version its spoken label, the
    clip, and a beep; the REAL recording first wherever one exists (held-out sentences). Versions
    are the tags in the given order, named by `labels` (default: the tag)."""
    rows: dict[str, list[dict]] = {}
    for t in tags:
        man = pod_out / t / task / "manifest.jsonl"
        if not man.exists():
            raise SystemExit(f"no {task} results for {t} (pull first)")
        rows[t] = [r for r in (json.loads(x) for x in man.read_text().splitlines() if x.strip()) if r["person"] == person]
    items = []
    for r in rows[tags[0]]:
        key = r.get("item") or r.get("real_clip")
        if key not in [i[0] for i in items]:
            items.append((key, r.get("real_clip"), r.get("real_file")))
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cache: dict[str, np.ndarray] = {}

    def say(text: str) -> np.ndarray:
        if text not in cache:
            cache[text] = speak(text, voice)
        return cache[text]

    beep = _beep()
    z = lambda sec: np.zeros(int(sec * SR), np.float32)  # noqa: E731
    parts = [z(0.2), audio.tone_marker(SR), z(0.6)]
    pos = sum(len(x) for x in parts)
    cues, n = [], 0

    def put(kind: str, what: str, x: np.ndarray, ai: bool, label: str | None, group: str):
        nonlocal pos, n
        if label:
            lab = say(label)
            parts.extend([lab, z(0.35)])
            pos += len(lab) + int(0.35 * SR)
        n += 1
        fname = f"{n:03d}_{'AIGEN' if ai else 'REAL'}_{_slug(what)}.wav"
        info = audio.ai_info(what, "compare set") if ai else {"INAM": f"REAL recording: {what}",
                                                              "ICMT": "Real speech. Not AI-generated."}
        audio.write_wav(out / fname, x, SR, info)
        cues.append({"n": n, "group": group, "label_spoken": label or "", "what": what, "ai_generated": ai,
                     "file": fname, "start_s": round(pos / SR, 2), "end_s": round((pos + len(x)) / SR, 2)})
        parts.extend([x, z(0.25), beep, z(0.9)])
        pos += len(x) + int(0.25 * SR) + len(beep) + int(0.9 * SR)

    for k, (key, real_clip, real_file) in enumerate(items):
        group = f"sentence {k + 1}"
        num = NUMBER_WORDS[k] if k < len(NUMBER_WORDS) else str(k + 1)
        head = say(f"Sentence {num}.")
        parts.extend([head, z(0.5)])
        pos += len(head) + int(0.5 * SR)
        if real_clip and real_file and (clips_dir / real_file).exists():
            put("real", f"REAL {real_clip}", _load(clips_dir / real_file), False, "Real recording.", group)
        for t in tags:
            m = next((r for r in rows[t] if (r.get("item") or r.get("real_clip")) == key), None)
            if m:
                put("clone", t, _load(pod_out / t / task / m["file"]), True, labels.get(t, t) + ".", group)
    track = np.concatenate(parts + [z(0.5)])
    tname = f"AIGEN_compare_{person}_{task}_announced.wav"
    audio.write_wav(out / tname, track, SR, audio.ai_info(
        f"announced comparison, {person}", "Real recordings and AI-generated clones, each announced by a "
        "macOS system voice (not a clone) and followed by a beep: see cues.csv."))
    with open(out / "cues.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cues[0]))
        w.writeheader()
        w.writerows(cues)
    (out / "cues.json").write_text(json.dumps(cues, indent=1))
    return {"folder": str(out), "sentences": len(items), "clips": len(cues), "minutes": round(len(track) / SR / 60, 1),
            "track": tname}


def numbers(person: str, task: str, tags: list[str], pod_out: Path) -> list[dict]:
    """Per variant and sentence, the accent numbers of each clone (from the pulled
    accent_scores.jsonl): JS to his real classroom profile and the group masses. No text."""
    f = pod_out / "checks" / "accent_scores.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
    out = []
    for t in tags:
        for r in rows:
            if r.get("tag") == t and r.get("task") == task and r.get("person") == person:
                out.append({"tag": t, "item": r.get("item"), "js_to_real": r.get("js_to_real"),
                            **{k: r.get(k) for k in ("south_african", "indian", "us", "british")}})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--person", default="brady", choices=["brady", "watson"])
    ap.add_argument("--task", default="accent", choices=["accent", "listen", "heyman"])
    ap.add_argument("--tags", default="", help="comma-separated model[@variant] folders (default: all pulled)")
    ap.add_argument("--pod-out", type=Path, default=PRIV / "pod" / "out")
    ap.add_argument("--clips", type=Path, default=PRIV / "clips")
    ap.add_argument("--out", type=Path, help="default: private/voices/compare/<person>_<task>")
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--numbers", action="store_true", help="print each clone's accent numbers per sentence, no folder")
    ap.add_argument("--announce", action="store_true",
                    help="the announced format: per sentence a spoken label before each clip and a beep after it")
    ap.add_argument("--labels", default="", help="announce: 'tag=Spoken label;tag=Spoken label'")
    ap.add_argument("--say-voice", default=None, help="announce: a macOS voice for the labels (default: the system's)")
    args = ap.parse_args(argv)
    tags = [t for t in args.tags.split(",") if t] or discover(args.pod_out, args.task, args.person)
    if not tags:
        raise SystemExit("nothing pulled for that person and task")
    if args.numbers:
        for r in numbers(args.person, args.task, tags, args.pod_out):
            print(json.dumps(r))
        return 0
    out = args.out or PRIV / "compare" / f"{args.person}_{args.task}{'_announced' if args.announce else ''}"
    if args.announce:
        print(json.dumps(build_announced(args.person, args.task, tags, parse_labels(args.labels), args.pod_out,
                                         args.clips, out, args.say_voice)))
        return 0
    print(json.dumps(build(args.person, args.task, tags, args.pod_out, args.clips, out, args.blind, args.seed)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
