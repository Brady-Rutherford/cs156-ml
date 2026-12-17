"""Extra reference recordings made by the person themself (e.g. a quiet-room phone recording),
cut at pauses into 8-15 s clips on the Mac, energy-based (no speech model). The pod transcribes
them with the pinned Whisper (`checks transcribe-extra`), then they serve three ways:

1. zero-shot reference (tts.py variant `clean`, `clean+long`),
2. a small supplement to the fine-tuning set (train split only, `source == "extra_ref"`, so a run
   without it is possible: ft.py --no-extra),
3. an extra real sample in the accent check (clean audio next to the classroom clips: if the
   checker answers differently for the same person, the channel is driving it).

    .venv/bin/python pipeline3/voices/extra_ref.py --person brady
        # reads pipeline3/private/voices/extra_ref/brady/*.{wav,m4a,mp3,flac,ogg,aac}; one file
        # per stem (WAV preferred); writes cuts/*.wav and cuts/index.jsonl next to them

Printed: counts and durations only.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from voices import audio  # noqa: E402

EXTRA_DIR = HERE.parent / "private" / "voices" / "extra_ref"
SR = 24000
EXTS = (".wav", ".m4a", ".mp3", ".flac", ".ogg", ".aac", ".mp4")
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"


def load_any(path: Path, sr: int = SR) -> np.ndarray:
    """Mono float audio at sr, from a WAV directly or anything else through ffmpeg."""
    if path.suffix.lower() == ".wav":
        try:
            x, rate = audio.read_wav(path)
            return audio.resample(x, rate, sr)
        except ValueError:
            pass                                       # e.g. 24-bit: let ffmpeg decode it
    cmd = [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(path), "-map", "0:a:0",
           "-ac", "1", "-ar", str(sr), "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True, check=True, timeout=600)
    return np.frombuffer(proc.stdout, "<i2").astype(np.float32) / 32768.0


def pick_files(d: Path) -> list[Path]:
    """One file per stem, WAV preferred (a WAV and its m4a original are the same recording)."""
    by: dict[str, Path] = {}
    for p in sorted(d.iterdir()):
        if p.is_file() and p.suffix.lower() in EXTS:
            if p.stem not in by or p.suffix.lower() == ".wav":
                by[p.stem] = p
    return [by[k] for k in sorted(by)]


def pauses(x: np.ndarray, sr: int, min_pause_s: float = 0.25, hop_s: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """(pause centres in s, active mask per 10 ms frame): runs of >= min_pause_s without speech
    energy (frames below the noise floor + 12 dB)."""
    p = audio.frame_power(x, sr, 0.025, hop_s)
    act, _ = audio.activity(p)
    quiet = ~act
    d = np.diff(np.r_[0, quiet.astype(np.int8), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    keep = (ends - starts) * hop_s >= min_pause_s
    return ((starts[keep] + ends[keep]) / 2) * hop_s, act


def segment(x: np.ndarray, sr: int = SR, min_s: float = 8.0, max_s: float = 15.0, target_s: float = 11.0
            ) -> list[tuple[float, float]]:
    """Cut points at pauses: segments of min_s..max_s seconds, as close to target_s as the pauses
    allow; a stretch with no usable pause is skipped. Speech-free segments are dropped."""
    centres, act = pauses(x, sr)
    if not act.any():
        return []
    first = np.flatnonzero(act)[0] * 0.01
    last = (np.flatnonzero(act)[-1] + 1) * 0.01
    cuts = [max(0.0, first - 0.15)] + [c for c in centres if first < c < last] + [min(len(x) / sr, last + 0.15)]
    out, i = [], 0
    while i < len(cuts) - 1:
        a = cuts[i]
        ok = [j for j in range(i + 1, len(cuts)) if min_s <= cuts[j] - a <= max_s]
        if ok:
            j = min(ok, key=lambda j: abs(cuts[j] - a - target_s))
            out.append((round(a, 3), round(cuts[j], 3)))
            i = j
        else:
            i += 1
    return out


def cut_dir(person: str, d: Path, min_s: float = 8.0, max_s: float = 15.0, log=print) -> dict:
    out = d / "cuts"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rows = []
    for f in pick_files(d):
        x = load_any(f)
        for a, b in segment(x, SR, min_s, max_s):
            y = audio.fade(x[int(a * SR):int(b * SR)], SR, 10)
            q = audio.quality(y, SR)
            cid = f"{person}clean_{f.stem}_{int(a * 1000):08d}".replace(" ", "_")
            audio.write_wav(out / f"{cid}.wav", y, SR)
            rows.append({"clip_id": cid, "person": person, "split": "extra", "source": "extra_ref",
                         "file": f"extra/{person}/{cid}.wav", "origin": f.name, "start_s": a, "end_s": b,
                         "dur_s": round(b - a, 3), "text": "", "snr_open_db": q["snr_open_db"],
                         "active_dbfs": q["active_dbfs"], "peak_dbfs": q["peak_dbfs"], "edge_rel_db": q["edge_rel_db"]})
        log(f"{f.name}: {len(x) / SR:.1f} s -> {sum(1 for r in rows if r['origin'] == f.name)} clips")
    with open(out / "index.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    tot = sum(r["dur_s"] for r in rows)
    return {"clips": len(rows), "seconds": round(tot, 1),
            "dur_s": [min((r["dur_s"] for r in rows), default=0), max((r["dur_s"] for r in rows), default=0)],
            "snr_open_db": [min((r["snr_open_db"] for r in rows), default=0), max((r["snr_open_db"] for r in rows), default=0)]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--person", default="brady", choices=["brady", "watson"])
    ap.add_argument("--dir", type=Path, help="default: pipeline3/private/voices/extra_ref/<person>")
    args = ap.parse_args(argv)
    d = args.dir or EXTRA_DIR / args.person
    print(json.dumps(cut_dir(args.person, d)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
