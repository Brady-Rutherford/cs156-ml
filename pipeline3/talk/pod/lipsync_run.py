"""On the POD: rung 2's pretrained steps. Standalone (stdlib, numpy, OpenCV; gfpgan for `inputs`).

    python lipsync_run.py inputs     --root ~/p3t [--upscalers gfpgan,lanczos]
    python lipsync_run.py latentsync --root ~/p3t --wavs SET [--only VARIANT] [--max-items N]
    python lipsync_run.py musetalk   --root ~/p3t --wavs SET [--only VARIANT]

inputs      each face source (data/sources/<person>/<variant>/, from `talk.lipsync prep` on the
            Mac) upscaled so the face is about 300 px tall (frame <= 1024 px): GFPGAN v1.4 face
            restoration with a Real-ESRGAN x2 background (a labelled pretrained step), and plain
            Lanczos for comparison. A stage still is restored once and then moved by its real
            head motion, so restoration cannot flicker. Written as a 25 fps video
            work/inputs/<person>/<variant>__<upscaler>/input25.mp4 with meta.json (scale, boxes).
latentsync  LatentSync 1.6 for every input of a person and every WAV of that person in
            data/wavs/<SET>/ (person from the file name: *_brady*.wav, *_watson*.wav), plus 4 s
            of silence (the idle clip). One CLI call per item, from a private copy of the repo
            per GPU (its ./temp is shared otherwise), inside `flock ~/.gpu-<GPU>.lock` unless
            LOCK=0. The 16 kHz audio it writes is replaced by the original WAV.
musetalk    MuseTalk 1.5, all WAVs of one input in one call (one model load).
Outputs: out/<model>/<person>/<variant>__<upscaler>/AIGEN_<model>_<wav stem>_raw.mp4 (the
pretrained output, AI statement in the metadata; an intermediate that talk.lipsync project reads)
and ..._preview.mp4 (the same with a visible label strip), and manifest.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

LABEL = "AI-GENERATED: lip motion by an external pretrained model ({model}); synthetic voice"
COMMENT = ("AI-generated video: lip motion by the external pretrained model {model}, driven by a "
           "synthetic (cloned) voice; made with the permission of both people for a CS156 class project.")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
PEOPLE = ("brady", "watson")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run(cmd: list[str], cwd: Path | None = None, lock: bool = True, env: dict | None = None) -> int:
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    if lock and os.environ.get("LOCK", "1") != "0" and shutil.which("flock"):
        cmd = ["flock", str(Path.home() / f".gpu-{gpu}.lock")] + cmd
    log("$", " ".join(str(c) for c in cmd[-12:]))
    return subprocess.run(cmd, cwd=cwd, env=env).returncode


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def person_of(name: str) -> str | None:
    return next((p for p in PEOPLE if f"_{p}" in name), None)


def even(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return img[:h - h % 2, :w - w % 2]


# --------------------------------------------------------------------------- inputs


class Restorer:
    def __init__(self, root: Path, upscale: int):
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from gfpgan import GFPGANer
        from realesrgan import RealESRGANer
        w = root / "models" / "restore"
        os.chdir(w)                     # GFPGAN keeps its helper weights under ./gfpgan/weights
        bg = RealESRGANer(scale=2, model_path=str(w / "RealESRGAN_x2plus.pth"),
                          model=RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2),
                          tile=400, tile_pad=10, pre_pad=0, half=True)
        self.r = GFPGANer(model_path=str(w / "GFPGANv1.4.pth"), upscale=upscale, arch="clean",
                          channel_multiplier=2, bg_upsampler=bg)

    def __call__(self, bgr: np.ndarray, weight: float = 0.5) -> tuple[np.ndarray, int]:
        faces, _, out = self.r.enhance(bgr, has_aligned=False, only_center_face=True, paste_back=True, weight=weight)
        return out, len(faces)


def upscale_factor(meta: dict) -> int:
    fh = float(np.median([b[3] for b in meta["face_boxes"]]))
    W, H = meta["size"]
    u = int(np.clip(round(300.0 / max(fh, 1.0)), 1, 8))
    return int(max(1, min(u, 1024 // max(W, H))))


def head_mask(shape, box, scale: float) -> np.ndarray:
    """A soft ellipse over the head (face box widened for hair, ears and chin), 1 inside."""
    import cv2
    H, W = shape[:2]
    fx, fy, fw, fh = (float(v) * scale for v in box)
    cx, cy = fx + fw / 2, fy + fh * 0.42
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - cx) / (fw * 0.95)) ** 2 + ((yy - cy) / (fh * 0.95)) ** 2
    m = np.clip((1.25 - r2) / 0.5, 0, 1).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), max(1.0, fh * 0.06))[..., None]


def motion_frames(img: np.ndarray, box, track, scale: float = 1.0, head_mask_on: bool = True,
                  head_mask: bool | None = None) -> list[np.ndarray]:
    """The still moved by `track` (rows dx, dy in face heights, scale, rotation in degrees, or
    the older dx, dy, scale) about the face centre; with a head mask only the head moves and
    the background stays where it is."""
    import cv2
    if head_mask is not None:
        head_mask_on = head_mask
    fx, fy, fw, fh = (float(v) * scale for v in box)
    cx, cy = fx + fw / 2, fy + fh / 2
    H, W = img.shape[:2]
    mask = globals()["head_mask"](img.shape, box, scale) if head_mask_on else None
    out = []
    for row in track:
        dx, dy, s = row[0], row[1], row[2]
        rot = row[3] if len(row) > 3 else 0.0
        if dx == 0 and dy == 0 and s == 1 and rot == 0:
            out.append(img.copy())
            continue
        M = cv2.getRotationMatrix2D((cx, cy), float(rot), float(s))
        M[0, 2] += dx * fh
        M[1, 2] += dy * fh
        w = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        if mask is not None:
            w = (w.astype(np.float32) * mask + img.astype(np.float32) * (1 - mask) + 0.5).astype(np.uint8)
        out.append(w)
    return out


def read_video_bgr(path: Path) -> list[np.ndarray]:
    import cv2
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


def flicker(frames: list[np.ndarray], ref: list[np.ndarray]) -> float:
    """Mean frame-to-frame change of `frames` over that of `ref` (the same clip, plainly
    upscaled): about 1 is stable, clearly above 1 is restoration flicker."""
    def motion(fs):
        g = [f.astype(np.float32).mean(2) for f in fs]
        return float(np.mean([np.abs(a - b).mean() for a, b in zip(g[1:], g[:-1])])) if len(g) > 1 else 0.0
    return round(motion(frames) / max(motion(ref), 1e-6), 3)


def make_inputs(root: Path, upscalers: list[str], force: bool = False) -> None:
    import cv2
    src_root = root / "data" / "sources"
    restorers: dict[int, Restorer] = {}
    for meta_p in sorted(src_root.glob("*/*/meta.json")):
        meta = json.loads(meta_p.read_text())
        d = meta_p.parent
        U = upscale_factor(meta)
        if meta["kind"] == "video":
            frames_in = read_video_bgr(d / meta["clip"])
        else:
            frames_in = [cv2.imread(str(p)) for p in sorted((d / "frames").glob("f_*.png"))]
        for up in upscalers:
            od = root / "work" / "inputs" / meta["person"] / f"{meta['variant']}__{up}"
            if (od / "input25.mp4").exists() and not force:
                continue
            od.mkdir(parents=True, exist_ok=True)
            n_restored = None
            if up == "gfpgan":
                if U not in restorers:
                    restorers[U] = Restorer(root, U)
                R = restorers[U]
                if meta["kind"] == "stage" and meta.get("base"):
                    base, n_restored = R(cv2.imread(str(d / meta["base"])))
                    frames = motion_frames(base, meta["base_face_box"], meta.get("track") or meta["sway"], U,
                                           head_mask=bool(meta.get("head_mask", False)))
                elif meta["kind"] == "video":
                    # every frame restored with the same settings; then an optional light temporal
                    # blend (TEMPORAL_BLEND, default 0.3: 30% of the previous output) against flicker
                    frames, n_restored = [], 0
                    a = float(os.environ.get("TEMPORAL_BLEND", "0.3"))
                    prev = None
                    for f in frames_in:
                        o, k = R(f, weight=0.5)
                        n_restored += k
                        if prev is not None and a > 0 and prev.shape == o.shape:
                            o = (o.astype(np.float32) * (1 - a) + prev.astype(np.float32) * a + 0.5).astype(np.uint8)
                        frames.append(o)
                        prev = o
                    ref = [cv2.resize(f, (frames[0].shape[1], frames[0].shape[0]), interpolation=cv2.INTER_LANCZOS4)
                           for f in frames_in]
                    meta["flicker_vs_lanczos"] = flicker(frames, ref)
                    log(f"flicker of the restored clip vs a plain upscale: {meta['flicker_vs_lanczos']} (1 = stable)")
                else:
                    frames, n_restored = [], 0
                    for f in frames_in:
                        o, k = R(f)
                        frames.append(o)
                        n_restored += k
            else:
                if meta["kind"] == "stage" and meta.get("base"):
                    base = cv2.resize(cv2.imread(str(d / meta["base"])), None, fx=U, fy=U, interpolation=cv2.INTER_LANCZOS4)
                    frames = motion_frames(base, meta["base_face_box"], meta.get("track") or meta["sway"], U,
                                           head_mask=bool(meta.get("head_mask", False)))
                else:
                    frames = [cv2.resize(f, None, fx=U, fy=U, interpolation=cv2.INTER_LANCZOS4) for f in frames_in]
            frames = [even(f) for f in frames]
            tmp = od / "frames"
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir()
            for k, f in enumerate(frames):
                cv2.imwrite(str(tmp / f"f_{k:03d}.png"), f)
            if len(frames) == 1:
                ffmpeg("-loop", "1", "-framerate", "25", "-t", "2.0", "-i", str(tmp / "f_000.png"),
                       "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", str(od / "input25.mp4"))
            else:
                ffmpeg("-framerate", str(meta.get("fps", 24)), "-i", str(tmp / "f_%03d.png"), "-vf", "fps=25",
                       "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", str(od / "input25.mp4"))
            shutil.rmtree(tmp, ignore_errors=True)
            h, w = frames[0].shape[:2]
            (od / "meta.json").write_text(json.dumps({**meta, "upscaler": up, "scale": U, "input_size": [w, h],
                                                      "faces_restored": n_restored,
                                                      "face_boxes_input": (np.array(meta["face_boxes"]) * U).round(1).tolist()},
                                                     indent=1))
            if meta["kind"] == "video":       # the real clip itself is the listener's idle footage
                idle_dir = root / "out" / "sources" / meta["person"] / f"{meta['variant']}__{up}"
                idle_dir.mkdir(parents=True, exist_ok=True)
                ffmpeg("-i", str(od / "input25.mp4"), "-c:v", "copy", "-movflags", "+use_metadata_tags",
                       "-metadata", f"title=[AI-GENERATED] idle source, {meta['person']}",
                       "-metadata", "comment=Real class video of this person (listening), upscaled for display; "
                                    "used as the idle tile of the AI-generated debate.",
                       str(idle_dir / f"AIGEN_idle_{meta['person']}_source.mp4"))
            log(f"input {meta['person']}/{meta['variant']}__{up}: x{U}, {w}x{h}, restored faces: {n_restored}")


# --------------------------------------------------------------------------- lip-sync


def silence_wav(path: Path, seconds: float = 8.0, sr: int = 16000) -> Path:
    if not path.exists():
        rng = np.random.default_rng(0)
        x = (rng.normal(0, 10 ** (-60 / 20), int(seconds * sr)) * 32767).astype("<i2")
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(x.tobytes())
    return path


def items(root: Path, wav_set: str, only: str | None) -> list[tuple[Path, Path, Path]]:
    """(input dir, wav, output dir) for every input and every WAV of that input's person."""
    wavs = sorted((root / "data" / "wavs" / wav_set).glob("*.wav"))
    out = []
    for inp in sorted((root / "work" / "inputs").glob("*/*/input25.mp4")):
        person = inp.parent.parent.name
        if only and not any(o and o in inp.parent.name for o in only.split(",")):
            continue
        mine = [w for w in wavs if person_of(w.name) == person]
        meta_i = json.loads((inp.parent / "meta.json").read_text()) if (inp.parent / "meta.json").exists() else {}
        own_idle = meta_i.get("kind") == "video" and meta_i.get("listening", True)   # listening video: its own idle clip
        if os.environ.get("NO_IDLE", "0") != "1" and not own_idle:
            mine.append(silence_wav(root / "work" / "silence" / f"AIGEN_idle_{person}.wav", seconds=8.0))
        for w in mine:
            out.append((inp.parent, w, Path(person) / inp.parent.name))
    return out


def finish(tmp_out: Path, wav: Path, raw: Path, model: str, man: Path, extra: dict) -> bool:
    """Original WAV muxed back in, AI statement in the metadata, a labelled preview."""
    if not tmp_out.exists() or tmp_out.stat().st_size == 0:
        log(f"!! no output for {raw.name}")
        return False
    raw.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg("-i", str(tmp_out), "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
           "-b:a", "160k", "-shortest", "-movflags", "+use_metadata_tags",
           "-metadata", f"title=[AI-GENERATED] {raw.stem}", "-metadata", f"comment={COMMENT.format(model=model)}",
           "-metadata", "ai_generated=true", str(raw))
    txt = raw.with_suffix(".label.txt")
    txt.write_text(LABEL.format(model=model))
    vf = (f"pad=iw:ih+28:0:0:color=0x961414,drawtext=fontfile={FONT}:textfile={txt}:fontcolor=white:"
          f"fontsize=13:x=(w-tw)/2:y=h-21")
    ffmpeg("-i", str(raw), "-vf", vf, "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "copy",
           "-metadata", f"comment={COMMENT.format(model=model)}", str(raw.with_name(raw.name.replace("_raw", "_preview"))))
    txt.unlink(missing_ok=True)
    tmp_out.unlink(missing_ok=True)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(raw)], capture_output=True, text=True).stdout.strip() or 0)
    with man.open("a") as f:
        f.write(json.dumps({"file": raw.name, "model": model, "wav": wav.name, "dur_s": round(dur, 3),
                            "ai_generated": True, "label": LABEL.format(model=model), **extra}) + "\n")
    log(f"wrote {raw.name} ({dur:.1f} s)")
    return True


def workdir(root: Path, repo: str) -> Path:
    """A private copy of the repo per GPU (code only; checkpoints and models linked). Two runs on
    one GPU need a folder each (the repo writes fixed names under temp/): LS_WORK_TAG names it."""
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    src = root / "repos" / repo
    wd = root / "work" / f"{repo}-gpu{gpu}{os.environ.get('LS_WORK_TAG', '')}"
    if not wd.exists():
        # only at the top level: the code has its own package folders called "models"
        skip = {"checkpoints", "models", ".git", "temp"}
        shutil.copytree(src, wd, symlinks=True,
                        ignore=lambda d, names: [n for n in names if n in skip] if Path(d) == src else [])
        for heavy in ("checkpoints", "models"):
            if (src / heavy).exists():
                (wd / heavy).symlink_to(src / heavy)
    return wd


def latentsync(root: Path, wav_set: str, only: str | None, steps: int, guidance: float, seed: int,
               max_items: int, force: bool) -> None:
    py = root / "envs" / "latentsync" / "bin" / "python"
    wd = workdir(root, "LatentSync")
    extra = os.environ.get("LS_EXTRA", "--enable_deepcache").split()
    done = 0
    for inp, wav, rel in items(root, wav_set, only):
        tag = os.environ.get("OUT_TAG", "").strip()          # settings variants side by side
        od = root / "out" / "latentsync" / (rel.parent / f"{rel.name}__{tag}" if tag else rel)
        raw = od / f"AIGEN_latentsync_{wav.stem.replace('AIGEN_', '')}_raw.mp4"
        if raw.exists() and not force:
            continue
        if max_items and done >= max_items:
            break
        tmp = od / f"{raw.stem}.tmp.mp4"
        od.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        code = run([str(py), "-m", "scripts.inference", "--unet_config_path", "configs/unet/stage2_512.yaml",
                    "--inference_ckpt_path", "checkpoints/latentsync_unet.pt", "--inference_steps", str(steps),
                    "--guidance_scale", str(guidance), "--seed", str(seed), *extra,
                    "--video_path", str(inp / "input25.mp4"), "--audio_path", str(wav),
                    "--video_out_path", str(tmp)], cwd=wd)
        if code != 0:
            log(f"!! LatentSync failed ({code}) on {inp.name} + {wav.name}")
            continue
        meta = json.loads((inp / "meta.json").read_text())
        finish(tmp, wav, raw, "LatentSync 1.6", od / "manifest.jsonl",
               {"input": inp.name, "person": meta["person"], "upscaler": meta["upscaler"], "scale": meta["scale"],
                "steps": steps, "guidance": guidance, "seed": seed, "extra": " ".join(extra),
                "out_tag": os.environ.get("OUT_TAG", ""), "seconds": round(time.time() - t0, 1)})
        done += 1


def rotated_input(src: Path, offset: int, n_need: int, out: Path) -> Path:
    """The loop source (25 fps) started at frame `offset` and continued round the loop until
    n_need frames: the line's input begins where the listener footage is at that moment."""
    frames = read_video_bgr(src)
    P = len(frames)
    h, w = frames[0].shape[:2]
    proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                             "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "25", "-i", "pipe:0",
                             "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    for j in range(n_need):
        proc.stdin.write(frames[(offset + j) % P].tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed writing the rotated input")
    return out


def run_plan(root: Path, plan_path: Path, wav_set: str, person: str | None, steps: int, guidance: float,
             seed: int, force: bool, upscaler: str = "gfpgan") -> None:
    """Every item of the Mac's lip-sync plan (talk.assemble --plan-out): each line from its topic
    segment's loop source at its planned offset; a silent idle clip for speaking sources."""
    plan = json.loads(Path(plan_path).read_text())
    py = root / "envs" / "latentsync" / "bin" / "python"
    wd = workdir(root, "LatentSync")
    extra = os.environ.get("LS_EXTRA", "--enable_deepcache").split()
    tag = os.environ.get("OUT_TAG", "").strip()
    for it in plan["items"]:
        if person and it["person"] != person:
            continue
        inp = root / "work" / "inputs" / it["person"] / f"{it['source']}__{upscaler}"
        od = root / "out" / "latentsync" / it["person"] / ("debate" + (f"__{tag}" if tag else ""))
        od.mkdir(parents=True, exist_ok=True)
        if it.get("idle"):
            wav = silence_wav(root / "work" / "silence" / f"idle_{it['dur_s']:.2f}.wav", seconds=float(it["dur_s"]))
            raw = od / f"AIGEN_latentsync_idle_{it['person']}__{it['source']}_raw.mp4"
        else:
            wav = root / "data" / "wavs" / wav_set / it["wav"]
            raw = od / f"AIGEN_latentsync_{Path(it['wav']).stem.replace('AIGEN_', '')}_raw.mp4"
        if raw.exists() and not force:
            continue
        n_need = int(np.ceil((float(it["dur_s"]) + 1.0) * 25))
        tmp_in = od / f"{raw.stem}.input.mp4"
        rotated_input(inp / "input25.mp4", int(it["offset"]), n_need, tmp_in)
        tmp = od / f"{raw.stem}.tmp.mp4"
        t0 = time.time()
        code = run([str(py), "-m", "scripts.inference", "--unet_config_path", "configs/unet/stage2_512.yaml",
                    "--inference_ckpt_path", "checkpoints/latentsync_unet.pt", "--inference_steps", str(steps),
                    "--guidance_scale", str(guidance), "--seed", str(seed), *extra,
                    "--video_path", str(tmp_in), "--audio_path", str(wav), "--video_out_path", str(tmp)], cwd=wd)
        tmp_in.unlink(missing_ok=True)
        if code != 0:
            log(f"!! LatentSync failed ({code}) on {raw.name}")
            continue
        finish(tmp, wav, raw, "LatentSync 1.6", od / "manifest.jsonl",
               {"input": inp.name, "person": it["person"], "source": it["source"], "offset": it["offset"],
                "line": it.get("line"), "idle": bool(it.get("idle")), "steps": steps, "guidance": guidance,
                "seed": seed, "extra": " ".join(extra), "seconds": round(time.time() - t0, 1)})


def musetalk(root: Path, wav_set: str, only: str | None, force: bool) -> None:
    py = root / "envs" / "musetalk" / "bin" / "python"
    wd = workdir(root, "MuseTalk")
    by_input: dict[Path, list[tuple[Path, Path]]] = {}
    for inp, wav, rel in items(root, wav_set, only):
        by_input.setdefault(inp, []).append((wav, rel))
    for inp, todo in by_input.items():
        od = root / "out" / "musetalk" / todo[0][1]
        todo = [(w, r) for w, r in todo
                if force or not (od / f"AIGEN_musetalk_{w.stem.replace('AIGEN_', '')}_raw.mp4").exists()]
        if not todo:
            continue
        od.mkdir(parents=True, exist_ok=True)
        cfg = od / "musetalk_tasks.yaml"
        lines = []
        for k, (w, _r) in enumerate(todo):
            lines += [f"task_{k}:", f'  video_path: "{inp / "input25.mp4"}"', f'  audio_path: "{w}"',
                      f'  result_name: "mt_{k:03d}.mp4"']
        cfg.write_text("\n".join(lines) + "\n")
        res = od / "musetalk_results"
        t0 = time.time()
        code = run([str(py), "-m", "scripts.inference", "--inference_config", str(cfg), "--result_dir", str(res),
                    "--unet_model_path", "models/musetalkV15/unet.pth", "--unet_config", "models/musetalkV15/musetalk.json",
                    "--version", "v15", "--fps", "25", "--batch_size", "8"], cwd=wd)
        if code != 0:
            log(f"!! MuseTalk exited with {code} on {inp.name} (outputs written before a late error are kept)")
        meta = json.loads((inp / "meta.json").read_text())
        for k, (w, _r) in enumerate(todo):
            hit = sorted(res.rglob(f"mt_{k:03d}.mp4"))
            raw = od / f"AIGEN_musetalk_{w.stem.replace('AIGEN_', '')}_raw.mp4"
            if hit:
                tmp = od / f"{raw.stem}.tmp.mp4"
                shutil.move(str(hit[0]), tmp)
                finish(tmp, w, raw, "MuseTalk 1.5", od / "manifest.jsonl",
                       {"input": inp.name, "person": meta["person"], "upscaler": meta["upscaler"],
                        "scale": meta["scale"], "seconds_all": round(time.time() - t0, 1)})
            else:
                log(f"!! MuseTalk wrote no {raw.name}")
        shutil.rmtree(res, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["inputs", "latentsync", "musetalk", "plan"])
    ap.add_argument("--plan", type=Path, default=None, help="the Mac's lip-sync plan (talk.assemble --plan-out)")
    ap.add_argument("--person", default=None)
    ap.add_argument("--root", type=Path, default=Path.home() / "p3t")
    ap.add_argument("--wavs", default="smoke", help="a folder under data/wavs/")
    ap.add_argument("--upscalers", default="gfpgan,lanczos")
    ap.add_argument("--only", default=None, help="only inputs whose name contains this")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=1247)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.step == "inputs":
        make_inputs(a.root, [u for u in a.upscalers.split(",") if u], a.force)
    elif a.step == "latentsync":
        latentsync(a.root, a.wavs, a.only, a.steps, a.guidance, a.seed, a.max_items, a.force)
    elif a.step == "plan":
        run_plan(a.root, a.plan, a.wavs, a.person, a.steps, a.guidance, a.seed, a.force,
                 (a.upscalers.split(",") or ["gfpgan"])[0])
    else:
        musetalk(a.root, a.wavs, a.only, a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
