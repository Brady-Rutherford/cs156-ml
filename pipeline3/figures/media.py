"""The short clips in the notebook, made once on the Mac from the private files into media/.

Only my own voice and face: Prof. Watson's tiles are pixelated and his voice is not in any clip.
  voice_*.m4a    one sentence from a class no voice model trained on: the real recording, the untrained
                 model copying a clip of me, the fine-tuned voice, and the fine-tuned voice with no clip
  faces.mp4      the same seconds of the debate as our PCA face and as the pretrained lip-sync
  class.mp4      a few seconds of the final video
Each .mp4 also gets a small silent .gif, for viewers that do not play video inside a notebook."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from talk import assemble as A, common as C, extras as X  # noqa: E402

P, M = HERE.parent / "private", HERE.parent / "media"
LINE, T0, SECS = 25, 356.05, 7.0                          # "I wake up. I'm like, it's a perfect day ..."
NOTE = "AI-generated: a synthetic voice and face of Brady, made by him for a CS156 project. Not a real recording."


def sh(*a):
    subprocess.run([C.ffmpeg_bin(), "-v", "error", "-y", *map(str, a)], check=True)


def voices():
    c, o = "brady_105078_05128650", P / "voices/pod/out"
    for name, f in (("real", P / f"voices/clips/brady/heldout/{c}.wav"), ("untrained", o / f"voxcpm2-ft-r1-s000000@accent+long/accent/AIGEN_accent_{c}.wav"),
                    ("finetuned", o / f"voxcpm2-ft-r2-s000650@accent+long/accent/AIGEN_accent_{c}.wav"), ("finetuned_no_clip", o / f"voxcpm2-ft-r2-s000650@noref/accent/AIGEN_noref_{c}.wav")):
        sh("-i", f, "-af", "loudnorm=I=-20:TP=-2", "-ac", 1, "-ar", 24000, "-c:a", "aac", "-b:a", "48k", "-metadata",
           "comment=" + ("A real recording of Brady, from a class recording" if name == "real" else NOTE), M / f"voice_{name}.m4a")


def write(name, frames, fps, gif_w, gif_fps, colours=96, dither="bayer:bayer_scale=4", gif_s=SECS):
    wav = X.read_audio(P / "talk/video/AIGEN_debate_final.mp4")[int(T0 * X.SR): int((T0 + SECS) * X.SR)]
    with tempfile.TemporaryDirectory() as td:
        w = X.write_wav(Path(td) / "a.wav", wav)
        C.write_video(M / f"{name}.mp4", frames, fps=fps, audio=w, title=name, comment=NOTE, crf=27)
    sh("-i", M / f"{name}.mp4", "-t", gif_s, "-vf", f"fps={gif_fps},scale={gif_w}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors={colours}:stats_mode=diff[p];[b][p]paletteuse=dither={dither}:diff_mode=rectangle",
       "-loop", 0, M / f"{name}.gif")
    sh("-ss", 2, "-i", M / f"{name}.mp4", "-frames:v", 1, "-vf", "scale=480:-1", "-q:v", 5, M / f"{name}.jpg")


def faces(side=320, fps=24):
    from PIL import Image, ImageDraw
    line = json.loads((P / "talk/video/AIGEN_debate_final.json").read_text())["lines"][LINE]
    cap = cv2.VideoCapture(str(P / f"talk/lipsync/out/latentsync/brady/debate__Chybrid/AIGEN_latentsync_line_{LINE:03d}_brady_raw.mp4"))
    pre = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        pre.append(cv2.resize(f[..., ::-1], (side, side), interpolation=cv2.INTER_AREA))
    tr = A.StripTrack(P / "talk/stage_a2f/pca_k512/debate/C_hybrid/strip_brady.npz")
    W, H0, F0 = 2 * side + 8, 26, 34
    base = Image.new("RGB", (W, H0 + side + F0), X.BG)
    X.banner(base, "AI-generated voice and face of Brady", H0)
    d = ImageDraw.Draw(base)
    for x, t in ((side / 2, "ours: 96-pixel PCA"), (side * 1.5 + 8, "pretrained lip-sync")):
        d.text((x, H0 + side + F0 / 2), t, font=C.font(16, True, "sans"), fill=(235, 235, 235), anchor="mm")
    base = np.asarray(base, np.uint8)

    def gen():
        for j in range(int(SECS * fps)):
            t = T0 + j / fps
            fr = base.copy()
            fr[H0:H0 + side, :side] = cv2.resize(tr.frame(t)[1], (side, side), interpolation=cv2.INTER_CUBIC)
            fr[H0:H0 + side, side + 8:] = pre[int(np.clip((t - line["start_s"]) * 25, 0, len(pre) - 1))]
            yield fr
    write("faces", gen(), fps, 420, 6, 64, "none", 5)


def in_class(w=960, h=540):
    cap = cv2.VideoCapture(str(P / "talk/video/AIGEN_debate_final.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(T0 * fps))

    def gen():
        for _ in range(int(SECS * fps)):
            ok, f = cap.read()
            for x, y, tw, th, n in ((3, 51, 196, 157, 9), (1179, 664, 404, 400, 13)):        # the professor's tiles
                tile = f[y:y + th, x:x + tw]
                f[y:y + th, x:x + tw] = cv2.resize(cv2.resize(tile, (n, max(1, n * th // tw)), interpolation=cv2.INTER_AREA), (tw, th), interpolation=cv2.INTER_NEAREST)
                cv2.putText(f, "Watson-GPT", (x + 8, y + th - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45 if tw < 300 else 0.8, (255, 255, 255), 1 if tw < 300 else 2, cv2.LINE_AA)
            f[2:44, 192:700] = f[20, 900]
            yield cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1]
    write("class", gen(), 24, 700, 6, 64, "none", 5)


if __name__ == "__main__":
    M.mkdir(exist_ok=True)
    voices()
    faces()
    in_class()
