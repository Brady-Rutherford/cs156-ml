"""Speaker similarity (wavlm-base-plus-sv x-vectors, the second scale used on the pod) for the clips with NO reference audio, against the same real clips."""
import json, sys
from pathlib import Path
import numpy as np, torch
from math import gcd
from scipy.io import wavfile
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor, WavLMForXVector
torch.set_num_threads(4)
R = Path("private/voices/pod/out"); rid = "microsoft/wavlm-base-plus-sv"
fe = AutoFeatureExtractor.from_pretrained(rid); m = WavLMForXVector.from_pretrained(rid).eval()
def load(p):
    sr, y = wavfile.read(p); y = y.astype(np.float32) / (32768.0 if y.dtype == np.int16 else 2147483648.0 if y.dtype == np.int32 else 1.0)
    y = y.mean(1) if y.ndim > 1 else y; g = gcd(sr, 16000); return resample_poly(y, 16000 // g, sr // g).astype(np.float32)
def emb(p):
    with torch.no_grad(): e = m(**fe(load(p), sampling_rate=16000, return_tensors="pt")).embeddings[0].numpy()
    return e / np.linalg.norm(e)
idx = [json.loads(l) for l in open("private/voices/clips/index.jsonl")]
print("index keys:", list(idx[0])[:14], "splits:", sorted({r["split"] for r in idx}))
def wav(r):
    for c in (Path("private/voices/clips") / str(r.get("file", "")), Path("private/voices/clips") / r["person"] / Path(str(r.get("file", r.get("path", "")))).name):
        if c.is_file(): return c
    raise FileNotFoundError(r)
held = {p: [r for r in idx if r["person"] == p and r["split"] == "heldout"] for p in ("brady", "watson")}
E = {p: {r["clip_id"]: emb(wav(r)) for r in rs} for p, rs in held.items()}; print({p: len(v) for p, v in E.items()})
def score(e, skip=None): return {p: float(np.mean([e @ v for k, v in E[p].items() if k != skip])) for p in E}
out = []
for p in E:
    for k, e in E[p].items(): out.append(dict(voice=f"real_{p}", item=k, **score(e, k)))
for name, d, person in (("base_ref_brady", "voxcpm2-ft-r1-s000000@accent+long", "brady"), ("ft_ref_brady", "voxcpm2-ft-r2-s000650@accent+long", "brady"), ("ft_noref_brady", "voxcpm2-ft-r2-s000650@noref", "brady"),
                        ("base_ref_watson", "voxcpm2-ft-watson-r1-s000000@heyman", "watson"), ("ft_ref_watson", "voxcpm2-ft-watson-r1-s000650@heyman", "watson"), ("ft_noref_watson", "voxcpm2-ft-watson-r1-s000650@noref", "watson")):
    fs = sorted((R / d / "accent").glob(f"AIGEN_*{person}*.wav"))
    for f in fs: out.append(dict(voice=name, item=f.name, **score(emb(f))))
import pandas as pd
t = pd.DataFrame(out); t["closer_to"] = np.where(t.brady > t.watson, "brady", "watson")
t.to_csv("private/voices/pod/out/checks/xvector_cross.csv", index=False)
print(t.groupby("voice").agg(n=("item", "size"), to_brady=("brady", "mean"), to_watson=("watson", "mean"), closer_brady=("closer_to", lambda s: (s == "brady").mean())).round(3).to_string())
