"""Small audio tools shared by the Mac (clip extraction) and the pod (synthesis, checks).

numpy and scipy only, so the same file runs in every environment. Nothing here touches the
network or prints audio content.

* WAV in and out (16-bit PCM, mono), with an optional RIFF LIST/INFO chunk: generated audio
  carries `AI_LABEL` in its INFO comment (ICMT) and title (INAM).
* Quality numbers for a cut clip: level, peak, clipping, an SNR estimate from the quietest
  frames, how continuously speech runs through the clip, bandwidth, and how well the energy
  lines up with the transcript's word times.
* MFCC statistics (a crude, model-free voice descriptor used for the local consistency check).
* ITU-R BS.1770-4 integrated loudness, loudness normalisation, a tone marker and the script
  combiner.
* Word error rate with a simple text normaliser.
"""

from __future__ import annotations

import re
import struct
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from scipy import signal

AI_LABEL = "AI-generated speech: a synthetic voice clone made for a CS156 class project. Not a real recording."
SOFTWARE = "cs156-ml pipeline3/voices"

# --------------------------------------------------------------------------- WAV


def to_float(x: np.ndarray) -> np.ndarray:
    """int16 / int32 / float -> float32 in [-1, 1], mono (channels averaged)."""
    x = np.asarray(x)
    if x.dtype == np.int16:
        y = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        y = x.astype(np.float32) / 2147483648.0
    elif x.dtype == np.uint8:
        y = (x.astype(np.float32) - 128.0) / 128.0
    else:
        y = x.astype(np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1)
    return y


def to_int16(x: np.ndarray) -> np.ndarray:
    return (np.clip(np.asarray(x, np.float64), -1.0, 32767 / 32768) * 32768.0).round().astype(np.int16)


def _info_chunk(info: dict[str, str]) -> bytes:
    body = b"INFO"
    for key, value in info.items():
        if len(key) != 4:
            raise ValueError(f"INFO keys have 4 characters: {key!r}")
        data = str(value).encode("utf-8") + b"\0"
        if len(data) % 2:
            data += b"\0"
        body += key.encode("ascii") + struct.pack("<I", len(data)) + data
    return b"LIST" + struct.pack("<I", len(body)) + body


def wav_bytes(x: np.ndarray, sr: int, info: dict[str, str] | None = None) -> bytes:
    """Mono 16-bit PCM WAV; `info` becomes a LIST/INFO chunk (ICMT, INAM, ISFT, ...)."""
    pcm = to_int16(to_float(x)).tobytes()
    fmt = struct.pack("<HHIIHH", 1, 1, int(sr), int(sr) * 2, 2, 16)
    chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt
    if info:
        chunks += _info_chunk(info)
    chunks += b"data" + struct.pack("<I", len(pcm)) + pcm
    if len(pcm) % 2:
        chunks += b"\0"
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


def write_wav(path: str | Path, x: np.ndarray, sr: int, info: dict[str, str] | None = None) -> Path:
    """Write atomically (a .part file, then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(wav_bytes(x, sr, info))
    tmp.replace(path)
    return path


def ai_info(title: str, extra: str = "") -> dict[str, str]:
    """The INFO tags every generated file carries."""
    return {"INAM": f"[AI-GENERATED] {title}"[:200], "ICMT": (AI_LABEL + (" " + extra if extra else ""))[:500],
            "ISFT": SOFTWARE, "IGNR": "Speech (synthetic)"}


def _chunks(blob: bytes) -> Iterable[tuple[bytes, bytes]]:
    if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    i = 12
    while i + 8 <= len(blob):
        cid, n = blob[i:i + 4], struct.unpack("<I", blob[i + 4:i + 8])[0]
        yield cid, blob[i + 8:i + 8 + n]
        i += 8 + n + (n % 2)


def read_wav(path: str | Path | bytes) -> tuple[np.ndarray, int]:
    """(float32 mono, sample rate) for 8/16/32-bit PCM or 32-bit float WAV."""
    blob = path if isinstance(path, bytes) else Path(path).read_bytes()
    fmt = data = None
    for cid, body in _chunks(blob):
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            data = body
    if fmt is None or data is None:
        raise ValueError("WAV without fmt or data chunk")
    tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == 0xFFFE and len(fmt) >= 26:                     # WAVE_FORMAT_EXTENSIBLE
        tag = struct.unpack("<H", fmt[24:26])[0]
    if tag == 3 and bits == 32:
        x = np.frombuffer(data, "<f4")
    elif tag == 1 and bits in (8, 16, 32):
        x = np.frombuffer(data, {8: np.uint8, 16: "<i2", 32: "<i4"}[bits])
        x = x.astype({8: np.uint8, 16: np.int16, 32: np.int32}[bits])
    else:
        raise ValueError(f"unsupported WAV format tag {tag}, {bits} bits")
    n = len(x) // ch * ch
    x = x[:n].reshape(-1, ch) if ch > 1 else x[:n]
    return to_float(x), int(sr)


def read_info(path: str | Path | bytes) -> dict[str, str]:
    """The LIST/INFO tags of a WAV file ({} when there are none)."""
    blob = path if isinstance(path, bytes) else Path(path).read_bytes()
    out: dict[str, str] = {}
    for cid, body in _chunks(blob):
        if cid == b"LIST" and body[:4] == b"INFO":
            j = 4
            while j + 8 <= len(body):
                k, n = body[j:j + 4].decode("ascii", "replace"), struct.unpack("<I", body[j + 4:j + 8])[0]
                out[k] = body[j + 8:j + 8 + n].rstrip(b"\0").decode("utf-8", "replace")
                j += 8 + n + (n % 2)
    return out


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Polyphase resampling (Kaiser-windowed FIR)."""
    if int(sr_in) == int(sr_out):
        return np.asarray(x, np.float32)
    g = np.gcd(int(sr_in), int(sr_out))
    return signal.resample_poly(np.asarray(x, np.float64), int(sr_out) // g, int(sr_in) // g,
                                window=("kaiser", 8.0)).astype(np.float32)


# --------------------------------------------------------------------------- frames and quality


def frame_power(x: np.ndarray, sr: int, frame_s: float = 0.025, hop_s: float = 0.010) -> np.ndarray:
    """Mean square per frame (frames start every hop_s; the last partial frame is dropped)."""
    x = np.asarray(x, np.float64)
    n, h = max(1, round(frame_s * sr)), max(1, round(hop_s * sr))
    if len(x) < n:
        return np.array([float(np.mean(x ** 2))]) if len(x) else np.zeros(0)
    c = np.concatenate([[0.0], np.cumsum(x ** 2)])
    starts = np.arange(0, len(x) - n + 1, h)
    return (c[starts + n] - c[starts]) / n


def db(p: np.ndarray | float, floor: float = 1e-12) -> np.ndarray | float:
    return 10.0 * np.log10(np.maximum(p, floor))


def activity(power: np.ndarray, rel_db: float = 12.0, abs_db: float = -55.0) -> tuple[np.ndarray, float]:
    """Frames counted as speech: power above the noise floor (10th percentile) by rel_db and
    above abs_db dBFS. Returns (mask, noise floor in dBFS)."""
    if not len(power):
        return np.zeros(0, bool), float("nan")
    pdb = db(power)
    floor = float(np.percentile(pdb, 10))
    return (pdb > floor + rel_db) & (pdb > abs_db), floor


def longest_run(mask: np.ndarray) -> int:
    if not len(mask) or not mask.any():
        return 0
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max())


def word_mask(words: Sequence[tuple[float, float]], n: int, hop_s: float = 0.010, t0: float = 0.0) -> np.ndarray:
    """Frames (hop_s grid starting at t0) covered by any word."""
    m = np.zeros(n, bool)
    for a, b in words:
        i, j = int(max(0, (a - t0) / hop_s)), int(min(n, np.ceil((b - t0) / hop_s)))
        if j > i:
            m[i:j] = True
    return m


def alignment(power: np.ndarray, words: Sequence[tuple[float, float]], hop_s: float = 0.010,
              max_lag_s: float = 0.6) -> dict:
    """How well the clip's energy follows the transcript's word times (both relative to the clip
    start). Correlation of frame energy (dB, standardised) with the word mask at lags in
    +-max_lag_s; a positive lag means the audio runs late against the words."""
    out = {"align_r0": float("nan"), "align_rmax": float("nan"), "align_lag_s": float("nan")}
    if not len(power) or not len(words):
        return out
    e = np.asarray(db(power), np.float64)
    e = (e - e.mean()) / (e.std() + 1e-9)
    w = word_mask(words, len(e), hop_s).astype(np.float64)
    if w.std() == 0:
        return out
    w = (w - w.mean()) / w.std()
    L = int(round(max_lag_s / hop_s))
    lags = np.arange(-L, L + 1)
    r = np.empty(len(lags))
    for k, lag in enumerate(lags):
        if lag >= 0:
            a, b = e[lag:], w[:len(e) - lag]
        else:
            a, b = e[:lag], w[-lag:]
        r[k] = float(np.mean(a * b)) if len(a) > 10 else np.nan
    k0 = int(np.nanargmax(r))
    out.update(align_r0=round(float(r[L]), 4), align_rmax=round(float(r[k0]), 4),
               align_lag_s=round(float(lags[k0] * hop_s), 3))
    return out


def rolloff_hz(x: np.ndarray, sr: int, share: float = 0.99) -> float:
    """Frequency below which `share` of the power sits (Welch spectrum)."""
    if len(x) < 512:
        return float("nan")
    f, p = signal.welch(np.asarray(x, np.float64), sr, nperseg=2048 if len(x) >= 2048 else 512)
    c = np.cumsum(p)
    return float(f[np.searchsorted(c, share * c[-1])])


def band_share(x: np.ndarray, sr: int, above_hz: float) -> float:
    if len(x) < 512:
        return float("nan")
    f, p = signal.welch(np.asarray(x, np.float64), sr, nperseg=2048 if len(x) >= 2048 else 512)
    return float(p[f >= above_hz].sum() / max(p.sum(), 1e-20))


def edge_db(x: np.ndarray, sr: int, frame_s: float = 0.02) -> tuple[float, float]:
    """Level (dBFS) of the first and the last frame_s of a clip."""
    n = max(1, int(frame_s * sr))
    x = np.asarray(x, np.float64)
    return float(db(np.mean(x[:n] ** 2))), float(db(np.mean(x[-n:] ** 2)))


def quality(x: np.ndarray, sr: int, words: Sequence[tuple[float, float]] | None = None,
            gate_dbfs: float = -65.0) -> dict:
    """Quality numbers for one clip (float mono). `words` = (start, end) of the transcript's
    words relative to the clip start, for the alignment check.

    snr_db       10 log10(mean power of the loudest half of 25 ms frames / mean power of the
                 quietest 10%): the estimate from the quietest frames. Forum's audio is noise
                 gated (pauses are near digital silence), so this is often 45-60 dB.
    snr_open_db  the same, with the quietest 10% taken only among frames above gate_dbfs (where
                 the gate is open): closer to the noise that is heard under speech.
    gate_share   share of frames below gate_dbfs
    active_share frames above the noise floor + 12 dB
    sec_active   share of 1 s windows with at least 20% active frames (speech continues)
    max_gap_s    longest run without an active frame
    edge_rel_db  the louder of the first and last 20 ms, relative to the speech level
                 (a cut inside a word shows up as a loud edge)
    """
    x = np.asarray(x, np.float64)
    p = frame_power(x, sr)
    act, floor = activity(p)
    order = np.sort(p)
    n = len(order)
    noise = float(order[: max(1, n // 10)].mean()) if n else 0.0
    loud = float(order[n // 2:].mean()) if n else 0.0
    opened = order[db(order) >= gate_dbfs]
    noise_open = float(opened[: max(1, len(opened) // 10)].mean()) if len(opened) else noise
    hop = 0.010
    per_s = int(round(1.0 / hop))
    nwin = max(1, len(act) // per_s)
    sec = [act[i * per_s:(i + 1) * per_s].mean() >= 0.2 for i in range(nwin)] if len(act) else [False]
    peak = float(np.abs(x).max()) if len(x) else 0.0
    out = {
        "dur_s": round(len(x) / sr, 3),
        "rms_dbfs": round(float(db(np.mean(x ** 2))) if len(x) else float("nan"), 2),
        "active_dbfs": round(float(db(p[act].mean())) if act.any() else float("nan"), 2),
        "peak_dbfs": round(float(db(peak ** 2)), 2),
        "clip_share": round(float(np.mean(np.abs(x) >= 0.999)) if len(x) else 0.0, 6),
        "noise_dbfs": round(float(db(noise)), 2),
        "snr_db": round(float(db(loud) - db(noise)), 2),
        "snr_open_db": round(float(db(loud) - db(noise_open)), 2),
        "gate_share": round(float(np.mean(db(p) < gate_dbfs)) if n else 0.0, 4),
        "active_share": round(float(act.mean()) if len(act) else 0.0, 4),
        "sec_active": round(float(np.mean(sec)), 4),
        "max_gap_s": round(longest_run(~act) * hop, 3),
        "rolloff99_hz": round(rolloff_hz(x, sr), 0),
        "hf_share_12k": round(band_share(x, sr, 12000.0), 6) if sr > 24000 else float("nan"),
    }
    e0, e1 = edge_db(x, sr) if len(x) else (float("nan"), float("nan"))
    out["edge_rel_db"] = round(max(e0, e1) - out["active_dbfs"], 2) if act.any() else float("nan")
    if words is not None:
        out.update(alignment(p, words, hop))
    return out


# --------------------------------------------------------------------------- voicing (whisper / breathiness)


def voicing(x: np.ndarray, sr: int, frame_s: float = 0.04, hop_s: float = 0.01, fmin: float = 70.0,
            fmax: float = 400.0, voiced_r: float = 0.45) -> dict:
    """How voiced a clip is, on 16 kHz audio. Among active frames (energy above the noise floor +
    12 dB): the share that are voiced (window-corrected normalised autocorrelation peak in the
    fmin..fmax pitch range >= voiced_r, after Boersma 1993), the median harmonics-to-noise ratio
    of voiced frames (10 log10 r / (1 - r)), and the median spectral flatness of active frames
    (50-4000 Hz; 1 = noise-like). Whispered or breathy speech has a low voiced share and HNR and
    a high flatness."""
    y = resample(np.asarray(x, np.float32), sr, 16000).astype(np.float64)
    sr = 16000
    n, h = int(frame_s * sr), int(hop_s * sr)
    if len(y) < n * 2:
        return {"voiced_share": float("nan"), "hnr_db": float("nan"), "flatness": float("nan"),
                "active_dbfs": float("nan")}
    idx = np.arange(0, len(y) - n + 1, h)[:, None] + np.arange(n)[None, :]
    frames = y[idx]
    power = np.mean(frames ** 2, 1)
    act, _ = activity(power)
    if act.sum() < 5:
        return {"voiced_share": 0.0, "hnr_db": float("nan"), "flatness": float("nan"),
                "active_dbfs": round(float(db(power.max())), 2)}
    win = np.hanning(n)
    f = (frames[act] - frames[act].mean(1, keepdims=True)) * win
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(f, nfft, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, nfft, axis=1)[:, :n]
    acw = np.fft.irfft(np.abs(np.fft.rfft(win, nfft)) ** 2, nfft)[:n]
    lo, hi = int(sr / fmax), min(int(sr / fmin), n - 1)
    r = (ac[:, lo:hi] / np.maximum(ac[:, :1], 1e-12)) / (acw[lo:hi] / acw[0])
    rmax = np.clip(r.max(1), 0.0, 0.999)
    voiced = rmax >= voiced_r
    fr = np.fft.rfftfreq(nfft, 1 / sr)
    band = (fr >= 50) & (fr <= 4000)
    ps = np.abs(spec[:, band]) ** 2 + 1e-12
    flat = np.exp(np.mean(np.log(ps), 1)) / np.mean(ps, 1)
    hnr = 10 * np.log10(rmax[voiced] / (1 - rmax[voiced])) if voiced.any() else np.array([np.nan])
    # runs of active but unvoiced frames, on the clip's own time line (an inactive frame ends a run):
    # an unvoiced consonant lasts 50-150 ms; a whispered word 300 ms or more
    uv = np.zeros(len(act), bool)
    uv[np.flatnonzero(act)[~voiced]] = True
    d = np.diff(np.r_[0, uv.astype(np.int8), 0])
    runs = (np.flatnonzero(d == -1) - np.flatnonzero(d == 1)) * hop_s
    long_runs = runs[runs >= 0.2]
    head = voiced[: int(2.0 / hop_s)]                  # the first 2 s of active speech ("Hey man, ...")
    return {"voiced_share": round(float(voiced.mean()), 4),
            "hnr_db": round(float(np.median(hnr)), 2) if voiced.any() else float("nan"),
            "flatness": round(float(np.median(flat)), 4), "active_dbfs": round(float(db(power[act].mean())), 2),
            "unvoiced_run_max_s": round(float(runs.max()) if len(runs) else 0.0, 3),
            "whisper_share": round(float(long_runs.sum() / (act.sum() * hop_s)), 4),
            "voiced_share_head": round(float(head.mean()) if len(head) else float("nan"), 4)}


# --------------------------------------------------------------------------- MFCC (model-free voice descriptor)


def mel_filterbank(sr: int, n_fft: int, n_mels: int = 40, fmin: float = 60.0, fmax: float | None = None) -> np.ndarray:
    fmax = fmax or sr / 2

    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)

    def mel2hz(m):
        return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)

    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / (c - lo + 1e-9), (hi - bins) / (hi - c + 1e-9)), 0, None)
    return fb


def mfcc(x: np.ndarray, sr: int, n_mfcc: int = 20, n_mels: int = 40, frame_s: float = 0.025,
         hop_s: float = 0.010, fmax: float = 8000.0) -> np.ndarray:
    """(frames, n_mfcc) MFCCs, c0 included, Hamming window, log mel power, DCT-II."""
    from scipy.fft import dct

    x = np.asarray(x, np.float64)
    n, h = round(frame_s * sr), round(hop_s * sr)
    if len(x) < n:
        return np.zeros((0, n_mfcc))
    n_fft = 1 << int(np.ceil(np.log2(n)))
    idx = np.arange(0, len(x) - n + 1, h)[:, None] + np.arange(n)[None, :]
    frames = x[idx] * np.hamming(n)[None, :]
    spec = np.abs(np.fft.rfft(frames, n_fft, axis=1)) ** 2
    fb = mel_filterbank(sr, n_fft, n_mels, fmax=min(fmax, sr / 2))
    logmel = np.log(spec @ fb.T + 1e-10)
    return dct(logmel, type=2, axis=1, norm="ortho")[:, :n_mfcc]


def mfcc_stats(x: np.ndarray, sr: int, n_mfcc: int = 20) -> np.ndarray:
    """Mean and standard deviation of c1..c(n-1) over active frames: a 2(n-1) vector."""
    m = mfcc(x, sr, n_mfcc)
    if not len(m):
        return np.full(2 * (n_mfcc - 1), np.nan)
    act, _ = activity(frame_power(x, sr))
    k = min(len(act), len(m))
    sel = m[:k][act[:k]] if act[:k].sum() >= 20 else m
    return np.r_[sel[:, 1:].mean(0), sel[:, 1:].std(0)]


def window_stats(x: np.ndarray, sr: int, win_s: float = 3.0, n_mfcc: int = 20) -> np.ndarray:
    """mfcc_stats of consecutive win_s windows (the last one may be up to 1.5x as long)."""
    n = int(win_s * sr)
    k = max(1, len(x) // n)
    edges = [i * n for i in range(k)] + [len(x)]
    return np.stack([mfcc_stats(x[a:b], sr, n_mfcc) for a, b in zip(edges[:-1], edges[1:], strict=True)])


# --------------------------------------------------------------------------- loudness (ITU-R BS.1770-4)


# ITU-R BS.1770-4, Table 1 and 2: the K-weighting biquads at 48 kHz (other rates are resampled to
# 48 kHz first, so the filter is exactly the standard's)
_K_SHELF = (np.array([1.53512485958697, -2.69169618940638, 1.19839281085285]),
            np.array([1.0, -1.69065929318241, 0.73248077421585]))
_K_HIGHPASS = (np.array([1.0, -2.0, 1.0]), np.array([1.0, -1.99004745483398, 0.99007225036621]))


def loudness_lufs(x: np.ndarray, sr: int) -> float:
    """Integrated loudness (LUFS) of a mono signal: K-weighting, 400 ms blocks with 75% overlap,
    absolute gate -70 LUFS, relative gate -10 LU. -inf for silence."""
    y = np.asarray(x, np.float64)
    if int(sr) != 48000:
        y = signal.resample_poly(y, 48000 // np.gcd(int(sr), 48000), int(sr) // np.gcd(int(sr), 48000))
        sr = 48000
    for b, a in (_K_SHELF, _K_HIGHPASS):
        y = signal.lfilter(b, a, y)
    n, h = int(0.4 * sr), int(0.1 * sr)
    if len(y) < n:
        z = np.array([np.mean(y ** 2)]) if len(y) else np.zeros(0)
    else:
        c = np.concatenate([[0.0], np.cumsum(y ** 2)])
        s = np.arange(0, len(y) - n + 1, h)
        z = (c[s + n] - c[s]) / n
    if not len(z):
        return float("-inf")
    lk = -0.691 + 10 * np.log10(np.maximum(z, 1e-20))
    z = z[lk > -70.0]
    if not len(z):
        return float("-inf")
    rel = -0.691 + 10 * np.log10(z.mean()) - 10.0
    z = z[-0.691 + 10 * np.log10(np.maximum(z, 1e-20)) > rel]
    return float(-0.691 + 10 * np.log10(z.mean())) if len(z) else float("-inf")


def normalise_loudness(x: np.ndarray, sr: int, target_lufs: float = -20.0, peak_dbfs: float = -1.0) -> tuple[np.ndarray, float]:
    """Scale to target_lufs, then down if the sample peak would pass peak_dbfs. Returns
    (signal, gain in dB)."""
    x = np.asarray(x, np.float32)
    lu = loudness_lufs(x, sr)
    if not np.isfinite(lu):
        return x, 0.0
    gain_db = target_lufs - lu
    peak = float(np.abs(x).max()) if len(x) else 0.0
    if peak > 0:
        gain_db = min(gain_db, peak_dbfs - 20 * np.log10(peak))
    return (x * 10 ** (gain_db / 20)).astype(np.float32), float(gain_db)


# --------------------------------------------------------------------------- marker and combiner


def fade(x: np.ndarray, sr: int, ms: float = 10.0) -> np.ndarray:
    x = np.array(x, np.float32, copy=True)
    n = min(len(x) // 2, int(sr * ms / 1000))
    if n > 0:
        r = np.linspace(0, 1, n, dtype=np.float32)
        x[:n] *= r
        x[-n:] *= r[::-1]
    return x


def tone_marker(sr: int, freqs: Sequence[float] = (880.0, 1320.0), beep_s: float = 0.18,
                gap_s: float = 0.08, level_dbfs: float = -18.0) -> np.ndarray:
    """Two short sine beeps: the audible "this is AI-generated" marker at the start of a track."""
    t = np.arange(int(beep_s * sr)) / sr
    amp = 10 ** (level_dbfs / 20)
    parts = []
    for i, f in enumerate(freqs):
        parts.append(fade(amp * np.sin(2 * np.pi * f * t), sr, 15))
        if i < len(freqs) - 1:
            parts.append(np.zeros(int(gap_s * sr), np.float32))
    return np.concatenate(parts).astype(np.float32)


def combine(lines: Sequence[np.ndarray], sr: int, gap_s: float = 0.6, marker: np.ndarray | None = None,
            after_marker_s: float = 0.5, lead_s: float = 0.2, tail_s: float = 0.4) -> tuple[np.ndarray, list[dict]]:
    """Concatenate lines in the given order with `gap_s` of silence between them, after an
    optional marker. Returns the track and, per line, its start and end in the track (s)."""
    z = lambda s: np.zeros(int(round(s * sr)), np.float32)  # noqa: E731
    parts: list[np.ndarray] = [z(lead_s)]
    if marker is not None and len(marker):
        parts += [np.asarray(marker, np.float32), z(after_marker_s)]
    spans = []
    pos = sum(len(p) for p in parts)
    for i, x in enumerate(lines):
        if i:
            parts.append(z(gap_s))
            pos += int(round(gap_s * sr))
        x = fade(x, sr, 8)
        spans.append({"line": i, "start_s": round(pos / sr, 3), "end_s": round((pos + len(x)) / sr, 3)})
        parts.append(x)
        pos += len(x)
    parts.append(z(tail_s))
    return np.concatenate(parts).astype(np.float32), spans


# --------------------------------------------------------------------------- word error rate

_PUNCT = re.compile(r"[^\w\s']+")
_WS = re.compile(r"\s+")


def normalise_text(s: str) -> str:
    """Lower case, no punctuation (apostrophes inside words kept), single spaces."""
    s = str(s).lower().replace("’", "'").replace("-", " ")
    s = _PUNCT.sub(" ", s)
    s = re.sub(r"(^|\s)'+|'+(\s|$)", " ", s)
    return _WS.sub(" ", s).strip()


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> tuple[int, int, int, int]:
    """(distance, substitutions, deletions, insertions) between two word lists."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, s, de, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            s += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            de, i = de + 1, i - 1
        else:
            ins, j = ins + 1, j - 1
    return int(d[n, m]), int(s), int(de), int(ins)


def wer(ref: str, hyp: str, normaliser=normalise_text) -> dict:
    r, h = normaliser(ref).split(), normaliser(hyp).split()
    dist, s, de, ins = edit_distance(r, h)
    return {"wer": round(dist / max(1, len(r)), 4), "n_ref": len(r), "sub": s, "del": de, "ins": ins}


def corpus_wer(pairs: Iterable[tuple[str, str]], normaliser=normalise_text) -> float:
    tot = err = 0
    for ref, hyp in pairs:
        r, h = normaliser(ref).split(), normaliser(hyp).split()
        err += edit_distance(r, h)[0]
        tot += len(r)
    return round(err / max(1, tot), 4)
