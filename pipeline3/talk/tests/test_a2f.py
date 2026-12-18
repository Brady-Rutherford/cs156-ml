"""The audio-to-face pieces on invented data: a planted audio -> mouth relation is recovered by
the ridge and the conv net and lost when the audio is shifted; the mouth subspace finds a
planted direction; windows and energies behave."""

import numpy as np

from synth import envelope_audio
from talk import a2f as A
from talk.replay import corr


def _dataset(n_bursts: int, seed: int, lag_s: float = 0.0, shift_s: float = 0.0):
    """Bursts of 2 s audio; a 'mouth' coordinate equal to the loudness envelope at the frame
    time minus lag_s; windows taken at the frame time plus shift_s."""
    rng = np.random.default_rng(seed)
    W, Y = [], []
    for _ in range(n_bursts):
        x, env = envelope_audio(2.0, rng)
        mel = A.logmel(x, 16000)
        tau = 1.0 + (np.arange(29) - 14) / 24.0            # frames of t +- 0.6 s, as the bursts
        w, ok = A.window(mel, tau + shift_s)
        y = env(tau - lag_s)
        W.append(w[ok])
        Y.append(y[ok])
    return np.concatenate(W), np.concatenate(Y)[:, None].astype(np.float32)


def _norm(Wtr, *others):
    mu, sd = Wtr.mean((0, 2)), Wtr.std((0, 2)) + 1e-3
    return [((w - mu[None, :, None]) / sd[None, :, None]).astype(np.float32) for w in (Wtr,) + others]


def test_window_geometry():
    mel = np.zeros((200, 40), np.float32)                   # 2 s at 10 ms
    w, ok = A.window(mel, np.array([0.0, 0.25, 1.0, 1.95]))
    assert w.shape == (4, 40, 2 * A.CTX + 1)
    assert ok.tolist() == [False, True, True, False]


def test_ridge_recovers_planted_relation_and_loses_it_when_shifted():
    Wtr, Ytr = _dataset(40, 0)
    Wva, Yva = _dataset(15, 1)
    Wte, Yte = _dataset(15, 2)
    Wsh, Ysh = _dataset(15, 2, shift_s=0.3)
    ntr, nva, nte, nsh = _norm(Wtr, Wva, Wte, Wsh)
    (W, c), lam, _ = A.fit_ridge(A.pool(ntr), Ytr, A.pool(nva), Yva)
    r_aligned = corr((A.pool(nte) @ W + c).ravel(), Yte.ravel())
    r_shifted = corr((A.pool(nsh) @ W + c).ravel(), Ysh.ravel())
    assert r_aligned > 0.8, r_aligned
    assert r_shifted < r_aligned - 0.4, (r_aligned, r_shifted)


def test_conv_net_recovers_planted_relation_with_a_lag():
    Wtr, Ytr = _dataset(40, 3, lag_s=0.1)
    Wva, Yva = _dataset(12, 4, lag_s=0.1)
    Wte, Yte = _dataset(12, 5, lag_s=0.1)
    Wsh, Ysh = _dataset(12, 5, lag_s=0.1, shift_s=0.3)
    ntr, nva, nte, nsh = _norm(Wtr, Wva, Wte, Wsh)
    sd = Ytr.std()
    net, hist = A.fit_net(ntr, Ytr / sd, nva, Yva / sd, 1, epochs=12, verbose=False)
    import torch
    with torch.no_grad():
        p_al = net(torch.from_numpy(nte)).numpy().ravel()
        p_sh = net(torch.from_numpy(nsh)).numpy().ravel()
    r_al, r_sh = corr(p_al, Yte.ravel()), corr(p_sh, Ysh.ravel())
    assert r_al > 0.7, r_al
    assert r_sh < r_al - 0.3, (r_al, r_sh)
    assert len(hist) == 12


def test_mouth_subspace_finds_planted_direction():
    rng = np.random.default_rng(0)
    k, n_b, T = 16, 60, 29
    v = rng.normal(size=k)
    v /= np.linalg.norm(v)
    z, burst, spk = [], [], []
    for b in range(n_b):
        base = rng.normal(size=k) * 3                       # identity / pose: constant in a burst
        noise = rng.normal(size=(T, k)) * 0.3               # jitter, blinks: everywhere
        speaking = b % 2 == 0
        mouth = (rng.normal(size=(T, 1)) * 2.0 * v) if speaking else 0.0
        z.append(base + noise + mouth)
        burst += [b] * T
        spk += [speaking] * T
    Q, ratios = A.mouth_subspace(np.concatenate(z), np.array(burst), np.array(spk), r=3)
    assert Q.shape == (k, 3)
    assert np.allclose(Q.T @ Q, np.eye(3), atol=1e-4)
    assert abs(float(Q[:, 0] @ v)) > 0.95
    assert ratios[0] > 10 * ratios[1]


def test_local_energy_follows_motion():
    y = np.zeros((40, 2), np.float32)
    y[25:, 0] = 3.0
    e = A.local_energy(y, np.zeros(40, int), half=3)
    assert e[:20].max() < e[30:].min()
