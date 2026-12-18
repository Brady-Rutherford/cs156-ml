"""Clever baselines and the cross-person test for the face models (48 px strip faces and 96 px stage faces, held-out classes)."""
import io, json, numpy as np, cv2, time
from PIL import Image
rng = np.random.default_rng(0); out = {}
def psnr(a, b): return float(10 * np.log10(1.0 / np.mean((a - b) ** 2)))       # pooled MSE, as in the recon tables
def fit(X):
    mu = X.mean(0); C = np.zeros((X.shape[1],) * 2, np.float32)
    for i in range(0, len(X), 2048):
        Z = X[i:i + 2048] - mu; C += Z.T @ Z
    w, V = np.linalg.eigh(C / len(X)); return mu, V[:, ::-1]
def rec(X, m, k):
    mu, V = m; U = V[:, :k]; return np.clip((X - mu) @ U @ U.T + mu, 0, 1)
z = np.load("private/faces/ae_data/faces48.npz", allow_pickle=True)
im, who, sp = z["images"], np.array(["brady","watson"])[z["person"]], np.array(["train","val","test"])[z["split"]]; print(sorted(set(sp)), sorted(set(who)))
F = lambda ix: im[ix].reshape(len(ix), -1).astype(np.float32) / 255
tr = {p: np.flatnonzero((sp == "train") & (who == p)) for p in ("brady", "watson")}; te = {p: np.flatnonzero((sp == "test") & (who == p)) for p in ("brady", "watson")}
n = min(len(v) for v in tr.values()); tr = {p: rng.permutation(v)[:n] for p, v in tr.items()}                # same number of training faces each
M = {p: fit(F(tr[p])) for p in tr}; T = {p: F(te[p]) for p in te}; out["n_train_each"] = int(n); out["n_test"] = {p: len(te[p]) for p in te}
out["cross48"] = {f"k{k}": {m: {p: psnr(rec(T[p], M[m], k), T[p]) for p in T} for m in M} for k in (16, 32, 64, 128)}
acc = {}
for k in (16, 32, 64, 128):
    e = {p: {m: ((rec(T[p], M[m], k) - T[p]) ** 2).mean(1) for m in M} for p in T}
    s = np.concatenate([e["brady"]["watson"] - e["brady"]["brady"], e["watson"]["watson"] - e["watson"]["brady"]]); y = np.r_[np.ones(len(te["brady"])), np.zeros(len(te["watson"]))]
    from sklearn.metrics import roc_auc_score
    acc[f"k{k}"] = {"auc": float(roc_auc_score(y, s)), "accuracy": float(((s > 0) == (y == 1)).mean())}
out["whose_face48"] = acc
out["mean_face48"] = {"own": {p: psnr(np.broadcast_to(M[p][0], T[p].shape), T[p]) for p in T}}
allT = np.concatenate([T["brady"], T["watson"]]); mu_all = (M["brady"][0] + M["watson"][0]) / 2; out["mean_face48"]["both"] = psnr(np.broadcast_to(mu_all, allT.shape), allT)
print(json.dumps(out, indent=0)[:1500]); del M, T, allT, im, z
# ---- 96 px stage faces: what else could 512 numbers do?
z = np.load("private/faces/ae_data/stage96.npz", allow_pickle=True); im, who, sp, cl = z["images"], np.array(["brady","watson"])[z["person"]], np.array(["train","val","test"])[z["split"]], z["class_id"]
te = np.flatnonzero(sp == "test"); tr = np.flatnonzero(sp == "train"); te = np.sort(rng.permutation(te)[:1500]); X = im[te].astype(np.float32) / 255
mean = np.zeros(im.shape[1:], np.float64)
for i in range(0, len(tr), 1000): mean += im[tr[i:i + 1000]].astype(np.float64).sum(0)
mean = (mean / len(tr) / 255).astype(np.float32); b = {"mean_face": psnr(np.broadcast_to(mean, X.shape), X)}
def thumb(x, s): return np.clip(cv2.resize(cv2.resize(x, (s, s), interpolation=cv2.INTER_AREA), (96, 96), interpolation=cv2.INTER_CUBIC), 0, 1)
for s, k in ((3, 27), (5, 75), (7, 147), (9, 243), (13, 507)): b[f"thumbnail_{k}_numbers"] = psnr(np.stack([thumb(x, s) for x in X]), X)
small = lambda ix: np.stack([cv2.resize(im[i], (24, 24), interpolation=cv2.INTER_AREA) for i in ix]).reshape(len(ix), -1).astype(np.float32) / 255     # nearest training picture
A, B = small(te), small(tr); nn = np.concatenate([((B ** 2).sum(1)[None] - 2 * A[i:i + 200] @ B.T).argmin(1) for i in range(0, len(A), 200)])
b["nearest_training_photo"] = psnr(im[tr[nn]].astype(np.float32) / 255, X)
def jpeg(x, target):
    best = None
    for q in range(1, 60):
        f = io.BytesIO(); Image.fromarray(x).save(f, "JPEG", quality=q, optimize=True, subsampling=2)
        if f.tell() > target and best is not None: break
        best = (f.tell(), np.asarray(Image.open(io.BytesIO(f.getvalue())).convert("RGB")))
        if f.tell() > target: break
    return best
J = [jpeg(im[i], 1024) for i in te[:400]]; b["jpeg_about_1kB"] = psnr(np.stack([j[1] for j in J]).astype(np.float32) / 255, X[:400]); b["jpeg_mean_bytes"] = float(np.mean([j[0] for j in J]))
out["base96"] = b; out["n_test96"] = len(te); json.dump(out, open("private/faces/ae_out/cross_person.json", "w"), indent=1); print(json.dumps(b, indent=0))
