# Face autoencoders (Final Pipeline, stage E)

**Question:** how much of a face does a k-number code keep, and what do layers, convolutions,
noise and a probabilistic code add to plain PCA? Then the new technique: one encoder shared by
two people and one decoder per person, so a frame of one person can be redrawn as the other
with the same pose and expression.

This is the course's Sessions 16-18 (PCA on images; filters and convolutions; undercomplete,
deep and denoising autoencoders; "a linear autoencoder collapses to PCA") run on one data set,
one split and the same latent sizes k in {8, 16, 32, 64, 128}.

```
crop index + JPEG tiles ─> dataset.py ─> faces48.npz ─> train.py ─> runs/<model>_k<k>/ ─> evaluate.py ─> tables, figures
 (faces/extract_crops.py)   crop rule,     uint8,          PCA, linear, dense,                  MSE/PSNR/SSIM vs k, PCA = linear AE,
                            filters,       39,118 images   conv, DAE, VAE,                      denoising, swap checks, speaking probe
                            split, cap                     two-decoder
```

Everything that holds a face (the cache, the runs, the figures) lives under
`pipeline3/private/faces/` and is git-ignored. This folder holds code, tests on invented images
and aggregate numbers only.

## The data

The strip tiles of the two people ("brady", "watson") from 29 class recordings: 47,690 and
60,603 crops, one every 2 s, colour JPEG at native size (tiles 80-173 px wide). The detector's
face box is small: median 21 and 25 px wide.

### Input size: 48 x 48

The crop is a square around the face (below). Its native side is 24 / 36 / 57 px (10th, 50th,
90th percentile) for one person and 28 / 48 / 60 px for the other. To see what detail the
compressed video really holds, crops were shrunk to T px and scaled back (median PSNR against
the original):

| native side | T = 16 | T = 24 | T = 32 | T = 40 | T = 48 |
|---|---|---|---|---|---|
| 30-42 px | 26.1 dB | 29.3 | 33.6 | lossless | lossless |
| 42-56 px | 25.7 | 28.8 | 31.5 | 34.1 | 42.3 |
| 56 px and more | 24.4 | 27.1 | 29.4 | 31.6 | 33.6 |

At 32 px half the crops would lose detail (29-32 dB, close to what the models themselves reach).
At 48 px no crop loses more than the models can reproduce (33.6 dB for the largest quarter,
nothing for the smaller half). At 64 px about 90% of crops would only be upsampled: 1.8x the
pixels and compute, no new information, and a PCA covariance (12,288^2) too large for the Mac.

### The crop rule and what it keeps out

| Rule | Why | Numbers |
|---|---|---|
| Square, side = 1.3 x face-box height, centre raised by 0.1 x height; resized to 48 x 48 | Face, a little hair, little background; the face box lands at the same place in every image (x 0.20-0.80, y 0.19-0.96 of the crop) | |
| Name label never in the picture: the face box must end above the label band (5% tolerance); rows reaching into the band are filled with copies of the last clean row | The label is drawn over the chin of one of the two people in about half of his frames | label band is 19-20 px at every tile size; its start is taken as min(measured, height - 20), because the measured start caught only the descender of the text in 17% of one person's tiles |
| Speaking ring never in the picture: stay 6 px inside the tile, for every crop | The ring is 5 px wide at every tile size. Applied whether or not the ring is on, so the fill pattern cannot reveal who is speaking (the speaking probe would read it) | |
| At most 10% of the crop side filled on any edge | Fill is a smear; more is dropped | |
| Icons: drop crops touching the top corners (22% x 30% of the tile) or with the raised-hand icon | Count badges, check marks and the hand icon sit there | |
| Right person: the name label must match the person's own label (template from that person's tiles in the class, NCC >= 0.8, text width within 20%) | The crop index holds some tiles of other students, filed under a person when the strip reordered | |
| Camera off (faces/camera_off.py's rules, on the tile each crop comes from): a black surround >= 0.9, a tile like the person's own camera-off tile (ncc >= 0.5: also the round reaction emojis), every tile of a class where half the person's tiles are such, and every tile in the purge record `camera_off.csv` | With the camera off, Forum shows the round profile picture on a black tile; the face detector and the name check both accept it (found 14 Dec: one person's camera was off for a whole class) | 938 tiles purged from the store before this build (866 and 72; one class dropped whole for one person); the rule keeps a fresh extraction clean |
| Overlays: drop tiles unlike the person's usual tile (colour-summary consistency < 0.2) | Reaction emojis and camera-off avatars cover the tile | |
| Quality: face score >= 0.7, face box >= 16 px high, not among the 10% blurriest faces of that person in that class | The blur measure (Laplacian variance) depends on face size, so the cut is per class | |

What each filter removed, in order (the rebuild of 14 Dec, after 9,473 other-name tiles and 938
camera-off and reaction tiles had been deleted from the store, so those rules find none left):

| | crops | camera off, reaction, class | no face | hand icon | face < 16 px | chin in label | fill > 10% | icon corner | other name | overlay | blurriest 10% | kept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| brady | 44,619 | 0 | 2,816 | 2,471 | 2,449 | 6,150 | 253 | 3,964 | 109 | 376 | 2,299 | **23,732** |
| watson | 53,263 | 0 | 1,726 | 27 | 350 | 23,203 | 903 | 4,424 | 240 | 0 | 3,521 | **18,869** |

### Split and sampling

Whole classes, stratified by tile era (11 early classes with large tiles, 18 later ones with
small tiles), seed 0: **19 train, 5 validation, 5 test classes**, both people in every
validation class. The split is drawn once and then pinned: a rebuild reads the existing
split.csv, so a purge changes rows, never which classes are held out (one test class now has
only one person: the other's camera was off all class). Each person is capped at 20,000 images,
shared equally over classes (a class with fewer gives its share to the others), evenly spaced
in time within a class. Cache: 246 MB (`np.savez_compressed`).

| images | train | validation | test | total | speaking (train / val / test) |
|---|---|---|---|---|---|
| brady | 12,970 | 3,621 | 3,409 | 20,000 | 4.4% / 4.7% / 1.3% |
| watson | 11,844 | 3,744 | 3,281 | 18,869 | 48.7% / 52.1% / 47.0% |

## The models

Images are x in [0, 1]^D, D = 3 x 48 x 48 = 6,912; mu is the mean training image. Every model is
trained on the same images and scored on the same held-out classes.

**PCA (eigenfaces), closed form.** The k directions of largest variance in the training
images; a face is its projection on them. Nothing is learned by iteration.

$$\Sigma = \tfrac1N \textstyle\sum_i (x_i-\mu)(x_i-\mu)^\top = U \Lambda U^\top, \qquad \hat x = \mu + U_k U_k^\top (x-\mu), \qquad \tfrac1N \textstyle\sum_i \lVert x_i-\hat x_i\rVert^2 = \textstyle\sum_{j>k} \lambda_j$$

**Linear autoencoder.** An encoder and a decoder with no nonlinearity, trained by gradient
descent (Adam, mini-batches) from a random start. With squared error its best solutions span
exactly PCA's top-k subspace (Baldi and Hornik 1989), though its columns need not be the
eigenvectors themselves; the check compares subspaces through principal angles.

$$z = E(x-\mu) + b_E,\quad \hat x = \mu + Dz + b_D, \qquad \cos\theta_j = \sigma_j\!\left(Q_D^\top U_k\right)$$

where $Q_D$ is an orthonormal basis of the columns of D. The small-variance directions converge
slowly: on 6,000 images, 40 epochs left a mean cos^2 of 0.55, 200 epochs reached 0.98-0.996 with
the same validation error as PCA. The default is 150 epochs on the full set.

**Deep dense autoencoder.** The same idea with hidden layers (6,912 - 512 - 256 - k and back,
GELU). Nonlinear encoders and decoders can bend the subspace into a curved surface.

$$z = f_\theta(x),\quad \hat x = g_\phi(z),\qquad \min_{\theta,\phi} \tfrac1N \textstyle\sum_i \lVert x_i - g_\phi(f_\theta(x_i))\rVert^2$$

**Convolutional autoencoder.** Four stride-2 convolution stages (48 to 3 px; 32, 64, 128, 256
channels; GroupNorm, SiLU), then a dense layer to k; the decoder mirrors it with
nearest-neighbour upsampling and convolutions, sigmoid output. The same small filter slides over
the whole image, so the model has far fewer weights than the dense one and knows that nearby
pixels belong together.

$$h^{(l+1)}_{c}[i,j] = \sigma\Big(b_c + \sum_{c'} \sum_{u,v} w_{c,c'}[u,v]\, h^{(l)}_{c'}[2i+u,\,2j+v]\Big)$$

**Denoising autoencoder.** The convolutional autoencoder trained to recover the clean image from
a corrupted one, so it must learn what faces look like rather than copy pixels. Scored on clean
and on corrupted test images (noise sd 0.1 and 0.2).

$$\min \; \mathbb E\,\lVert g(f(\tilde x)) - x\rVert^2,\qquad \tilde x = \mathrm{clip}(x + 0.1\,\varepsilon),\ \varepsilon \sim N(0, I)$$

**Variational autoencoder (extension).** The encoder gives a distribution over codes, and the
codes are pulled towards a standard normal, so any z drawn from N(0, I) decodes to a face:
sampling and smooth interpolation become possible.

$$\mathcal L = \frac{\lVert x - g(z)\rVert^2}{2\sigma_x^2} + \frac12\sum_j\left(\mu_j^2 + s_j^2 - \log s_j^2 - 1\right),\qquad z = \mu(x) + s(x)\odot\varepsilon,\ \sigma_x = 0.1$$

**The new technique: one shared encoder, two decoders (face swap).** One encoder reads both
people; decoder A is trained only on A's images and decoder B only on B's. If the encoder
describes both people in the same terms (head turn, tilt, mouth), then B's decoder applied to
the code of A's frame draws B in A's pose: $\hat x_{A\to B} = g_B(f(x_A))$.

$$\mathcal L = \sum_{p \in \{A,B\}} \mathbb E_{x \sim p}\, \frac{\sum_{\text{pixels}} w \odot \big(g_p(f(\mathrm{std}(W(Tx)))) - Tx\big)^2}{\sum w}$$

T is a random similarity transform (rotation up to 8 degrees, scale 5%, shift 4%) applied to
input and target alike; W is a smooth random warp (5 x 5 control grid, amplitude 5%) applied to
the input only; std standardises each input image per colour channel; w is 3 inside an ellipse
on the face box and 1 elsewhere.

What makes it work or fail on this data, and what was chosen:

| Issue | Choice |
|---|---|
| Nothing forces the two decoders to read the code the same way. On invented images (two identities, a planted horizontal pose), the plain model swapped identity perfectly but lost the pose: r = -0.27 at k = 8, and **r = -0.98 at k = 2**, a mirrored pose. | The face-swap recipe's **warp augmentation** (T and W above): pose kept at r = 0.69 / 0.75 / 0.99 over three seeds (0.93 / 0.99 without flips). It is the default and a test checks it. |
| A person critic on the code through gradient reversal (domain-adversarial) should make the code person-free | It hurt on the invented images (r = 0.01-0.42, worse reconstructions). Off by default (`--adv`), kept for an ablation. |
| Mirroring doubles the data but teaches each decoder a mirrored person (hair parting) | Off (`--flip 0`); no gain on the invented images. |
| The two people differ in lighting, colour balance and background, the cheapest cues for telling them apart | Each encoder input is standardised per colour channel (`--in-norm`); each decoder renders its own person's colours. |
| Backgrounds differ (room vs shelves) and take capacity from the face | Tight crop, and the face ellipse weighs 3x in the loss. The swapped background is the target person's typical one. |
| Pose and expression alignment | Crops are aligned on the face box (position and scale); head roll is not removed (no landmarks are stored). Both people mostly face the camera. |
| Tile sizes differ by class | Both people come from the same classes, so the sizes match; everything is resized to 48 px. |
| Hands on the face, glasses on one person only | Expected failure: the other decoder has never seen a hand; glasses may appear or vanish in swaps. |
| Balance | Every batch is half A, half B. |

## How the models are scored (`evaluate.py`, held-out test classes)

- **Reconstruction:** MSE per pixel, PSNR = 10 log10(1 / MSE) per image, SSIM (Gaussian window
  11, sd 1.5, per channel) for every model and k, overall and per person; `recon_vs_k.png` puts
  them against k with PCA as the reference line. Outputs are clipped to [0, 1].
- **PCA = linear AE:** principal angles between the decoder's columns and PCA's top k; mean
  cos^2; the cos^2 of every PCA direction with the AE's span (`pca_vs_linear.png`); the share of
  PCA's top-k variance in the AE's subspace; a random subspace for scale; both test errors.
- **Denoising:** PCA, conv AE and denoising AE on the same corrupted test images (sd 0.1, 0.2),
  against the noisy input itself.
- **Swap:** a grid (source, own decoder, other decoder) for each direction. Identity: logistic
  regression trained on real training-class images (face-box pixels only, and PCA-64 of the whole
  crop) judges each swap; nearest training neighbour in PCA-64 space. Pose and mouth kept:
  correlation between source and swap of YuNet landmark features (yaw, pitch, roll, mouth width)
  and of a mouth-darkness feature, with the source's own reconstruction as the ceiling and
  shuffled pairs as the null. How much of the person the shared code carries: AUC of a person
  probe on the code.
- **Speaking probe:** per person (their speaking rates differ, so a pooled probe would read
  identity), logistic regression from each model's code of a training-class image to
  `speaking`; AUC on the test classes and on validation + test. A 12 x 12 face-pixel probe is the
  baseline.
- **VAE extras:** 16 samples from N(0, I); an interpolation from one person to the other.

## Run it

From `pipeline3/`. The cache is built (`private/faces/ae_data/faces48.npz`).

```
1  ../.venv/bin/python -m faces.ae.dataset --dry-run        # counts only (15 s)
   ../.venv/bin/python -m faces.ae.dataset                  # rebuild the cache (35 s, 0.85 GB peak)
2  ../.venv/bin/python -m pytest faces/ae/tests -q          # 63 tests, invented images, 80 s
3  ../.venv/bin/python -m faces.ae.train --models conv,swap --ks 64 --limit 3000 --epochs 2   # small
```

**Full run on the GPU pod** (`pod/`, the house scripts: checksums both ways, a GPU lock shared
with the other jobs, logs to `~/p3a.log`; every step continues where it stopped):

```
bash faces/ae/pod/push.sh root@HOST PORT                   # gate (two people only, no purged row), 250 MB, sha256
ssh -p PORT root@HOST 'bash ~/p3a/code/faces/ae/pod/setup.sh'          # env in ~/p3a/venv, 57 CPU tests
ssh -p PORT root@HOST                                      # then, in tmux:
  STEPS="check ladder1 ladder2 evaluate" CUDA_VISIBLE_DEVICES=0 bash ~/p3a/code/faces/ae/pod/run.sh
  STEPS="swap" CUDA_VISIBLE_DEVICES=1 bash ~/p3a/code/faces/ae/pod/run.sh    # second card, same time
  # the main-stage ladder (after a rebuilt stage cache: stagereset first) and the transfer-learning rung
  STEPS="stagereset stage stage48 evalstage" CUDA_VISIBLE_DEVICES=1 bash ~/p3a/code/faces/ae/pod/run.sh
  STEPS="lencode lfit" CUDA_VISIBLE_DEVICES=0 bash ~/p3a/code/faces/ae/pod/run.sh   # LatentSync env, offline
  STEPS="lreport" CUDA_VISIBLE_DEVICES=0 bash ~/p3a/code/faces/ae/pod/run.sh        # after both of the above
bash faces/ae/pod/pull.sh root@HOST PORT                   # runs*/, eval*/, latent_eval/, small latent weights; sha256
../.venv/bin/python -m faces.ae.latent figure              # the transfer-learning figure
ssh -p PORT root@HOST 'bash ~/p3a/code/faces/ae/pod/wipe.sh'
```

`LOCK=0` runs beside whatever holds a card (these jobs need under 3 GB of it). The pod trains
in fp32 (TF32 off) and draws every random number on the CPU from the per-epoch seed, so a pod run
and a Mac run of the same command differ by float noise only.

**On the Mac** (same commands, MPS; about 7.5 h):

```
../.venv/bin/python -m faces.ae.train --models pca,linear,dense,conv,dae,vae --ks 8,16,32,64,128
../.venv/bin/python -m faces.ae.train --models swap --ks 128
../.venv/bin/python -m faces.ae.evaluate                   # private/faces/ae_out/eval/
```

`modal_app.py` (written first) is not used for training: training runs on the pod.

### Time, memory, cost

Measured on the Mac (M4, MPS) per epoch of the full training set (24,945 images, plus 7,369 for
validation): linear 0.8 s, dense 1.7 s, conv and denoising 19 s, VAE 23 s, two-decoder 21 s;
PCA fit about 1.5 min.

On one H100 (estimates until `run.sh check` measures them): ladder1 about 10 min, ladder2 about
40 min, the two-decoder model about 10 min, evaluation 5-10 min: about an hour on one card, 45
minutes with the swap on the second. Under 3 GB of GPU memory and about 2 GB of RAM per job.

| Job | Epochs | Mac (MPS) | T4 (estimate) | L4 (estimate) |
|---|---|---|---|---|
| PCA | closed form | 2 min | 1 min | 1 min |
| linear, 5 sizes | 150 | 10 min | 3-5 min | 2-3 min |
| dense, 5 sizes | 60 | 9 min | 3-5 min | 2-3 min |
| conv, 5 sizes | 60 | 95 min | 30-45 min | 15-25 min |
| denoising, 5 sizes | 60 | 95 min | 30-45 min | 15-25 min |
| VAE, 5 sizes | 80 | 155 min | 50-75 min | 25-40 min |
| two-decoder, k = 128 | 200 | 70 min | 25-35 min | 12-20 min |
| evaluation | | 10-15 min | 5 min | 5 min |
| **total** | | **about 7.5 h** | **about 2.5-3.5 h, $1.5-2** | **about 1.5-2 h, $1.2-1.6** |

The GPU figures assume a T4 is 2-3x and an L4 4-6x the Mac on these small fp32 convolutions;
`smoke` measures it in two minutes. Rates used: T4 $0.59/h, L4 $0.80/h (check Modal's page).
Memory: about 1.2-1.5 GB of RAM on the Mac (the images sit on the device as uint8, about 0.25 GB;
the PCA covariance is 0.4 GB), under 2 GB on the GPU. Disk: about 330 MB of best weights (the
dense models are 30 MB each); `last.pt` is deleted when a run finishes.

## First look (sanity run on the Mac, 14 Dec)

6,000 training images (3,000 per person), conv AE k = 64 for 12 epochs and the two-decoder model
k = 128 for 25 epochs (with mirroring on, the earlier default), scored on 1,500 test images
(750 per person) of the held-out classes. These are minutes of training, not the result.

| model | test MSE | PSNR | SSIM |
|---|---|---|---|
| PCA k = 64 (same 6,000 images) | 0.0040 | 24.4 dB | 0.72 |
| PCA k = 128 | 0.0024 | 26.6 dB | 0.80 |
| conv AE k = 64 | 0.0079 | 21.4 dB | 0.59 |
| two-decoder k = 128, own decoder | 0.0069 | 22.1 dB | 0.66 |

Swaps: a face-pixel person classifier (99.8% right on real test images) called 65% of the
brady-to-watson swaps "watson" and 50% of the watson-to-brady swaps "brady". The mouth-darkness
feature of the source survived the swap (r = 0.90-0.92; own reconstruction 0.93-0.96; shuffled
about 0), head yaw partly (r = 0.36-0.38; own 0.28-0.48). The shared code still tells the two
apart perfectly (person AUC 1.00). The speaking probe on held-out classes reached AUC 0.75
from the swap code and 0.71 from PCA-64 for watson (face-pixel baseline 0.74).

## Multi-frame stacking (`stack.py`)

**The idea.** One strip frame is small and soft, but there are thousands of frames of each face.
Stacking ("shift-and-add", as in lucky imaging) takes a target frame and the N most similar
frames of the same person in the same class: time neighbours first, then nearest neighbours in
PCA-code space. It upsamples each crop 2x or 3x and registers it to the target at sub-pixel
accuracy (ECC, affine). Frames with ECC correlation below 0.85, or an implausible warp, are
dropped, and the rest are combined with a trimmed mean. A second pass registers the same frames
to the first stack. An unsharp mask is optional.

$$F(p) = \operatorname{trimmed\ mean}_{k \in K}\; U(I_k)(W_k\,p),\qquad K = \{k : \rho_k \ge \rho_{\min}\}$$

U is bicubic upsampling, W_k the registration warp and rho_k its ECC correlation.

**The test.** Some moments also show the same person on the main stage, a view about 5x larger
of the same webcam stream (from a separate stage extraction). Each such stage face is paired with
the person's strip frame within 1 s. The stage face is mapped onto the strip crop through the
two face boxes. Each candidate then gets its own affine ECC refinement and is scored at 96 x 96 by
PSNR and SSIM after a per-channel gain/offset match (the two views come from different video
pipelines). Pixels the strip crop had to fill (label band, ring margin) are left out of the
score. The candidates are (a) the single frame upsampled bicubically, (b) stacks of N in
{1, 4, 16, 64} at 2x and 3x, with and without unsharp mask, and (c) PCA k=128 and the best
finished trained model (dense k=128), which take the 48 x 48 crop as input.

Pairs scored: 252 for brady from 11 classes, and 18 for watson from **one** class (rerun after
the camera-off purge, 14 Dec: every gain below moved by 0.02 dB or less). The rest had no clean
strip frame within 1 s or failed the alignment. How well the
alignment worked (10th / 50th / 90th percentile):

| | ECC correlation | fitted scale vs face-box map | remaining shift at 96 px |
|---|---|---|---|
| brady | 0.90 / 0.98 / 0.99 | 0.93 / 0.99 / 1.06 | 1.0 / 3.1 / 7.7 px |
| watson | 0.93 / 0.96 / 0.99 | 0.89 / 0.95 / 1.04 | 4.0 / 6.7 / 10.3 px |

A single frame scores 25.9 dB / SSIM 0.76 (brady) and 22.0 dB / 0.66 (watson) against the
stage face. PSNR gain of stacking over the single frame, in dB. For brady the interval is 95%
from resampling whole classes. For watson it resamples pairs within one class; that ignores
correlation in time and says nothing beyond that class.

| | frames used (median) | N = 4 | N = 16 | N = 64 |
|---|---|---|---|---|
| brady, 2x | 4 / 14 / 21 | -0.26 [-0.74, 0.12] | -0.92 [-1.46, -0.43] | -1.29 [-1.79, -0.89] |
| brady, 3x | 4 / 14 / 18 | -0.18 [-0.66, 0.21] | -0.73 [-1.23, -0.28] | -1.05 [-1.51, -0.67] |
| brady, 2x, looser registration (0.75) | 4 / 15 / 36 | -0.36 [-0.90, 0.05] | -1.26 [-1.86, -0.71] | -1.89 [-2.51, -1.33] |
| **brady, time neighbours within 4 s only** | 3 | **+0.25 [0.02, 0.45]** | (no more frames) | |
| watson, 2x | 4 / 14 / 22 | -0.52 [-1.32, 0.25] | -0.45 [-1.18, 0.32] | -0.76 [-1.56, 0.05] |
| watson, 3x | 4 / 14 / 20 | -0.06 [-0.73, 0.60] | -0.38 [-1.11, 0.39] | -0.66 [-1.45, 0.16] |
| watson, time neighbours only | 1 | no neighbour survives the filters | | |

- **SSIM tells the same story.** At 2x, N=4 is +0.008 [-0.004, 0.016] and N=64 is -0.020
  [-0.029, -0.010] for brady. The time-neighbour stack gives +0.014 [0.006, 0.021].
- **The unsharp mask (amount 0.6) costs about 1.2 dB** at every N.
- **Trained models do worse than the single frame:** PCA k=128 -1.26 [-1.66, -0.91] and dense
  k=128 -1.06 [-1.41, -0.78] for brady; -0.07 and +0.17 (intervals across 0) for watson. Six of
  brady's 11 classes and watson's class are training classes for these models.

No-reference check: 60 frames per person, spread over all classes, none within 30 s of a stage
face, stacked at 2x. Ratios are to the same pipeline with N = 1, medians:

| | noise estimate (Immerkaer) | mid-band detail energy | Laplacian variance |
|---|---|---|---|
| N = 4 | 0.56 / 0.59 | 0.76 / 0.73 | 0.58 / 0.49 |
| N = 16 | 0.64 / 0.62 | 0.67 / 0.57 | 0.46 / 0.38 |
| N = 64 | 0.55 / 0.51 | 0.61 / 0.54 | 0.39 / 0.30 |

(brady / watson.) Stacks are cleaner (about 40% less noise and no JPEG blocking) but softer:
a quarter to a half of the mid-band detail goes too.

**What this means.** Frames are 2 s apart. Only the immediate neighbours show the same face,
and they register almost perfectly (ECC about 0.98). Frames further away, however similar their
PCA codes, are a different moment: another expression or head angle. About 80% of candidates fail
registration, and the rest come from a median of 3 to 20 minutes away. Averaging them gives an
"average face" that is smoother than the frame and further from the stage face of that moment.
The one setting that helps, the 2-3 time neighbours within 4 s, gains a quarter of a dB. Real
multi-frame gain would need frames much closer in time: the stream is 24 fps, and the crops
were taken every 2 s.

**What was made.** `stack stills` writes 300 stills per person at 96 x 96, spread over classes
(equal quotas) and poses (k-means on PCA codes), with the setting that helped: time neighbours
within 4 s, up to 4 frames. In the index, 271 of brady's and 252 of watson's stills are stacks of
2-4 frames; the rest had no usable neighbour and are single frames upsampled. `dataset.py --stack N` builds a cache from such stacks (written
to `faces<size>_stack<N>.npz` with its own side files; the default cache is untouched).

```
OMP_NUM_THREADS=2 ../.venv/bin/python -m faces.ae.stack evaluate              # 272 pairs, 6 min, 0.6 GB
OMP_NUM_THREADS=2 ../.venv/bin/python -m faces.ae.stack evaluate --temporal --out private/faces/ae_out/stack/temporal
OMP_NUM_THREADS=2 ../.venv/bin/python -m faces.ae.stack sharpness             # 120 frames, 1 min
OMP_NUM_THREADS=2 ../.venv/bin/python -m faces.ae.stack figure
OMP_NUM_THREADS=2 ../.venv/bin/python -m faces.ae.stack stills --per-person 300 --size 96   # 20 s
OMP_NUM_THREADS=2 ../.venv/bin/python -m faces.ae.dataset --stack 4           # optional stacked cache
```

All of it runs on the CPU with two threads. Outputs, all private, go to
`private/faces/ae_out/stack/`: `pairs.csv`, `gain_vs_n.csv`, `summary.json`, `sharpness.csv`,
`stack_figure.png` and `stills/`.

### With 24 fps bursts (`--dense`)

The fix suggested above was then tried: full-rate bursts of 29 consecutive frames (24 fps,
±0.6 s) were extracted around every stage-face moment. The same registration, rejection,
trimmed mean, alignment to the stage face and metrics were used. Stacks of the N frames nearest in time,
N in {1, 3, 7, 15, 29}. Pairs scored: brady 307 from 11 classes; watson 18 from one class (the
rest had no burst or failed the alignment; rerun after the camera-off purge, numbers below).

**Every frame registers** (0% rejected, against about 80% for frames 2 s apart): within 1 s the
face is the same face, which confirms why the 2-second stacks failed.

PSNR gain over N = 1 at 2x, in dB (3x is within 0.03 dB of these). Brady's 95% intervals come
from resampling whole classes, watson's from resampling pairs within one class:

| | N = 3 | N = 7 | N = 15 | N = 29 |
|---|---|---|---|---|
| brady | **+0.60 [0.54, 0.66]** | +0.52 [0.40, 0.61] | +0.36 [0.19, 0.46] | +0.17 [-0.03, 0.32] |
| brady SSIM | +0.020 [0.018, 0.022] | +0.019 | +0.016 | +0.014 |
| brady vs one frame blurred to the same smoothness | +0.59 | +0.50 | +0.33 | +0.13 |
| brady vs one frame NLM-denoised to the same smoothness | +0.73 | +0.69 | +0.56 | +0.41 |
| watson | +0.69 [0.59, 0.80] | +0.64 [0.49, 0.79] | +0.57 [0.33, 0.79] | +0.30 [-0.09, 0.66] |

- **The gain is consistent and not just smoothing.** All 11 brady classes gain at N = 7 (class
  means +0.19 to +0.69), and 89% of single pairs do. The same PSNR without the gain/offset match
  gives the same gains (+0.61 at N = 3).
- **A spatial filter does not reproduce it.** "Same smoothness" means a single frame denoised at
  its native size (Gaussian blur or non-local means), with the strength whose band-pass detail
  energy equals the stack's (intervals in `dense/gain_vs_n.csv`). That frame scores +0.1 dB (blur) or -0.1 to -0.2 dB (NLM)
  against the plain frame for brady, and -0.2 / -0.35 dB for watson, so the stack's gain is not
  what a filter on one frame gives.
- **Watson's 18 pairs** all come from one session. They agree with brady but say nothing about
  other sessions, and his intervals ignore correlation in time.

**Why it is small: most of the error is the same in every frame.** Each burst's frames are
registered and fitted to the stage face with one gain and offset. A frame's error then splits
into a part every frame shares and a part that varies from frame to frame. Only the varying
part can be averaged away.

| | brady | watson |
|---|---|---|
| varying share of a single frame's error (median) | 38% | 46% |
| most an average of 29 frames could gain, if that part were independent | 2.0 dB | 2.5 dB |
| correlation of the varying part, frames 1 / 2 / 4 / 8 apart (42-333 ms) | 0.79 / 0.61 / 0.31 / -0.10 | 0.79 / 0.57 / 0.24 / -0.12 |
| fine-detail residual against the stage face, correlation with the next frame / 0.5 s / 2 s | 0.73 / 0.60 / 0.51 | 0.69 / 0.56 / 0.50 |

- **The shared part (about 60%) is detail the 20-30 px tile never had,** the same in every frame,
  near or far in time.
- **The varying part is carried from frame to frame.** Consecutive frames' errors correlate at
  0.8, as expected when a 190 kbps codec predicts each frame from the last; it decorrelates only
  after 4-8 frames, by which time the face has moved (negative correlation further out). Seven
  consecutive frames are worth roughly two independent looks, hence +0.5-0.6 dB rather than the
  2 dB bound.
- **The exact moment matters more than the number of frames.** On the same 227 stage faces, the
  burst frame at the moment scores 28.4 dB against 25.9 dB for the strip frame taken a median
  0.4 s away: +2.5 dB from timing alone, four times the +0.66 dB a 3-frame stack adds on top.

**Stills.** `stack stills --dense` writes one still per burst of the `stills` and
`stills_speaking` lists with the best setting (3 nearest frames, 2x, 96 x 96). That is 274 + 343
for brady and 274 + 222 for watson, in `stills_dense/` with an index; the earlier `stills/` is
kept. The `--stack` cache flag still uses 2-second strip frames, which help by at most a quarter
of a dB. A dense cache would need bursts for every cached frame, which do not exist.

```
OMP_NUM_THREADS=2 ../.venv/bin/python -m faces.ae.stack evaluate --dense        # 2 min, 0.4 GB
OMP_NUM_THREADS=2 ../.venv/bin/python -m faces.ae.stack stills --dense          # 12 s, 0.2 GB
OMP_NUM_THREADS=2 ../.venv/bin/python -m faces.ae.stack figure --dense
```

Outputs are in `private/faces/ae_out/stack/dense/` (`pairs.csv`, `gain_vs_n.csv`,
`summary.json`, `dense_figure.png`) and `stack/stills_dense/`.

## Higher resolution: the main-stage video (`stage_data.py`, `compare.py`)

More epochs do not sharpen the 48 px models (their learning curves are flat): the limit is a
20-30 px face in the strip and a squared-error loss. The main stage shows the same webcam about
5x larger (faces about 105 px). `stage_data.py` builds a second cache from every main-stage frame
(24 fps, 160 x 160 face-centred crops from the extraction) with the same crop rule, at 96 x 96
(128 where the face sizes support it: the dry run reports it). The extraction saves the face box
plus 30% on every side, so the box is 100 px high in every crop (the index's `face_w` is in
source-video pixels) and the rule's square is 130 px at (15, 5): the detected face then lands
where it does in the strip crops (checked: within 0.02 of the strip rule's box for both people).
The first build (15 Dec) read `face_w` as crop pixels and used mostly the whole crop; it is
reproducible with `--crop legacy`, and its stage runs are moved aside by the pod step
`stagereset`.

- **Thinning:** frames 1/24 s apart are near copies; every 3rd frame of each clip is kept, and the
  report gives raw frames, kept frames, clips and seconds of video (the honest sample size).
- **Split:** by whole class where a person has 3 or more classes (brady). Watson's main-stage
  video comes from one class: contiguous 5-s blocks are held out (every 5th test, the next
  validation), with 0.5 s dropped at block edges. **His test is the same session as his
  training;** the cache's meta says so, and so does every table that uses it.
- **Guards:** frames with a hand over the mouth or a drawn overlay, face score < 0.7, and
  anything the camera-off record covers are dropped. Cached: brady 7,665 / 2,691 / 3,224
  (train / val / test; test classes are two whole classes), watson 770 / 240 / 259 (same session).

The ladder at 96 px (pod steps `stage`, `stage48`, `evalstage`): PCA to k = 512 (PCA has no "more
training", only more components; with more pixels than images it is fitted through the N x N
Gram matrix, the eigenfaces trick); the convolutional and denoising autoencoders with one more
down/up stage (`--ch 32,64,128,256,256`, 96 to 3 px); the two-decoder model at k = 256.

**One extra rung, a sharper objective,** labelled `sharp`: the same convolutional autoencoder
trained on

$$\mathcal L = \lVert \hat x - x\rVert_2^2 + \lVert \hat x - x\rVert_1 + \frac13\sum_{s\in\{1,\frac12,\frac14\}} \big\lVert \nabla \hat x_s - \nabla x_s \big\rVert_1$$

(squared error prefers a blur to a slightly misplaced edge; the L1 and edge terms do not). It is
scored with PSNR, SSIM and `sharp` (gradient energy over the original's), so the trade-off shows:
sharper, but not closer in squared error. A perceptual loss from a pretrained network would be
transfer learning; it is not used.

`compare.py` shows the same held-out stage faces at 96 px: bicubic from 48 px, the 48 px strip
model, a 48 px model trained on the stage frames, the 96 px models (squared error, sharper loss,
PCA), each with PSNR, SSIM and sharpness.

## Detail-keeping projection (`project.py`)

For the transfer-learning path (a pretrained lip-sync model draws the mouth, our model makes it
look like us): pushing a sharp pretrained frame through our 48 px bottleneck throws its detail
away. Instead

$$\text{out} = f + s\,m \odot \big(U(R(D(f))) - U(D(f))\big)$$

where f is the frame, D shrinks it to 48 px, R is our autoencoder (the person's decoder), U is
bicubic back to the frame's size, m a feathered ellipse on the face and s a strength in [0, 1].
Everything our model can represent (the coarse face) is ours; only detail finer than its pixels,
f - U(D(f)), is kept from the pretrained frame. `measure()` reports whether the mouth motion
survives (frame-to-frame change in the mouth region, correlation with the input), how far the
frames sit from our model's own reconstruction before and after, and, given real frames of the
person, the nearest-real-frame ratio.

```
../.venv/bin/python -m faces.ae.project --frames in.npz --ae pca_k128 --person brady --out out.npz
```

## Transfer learning: our model in a pretrained autoencoder's latent space (`latent.py`)

Squared-error autoencoders in pixel space look blurred beside a pretrained renderer. The
transfer-learning version keeps a bottleneck that is ours but lets a pretrained decoder draw:

$$x \;\xrightarrow{\;E_{\text{pre}}\;}\; z \;\xrightarrow{\;\text{ours: } k \text{ numbers}\;}\; \hat z \;\xrightarrow{\;D_{\text{pre}}\;}\; \hat x$$

E and D are the VAE the lip-sync model itself uses (stabilityai/sd-vae-ft-mse, pinned revision,
from the talk pod's offline cache: nothing new is downloaded). The 128 px rule crop (native: the
130 px square, no enlarging) becomes 16 x 16 x 4 = 1,024 numbers. Rungs, on the same held-out
frames as the 96 px pixel ladder:

| rung | what | why |
|---|---|---|
| a `vae` | D(E(x)), no bottleneck | the ceiling of this route; a codec, not a model of anyone |
| b `lpca_<scope>_k` | PCA of the latents, k = 16 ... 512; scope joint, brady, watson | the linear model of the person in the pretrained space |
| c `lae_<scope>_k` | a small convolutional autoencoder on the latents (16x16x4 -> k -> 16x16x4), latent squared error | the non-linear one |
| c `lae_pix_joint_k128` | c, trained further through the frozen decoder: pixel squared error + the edge term | the loss where the picture is |
| d `vae_ft`, `lae_ft_joint_k128` | the decoder's last up-block fine-tuned on the training frames (300 steps, lr 1e-5), behind E alone and behind c | does adapting the pretrained part to this video help, or memorise the training classes? |
| e `lswap_k128` | one latent encoder, one head per person | the swap in this space |

**What counts as helping:** sharper than our pixel-space models at the same k (the `sharp` score),
held-out error no worse, and specific to the person: a person's bottleneck (b, c per person) must
do clearly worse on the other person's frames (`identity.csv`: drop in dB; a codec does not
care), the identity check must call the reconstructions that person, and the nearest-real-frame
ratio must stay near real frames'. **Failure signs to look for:** blotchy patches from truncating
a non-linear latent linearly (b at small k); a fine-tuned decoder that does better on training
classes than on held-out ones (the table has both); watson's 770 training frames from one
session. The pretrained lip-synced frames also go through b and c, and `project.measure()`
reports whether the mouth motion survives, how much changes inside the face, and the distance
to the person's real frames before and after (`lipsync.json`).

`report` puts every rung and the pixel-space models (strip 48 px, stage 48 px, stage 96 px) in
one table at the same display sizes (96 and 48 px) and one sample grid; `figure` (Mac) draws it
with the error-against-k curves.

## Files

| File | What it does |
|---|---|
| `dataset.py` | crop rule, filters (incl. the name-label check), split, balanced sampling, the cached `.npz` |
| `models.py` | PCA (closed form), linear, dense, conv, VAE, two-decoder; one interface |
| `train.py` | one run per model and k: resumable, JSON line per epoch, best weights, `--limit` |
| `evaluate.py` | tables and figures listed above |
| `modal_app.py` | upload, smoke, ladder, swap, evaluate on a Modal GPU |
| `stack.py` | multi-frame stacking (2-s strip frames and 24 fps bursts), its test against stage faces, denoise controls, error analysis, no-reference check, stills |
| `stage_data.py` | the 96 px main-stage cache: crop rule, thinning, class / time-block split, guards |
| `compare.py` | the same held-out stage faces through every resolution, one size, one table |
| `project.py` | detail-keeping projection of pretrained frames, its measures, a CLI |
| `latent.py` | transfer learning: our models in the pretrained VAE's latent space (rungs a-e), report, figure |
| `pod/` | push, setup, run, pull, wipe for the GPU pod |
| `tests/` | 63 tests on invented images (the latent rungs with a stand-in VAE; camera-off rules and the pinned split; the stage cache's splits and thinning, the eigenfaces trick, the sharper loss, the comparison; the projection's identity, colour correction and kept detail; 12 for stacking, including: errors carried from frame to frame cap the gain, the error split, the matched-denoise control, the burst target; a known pattern, shifted noisy shrunk copies, the stack beats one frame and improves with N, misregistered frames are rejected, the stage alignment, the stacked cache), and: shapes, PCA = linear AE on a low-rank set, learning, exact resume, the swap keeps a planted pose, the split never shares a class, the crop keeps the label and ring out, the name check flags another name, the whole ladder through the evaluator |
