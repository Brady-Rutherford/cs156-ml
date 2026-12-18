# Talking faces and the debate video (Final Pipeline, stage G)

Two fine-tuned language models (Brady-GPT, Watson-GPT) write a debate; cloned voices
(`voices/`) speak it. This folder makes the faces talk and composes the video. It has four
parts, and the faces come in three rungs that all produce the same thing (a 24 fps face clip
for a speech WAV and a person) and are scored the same way:

| | what | whose model |
|---|---|---|
| **Rung 1** (`a2f.py`, `generate.py`) | audio -> the face autoencoder's code -> that person's decoder | the project's own, trained here |
| **Rung 2** (`lipsync.py`, `pod/`) | a pretrained lip-sync model moves the mouth; every frame is then projected through our autoencoder so it looks like the two people and the recordings | external (LatentSync 1.6, MuseTalk 1.5) + ours |
| Rung 3 | the pretrained model adapted (LoRA) on our bursts | not built: see [Rung 3](#rung-3-not-credible-by-thursday) |
| **Replay** (`replay.py`) | real bursts encoded and decoded: what motion the code carries | ours |
| **Assembler** (`assemble.py`, `classroom.py`) | the composed video: a look-alike of the online class, the AI disclosure in every frame | ours |

**Consent and labelling.** Both people agreed (the professor in writing on 14 Dec 2026). The
results are private and graded by the same professor. Every video carries a visible
"AI-generated" label in every frame (a banner in the composed video, a label strip on every
clip), and the same statement in the file metadata (`title`, `comment`, `description`,
`ai_generated=true`). Generated files are named `AIGEN_*`. When rung 2 faces are used, the
video and the write-up must say that the lip motion comes from the named pretrained model.

**Where things live.** This folder holds code, lock files and synthetic tests only. Every
image, sound and video is under `pipeline3/private/talk/` (git-ignored). `assemble.py` refuses
to write a video anywhere in the repo outside a `private/` folder.

```
faces_dense bursts (24 fps frames + audio) ─ bursts.py ─▶ crops 48x48 ─▶ autoencoder codes z
                                                             │
          ┌────────── rung 1 ────────────┐                   │       ┌────────── rung 2 (pod) ─────────────┐
 speech ─▶ log-mel window ─▶ activity ──▶ amplitude ─┐       │       │ stage still / stacked still / burst │
  WAV      (±200 ms)        (ridge)                  ▼       ▼       │   ─▶ GFPGAN ─▶ LatentSync/MuseTalk  │
                              real mouth texture ─▶ z = s + Q y + idle ─▶ decoder ─▶ 48 px frames         │
                                                                     │   frames ─▶ crop ─▶ encode ─▶ decode│
                                                                     └──────────────────────────────────┘
 script + line WAVs + face clips (any rung) ─▶ assemble.py ─▶ classroom-style MP4, AI banner, metadata
```

## 1. Data: dense bursts (`bursts.py`)

For each burst (one person's strip tile in every frame of t ± 0.6 s; audio of t ± 1.0 s
where only that person speaks or nobody does), every frame is cropped with the autoencoders'
own rule (`faces/ae/dataset.py`: square of 1.3 × face height, name label and ring kept out) on a
face box smoothed over ±3 frames, so detector jitter does not become motion.

| (14 Dec, 22:19) | bursts | frames | with audio | speaking, with audio |
|---|---|---|---|---|
| brady | 955 | | 420 | 376 |
| watson | 517 | | 417 | 369 |
| all | 1,472 | 42,665 | 837 (train 607, val 132, test 98 by the AE's class split) | 745 |

Speaking labels come from the audio pass (Pipeline 1's voice-event tables), else from the crop
index. The audio start is on the same clock as the frame times. Cache: 205 MB, built in 18 s.

## 2. Replay: what motion does the code carry? (`replay.py`)

Speaking bursts (first cache: 27 of Brady's, 147 of Watson's), real crops encoded and decoded.
Within each burst: correlation of the mouth cue (`faces/ae/evaluate.mouth_feature`: how much
darker the mouth box is than the face box) between real and decoded frames, and the share of
its motion kept.

| model | mouth r (brady / watson) | mouth gain | frame-to-frame motion kept | PSNR |
|---|---|---|---|---|
| PCA k=128 | 0.987 / 0.984 | 0.99 / 1.00 | 0.58 / 0.59 | 28.1 / 25.6 dB |
| linear k=64 | 0.971 / 0.965 | 0.98 / 1.01 | 0.42 / 0.45 | 25.7 / 23.4 |
| dense k=128 | 0.984 / 0.965 | 1.01 / 0.98 | 0.61 / 0.62 | 28.5 / 25.7 |
| conv k=64 | 0.969 / 0.952 | 1.03 / 0.99 | 0.62 / 0.72 | 27.6 / 25.2 |
| conv k=128 | 0.969 / 0.958 | 0.97 / 0.98 | 0.68 / 0.74 | 28.3 / 25.9 |
| denoising k=128 | 0.973 / 0.956 | 1.02 / 0.97 | 0.65 / 0.74 | 27.8 / 25.5 |

Every model keeps the mouth signal (r ≥ 0.95, gain ≈ 1); what they drop is mostly pixel
flicker (JPEG noise). Rung 1 uses **conv k=128**: sharpest, and its decoder stays on the face
manifold when codes are moved (PCA's linear decoder ghosts). Swap replays (one person's motion
on the other's face) run with `--ae swap_k128 --allow-partial` once those weights exist.

## 3. Rung 1: the project's own model (`a2f.py`, `generate.py`)

**Features.** 40 log-mel bands (60-7600 Hz) every 10 ms at 16 kHz; for video frame t the
window is ±200 ms (41 steps).

**The mouth subspace.** Within a burst, identity, pose and light are constant, so the deviation
d_t = z_t − mean_b(z) is motion. Speaking adds mouth motion; the directions where speaking
bursts vary most relative to silent ones are generalized eigenvectors:

$$\Sigma_{\text{speak}}\, q = \lambda\, \Sigma_{\text{silent}}\, q, \qquad Q = \operatorname{orth}(q_1,\dots,q_8), \qquad y_t = Q^\top (z_t - \bar z_b)$$

On the training classes λ₁..₈ = 3.9, 3.5, 3.4, 3.3, 2.9, 2.8, 2.8, 2.6: speaking puts 2.6-3.9
times more variance on these 8 of the code's 128 dimensions.

**Sound and picture offset**, measured first (`a2f offset`): the within-burst correlation of the
speech envelope with the real mouth cue, over lags of ±0.3 s, peaks at **0.00 s** (r = 0.043)
and falls to ≈ 0 by ±0.25 s. The streams are aligned to within one 20 ms step; no shift is
applied. The peak's height is the first finding: at 20-25 px faces the frame-by-frame
mouth/sound coupling is very weak.

**Frame-level models** (predict y_t; trained on the AE's training classes, penalty and stopping
on its validation classes, scored on its 5 test classes: 98 bursts, 79 speaking, 2,840 frames):

| | latent R² (mouth subspace) | mouth-box pixel MSE | sync r | sync r, audio shifted ±0.2/0.3/0.5 s |
|---|---|---|---|---|
| mean face (ŷ = 0) | 0.000 | 0.00393 | – | – |
| ridge (20 bands × 21 steps) | 0.001 (λ at the top of its grid) | 0.00393 | −0.007 | no consistent drop (−0.04 to +0.03) |
| 1-D conv net (25k weights) | −0.002 (best validation at epoch 1) | 0.00393 | −0.026 | no consistent drop |
| other burst's audio (null) | | | −0.04 | |
| autoencoder reconstruction (ceiling) | | 0.00250 | 0.942 | |

Neither regressor beats the mean face, and shifting the audio does not hurt them: they do not
use the audio. A diagnostic on the training bursts says why: even after smoothing, the speech
envelope and the real mouth signals correlate at |r| ≤ 0.07 frame by frame. Syllable-level lip
shapes are below what these recordings resolve.

**What the audio does predict: how much the mouth moves.** The activity model is a ridge
regression from the same window to the log local mouth-motion energy
a_t = log mean_{|j|≤6} ‖y_{t+j}‖² (±0.25 s). On the test classes: **r = 0.34** over frames,
R² = 0.10, and **AUC 0.98** for telling speaking from silent bursts by the mean prediction
(within a burst r ≈ 0.01: it knows whether and how much, not the timing of each syllable).

**Generation** (`generate.py`, 6 s for the 4-line example on the Mac). For frame i at i/24 s:

$$z_i = s + Q\,\big(\sigma_y \odot a_i u_i\big)\, g_{\text{mouth}} + (I - QQ^\top)\, e_i\, g_{\text{idle}}, \qquad a_i = \sqrt{\max\big(0,\ e^{\hat{\text{act}}_i} - e^{\text{act}_{\text{silent}}}\big)}$$

u is real mouth motion (the training classes' speaking-burst trajectories in the subspace, each
scaled to unit RMS, chained with 6-frame crossfades, seeded), a the amplitude the activity model
predicts above the silent level, s the person's reference face (the medoid of their silent
burst means, or a still), e real idle motion (blinks, small head movement from silent bursts)
with its mouth part removed, all decoded by that person's decoder. n = ceil(duration × 24)
frames, so the clip covers the WAV. `--kind conv|ridge` uses the frame-level regressions
instead.

**Scores of generated clips** (smoke WAVs; the same measures as rung 2): mouth cue vs the
speech envelope r = 0.20 for Watson at +0.04 s, dropping to 0.07 and 0.00 with the audio
shifted by 0.3 and 0.5 s; r = 0.34 for Brady (best lag at the −0.2 s edge of the search);
identity probe P(person) = 1.00 for both; distance to the nearest real frame 0.58 / 0.70 of
real frames' own (typical faces, as expected from a decoder).

**Honest expectation.** The faces are 48 × 48 and soft; the mouth opens and closes while there
is speech and rests in pauses, with real mouth motion, but it does not form the syllables. In
the classroom video the bad-connection framing (2 orange bars, lower frame rate) makes this
read as a poor call rather than as a broken face.

**After the camera-off purge** (9 of the 837 audio bursts removed), with the same (old)
autoencoder: offset unchanged (0.00 s, r 0.044); frame-level models still R² ≈ 0; activity model
r 0.32, R² 0.095, AUC 0.983.

**With the retrained autoencoder** (15 Dec, conv_k128, cleaned cache; codes, offset, evaluate and
fit rerun):
- offset 0.00 s, r 0.044;
- frame-level models on held-out classes: latent R² 0.001 (ridge) and −0.002 (conv); sync
  −0.12 and −0.04; the replay ceiling is 0.94;
- activity model: frame r 0.39, R² 0.12, AUC 0.995 for speaking vs silent bursts.

The conclusion stands: the timing of speech is learnable here, frame-exact mouth shapes are
not. The evaluation peaked at 1.3 GB of memory, over the Mac's 1 GB budget, so do not run it
alongside another job. Own-model clips for the smoke lines are in
`private/talk/own/smoke_debate_v2/`. Next: refit on the stage runs with audio at the new
resolution (mouths ~30 px wide), tested the same way.

**Rung 1 at stage resolution (`stage_a2f.py`, 15 Dec).** This is the fully-ours face at 96 px,
built from:
- the corrected stage autoencoders (`runs_stage`: PCA-512 as the decoder, conv_k256 for
  comparison);
- every main-stage frame of the runs with his own audio (Brady 34 runs, Watson 44), plus every
  4th frame of his other runs as silent footage;
- the same models as at 48 px.

Watson is almost always speaking on stage, so his silent covariance is pooled with Brady's. The
mouth subspace for PCA is taken on the mouth part of each code change: `mouth_projector` gives
the code change that redraws the mouth and jaw and as little else as possible.

The test runs on held-out data: Brady leave-one-class-out over 7 classes, Watson 5 folds of
contiguous runs (2,967 and 3,670 target frames). Only frames of his own voice count, with no
hand over the mouth and no overlay.

Real stage mouths follow loudness only weakly: the mouth cue correlates with the speech envelope
at r 0.12 (Brady) and 0.14 (Watson). Sync of the predicted mouth with the real mouth on held-out
runs, against the controls:

| | ridge / conv | audio shifted ±0.3-0.5 s | another run's audio |
|---|---|---|---|
| Brady, PCA | 0.18 / 0.08 | 0.01-0.16 | 0.12 / −0.07 |
| Watson, PCA | 0.09 / 0.03 | up to 0.11 | about 0 |
| Brady, conv_k256 | 0.04 / 0.05 | up to 0.08 | — |
| Watson, conv_k256 | 0.16 / 0.13 | up to 0.16 | — |

- Latent R² is −0.05 to 0.00 everywhere.
- The plainest test, a ridge from the audio straight to the real mouth cue: Brady 0.10 (another
  run's audio gives 0.14); Watson 0.16 (shifted 0.05-0.07, null −0.03). Only Watson's is a
  weak real signal.
- Speaking vs silent frames is learnable: AUC 0.86 (Brady) and 0.73 (Watson) for PCA.

So, with 2-3 minutes of speech per person, frame-exact mouth shapes are still not learnable.
Only whether he is speaking is.

The 96 px line (`--kind texture`) therefore uses:
- his real listening loop for head motion and blinks, with the loop's own mouth part removed;
- the mouth part of his real stage speaking motion, at its real size;
- on/off control from our activity model, times a fixed silence detector (−35 dB).

It is not lip-synced (clip sync 0.12 and −0.13, chance level). The mouth moves 3.3× (Brady) and
1.9× (Watson) more in speech than in pauses. Frame-to-frame mouth change is 3.0 and 3.9, against
5.2 and 4.9 for his real speaking frames. Mouth sharpness at 96 px is 79 and 140, against 199
and 217 for real held-out frames: the 96 px PCA is soft. A labelled ×2 variant
("EXAGGERATED") reaches his real speaking motion for Brady (5.3) and exceeds it for Watson (6.9).

The held-out evaluation with conv_k256 peaked at 1.2 GB (over the budget); the PCA runs peaked at about 0.6 GB.
Clips: `private/talk/video/AIGEN_stage_ours_{brady_line_001,watson_line_000}.mp4`. Numbers:
`private/talk/versus/` and `private/talk/stage_a2f/<ae>/evaluate_<person>_<subspace>.json`.

**Display (section A.3), separate from the model's output:** the model's frames (`.npz`) are
48 × 48; previews show them as 5 × 5 blocks (`_px.mp4`), `--display lanczos` adds a plain
Lanczos upscale to 240 px, and `--display still` with `--ref PERSON=still:PATH` adds the
predicted change of the mouth region onto a sharper stacked still
(out = up(still) + mask ⊙ up(frame − base)). The still composite depends on the still: with the
one tried, colour mismatch shows in the mouth region; it is an optional aid, not the default.

## 4. Rung 2: pretrained motion, our look (`lipsync.py`, `pod/`)

Chosen after a survey of current open models (sources in `pins.py`):

| | LatentSync 1.6 (main) | MuseTalk 1.5 (second) | GFPGAN 1.4 + Real-ESRGAN x2 (upscaler) |
|---|---|---|---|
| licence | Apache-2.0 code, openrail++ weights; uses InsightFace buffalo_l (non-commercial research) | MIT code and weights | Apache-2.0 / BSD-3 |
| input | a video (a still is looped); repaints the lower face on a 512 crop | image or video; inpaints the mouth on a 256 face | any face; restores and upscales |
| GPU | ≥ 18 GB | < 8 GB | 2-4 GB |
| why | best sync and teeth among mouth-only models, plain pip install | fast, small, takes a still | brings 100-150 px faces to the ~300 px these models want |

Not chosen: Wav2Lip (96 px, non-commercial, dated), SadTalker/VideoReTalking (old torch),
Hallo 2/3, FantasyTalking, OmniAvatar, Wan2.2-S2V, InfiniteTalk, LongCat-Avatar (regenerate the
whole frame with 14B models: slow, identity drift on soft faces), Sonic, FLOAT, KDTalker
(non-commercial / Drive weights), Ditto (TensorRT engines to rebuild).

**Sources** (`lipsync prep`, Mac). The default is now **real main-stage video of the person
listening** (`--video N`): from the extracted stage runs (section 4b), the longest stretch in
which the person does not speak and no hand covers the mouth, preferring a large, sharp face and
a run with blinks, at most 10 s, as a 24 fps clip (for a whole debate: the seamless loops under
"Whole-debate playback" below). LatentSync is built for video: it repaints the
lower face and keeps the real eyes (blinks) and the real small head movement. The restored clip,
played back and forth, is also the listener's idle footage, so these sources need no lip-synced
idle clip. Two still-based variants stay for comparison: `--motion static` (the main-stage still
unchanged: only the mouth moves) and `--motion gentle` (slow drift of the head only under a soft
mask, the background fixed: two sinusoids per axis at 1/8 and 1/4 Hz, at most 1% of the face width
and 0.5 degrees, scale ±0.2%, 8 s). The first version borrowed the head motion of a real 1.2 s
strip burst and moved the whole still rigidly; the owner found it jerky, and it is gone, as are
strip bursts as sources (LatentSync's detector cannot find their 23 px faces). Stills are picked
from a ranked contact sheet (face size, sharpness, frontal, mouth closed, no hand over the mouth:
Brady's top-ranked stills often had one), by position or name (`--pick brady=stage_104899_003779208`).

**Camera off.** In one class Brady's camera was off and the strip showed his round profile
picture, which passed the face and name checks; a lip-synced clip was briefly built from it. Every
prepared source is now checked against `faces/camera_off.py`'s record (`CameraOffGuard`: not
within 4 s of a flagged tile, not in a class dropped whole; for main-stage sources only camera-off
tiles count), `lipsync check` lists any prepared source in a flagged window, and the stage
extraction rejects frames with black corners or a coloured overlay.

**Pod** (`pod/run.sh`): restore/upscale each source (GFPGAN, or Lanczos for comparison). A still
is restored once and then moved, so restoration cannot flicker; a video is restored frame by
frame with the same settings and a light temporal blend (`TEMPORAL_BLEND`, default 0.3), and the
log reports its flicker against a plain upscale (1 = stable). LatentSync runs once per line
(flock-shared GPU unless `LOCK=0`) and MuseTalk once per source; the original WAV is muxed back;
outputs are `AIGEN_<model>_line_<iii>_<person>_raw.mp4` and a labelled `_preview.mp4`; the
restored source of a video source is written as `out/sources/<person>/<variant>/AIGEN_idle_<person>_source.mp4`.
A pod fix by the coordinator: the per-GPU work copy of a repo must skip `checkpoints`/`models`
only at its top level (LatentSync has a package called `latentsync/models`).
**Results so far** (smoke line, GPU 0 beside a training job): 70-100 s per item, mostly model
loading; all main-stage and stacked-still sources worked, and the main-stage ones look good (sharp
restored face, natural mouth); the strip bursts failed ("Face not detected"); the owner asked
for less rigid motion and for blinks, which led to the real-video sources above.

**Projection** (`lipsync project`, Mac): every output frame (resampled to 24 fps) is cropped
with the autoencoder's rule around YuNet's face box (the detector the training crops used,
smoothed over ±3 frames), encoded, optionally smoothed in latent space (`--sigma`), and decoded
with that person's decoder. Outputs per projector: 48 px frames (a tile source), a `_blend`
version (our face pasted back into the pretrained frame inside a feathered ellipse, colours
matched), and a labelled side-by-side preview (pretrained | ours): the "ours vs pretrained"
figure. **Scores** (`lipsync score`): mouth cue before vs after projection (r, gain: does the
motion survive a small latent?), identity (P(person) from PCA-128 codes; nearest-real-frame
ratio), sync with the speech envelope and its drop at 0.3 / 0.5 s shifts. Projector choices to
compare: `pca_k32,pca_k128,conv_k64,conv_k128` (and `swap_k128` when it exists).

**Is our autoencoder helping? (`versus.py`)** One line per person (smoke_debate line 001 for
Brady, 000 for Watson), with the retrained 48 px weights. Panels:
1. ours only: rung 1, our decoder and our audio-to-mouth model;
2. the pretrained clip: LatentSync, guidance 2.0, on a real-video loop;
3. the pretrained clip with detail kept (`faces/ae/project.py::project_keep_detail`), through
   conv_k128 and through PCA k=128;
4. the plain projection through conv_k128.

All panels use the same crop rule, at 256 px. The numbers are in `private/talk/versus/`.
- **Distance to our model's faces.** Our model reconstructs the pretrained frames at least as
  well as the person's own held-out frames. Reconstruction RMS under conv_k128, grey levels:
  Brady 12.1 (his held-out frames: 14.2), Watson 10.4 (13.8). P(person) is 1.000 for every
  version. The nearest-real-frame ratio barely moves: Brady 1.20 → 1.17, Watson 0.70 → 0.70.
  The frames are already on the person's manifold, so there is nothing to correct.
- **Motion kept.** The 48 px mouth cue correlates 0.97-0.996 with the pretrained one. Mouth
  motion at full size correlates 0.96 with detail kept, against 0.72-0.90 for the plain
  projection. Sync with the speech is unchanged within this clip's noise: Brady 0.43 → 0.44;
  Watson 0.14 → 0.24 (conv) or 0.16 (PCA), with shifted-audio controls of −0.16 to −0.21.
- **Visible change.** Detail kept changes the face by the model's own reconstruction error:
  - mean 10.7 (Brady) and 6.7 (Watson) grey levels inside the face, through conv_k128;
  - 95th percentile 25 and 18;
  - 44% and 19% of face pixels changed by more than 10 grey levels;
  - almost none of it is a colour tint.

  For scale, consecutive frames of the pretrained clip differ by 3.3-4.6 inside the face. Side
  by side it is plainly visible: a flatter, paler face with softer lips and a faint oval edge.
  It is not an improvement. The plain projection loses all detail: mouth sharpness 2.4-3.4
  against 33-36.
- **Ours only.** The audio-driven mouth part is about 1/15 of the idle motion (blinks, head) in
  the mouth region, so the clip's sync (−0.25 Brady, +0.22 Watson) is chance. The activity gate
  itself does follow the speech envelope (r 0.56 and 0.72), and with idle motion off the mouth
  moves 1.2-1.5 times more in speech than in pauses, but at 48 px from strip faces that
  movement is too small to see.

Verdict: in the video the autoencoder is the comparison figure and the identity check, not an
improvement. `--ae SPEC@RUNS_DIR` reruns the comparison with any model, including the 96 px
stage models; the crop follows that model's training cache.

**Installation.** The pod's first setup failed on LatentSync's own pin `mediapipe==0.10.11`,
which PyPI no longer has. All three environments are now installed from lock files resolved for
python 3.10 / x86_64 (`pod/locks/`): mediapipe 0.10.21 for LatentSync, chumpy dropped from
MuseTalk's mmpose (SMPL only, an unbuildable sdist; MuseTalk's lock is installed with
`--no-deps` so it is not resolved back in), and `setup.sh resolve` checks everything in a minute
before installing. LatentSync and the restorer run on the pod; MuseTalk is optional.

**Whole-debate playback.** A single 10 s clip played back and forth showed its turn-arounds, and
restarting the source at every line made the head jump at each line change. The default path is
now:
- *Stretches* (`lipsync candidates`): the person's listening stretches of 10 s or more (no
  speech, no hand over the mouth, no overlay), ranked by a steady pose and steady light (YuNet at
  2 Hz), blink rate and face size, drawn on one labelled contact sheet. The final pick is by eye:
  among Brady's top-ranked stretches, several had a hand at the chin that a skin-colour test
  below the face could not separate from the neck.
- *Loops* (`lipsync loop`): the chosen frames at 25 fps (LatentSync's rate), played forward and
  then reversed. Each reversal sits at the calmest frames near the end of the stretch (least
  motion, eyes open, never mid-blink), with a 4-frame crossfade, so the loop has no visible seam.
  Built so far: `loop_brady_s1/s2/s3` (57 s each, from 105147, 105076 and 104899) and
  `loop_watson_a` (31 s from three runs of 104615). Watson has no long listening stretch on
  stage, so his source shows him speaking (`--speaking`), and his idle is lip-synced to silence.
- *Plan* (`assemble --plan-out`): one source per topic segment. Each line enters its loop where
  the debate clock is (offset = round(start × 25) mod period), so the head moves on
  continuously across line changes. The assembler plays the listener's idle from the same loop
  and the same clock (`--idle-segments`), so speaking and listening footage join up. The plan
  lists, per line: person, WAV, source, segment, start, duration, offset and period.
  `pod/lipsync_run.py plan` rotates each source to its offset and runs LatentSync. `run.sh
  debate` with `PLAN=` runs both people at once, one GPU each.
- *Restoration* of a 30-60 s source runs frame by frame with the temporal blend, and the log
  reports its flicker.
- *Settings* (`run.sh sweep`): the smoke lines are rendered with each LatentSync setting
  (inference steps, guidance scale, DeepCache on or off), each into a tagged folder (`OUT_TAG`).
  `lipsync sweep` scores the variants:
  - sync with the speech envelope, and its drop when the audio is shifted;
  - pause jitter: mouth movement during pauses, relative to speech;
  - mouth motion and mouth sharpness;
  - seconds per line.

  `lipsync compare` puts the variants side by side in one labelled clip.

## 4b. Every main-stage frame (`stagedense.py`)

A training set for a higher-resolution face autoencoder (main-stage faces are 90-150 px wide
against 20-25 px in the strip), the audio of the debaters' speaking runs for a stage-resolution
audio-to-mouth model, and the listening clips above. The stills (key frames, about 10 s apart)
show where to look: consecutive stills under 12 s apart form a stretch, read ± 6 s, at 24 fps,
one recording at a time. A frame is kept only if, in memory: the person's labelled tile is in
the strip; a stage face of 48 px or more is the same video as that tile (strip template match on
a run's first frame and 4 times a second, the face followed by box overlap in between), with no
other face in its crop; SFace agrees with the person's stills of that class (cosine ≥ 0.5); the
crop's corners are not black (no profile picture) and there is no coloured overlay (reactions);
no scene cut. Runs end at the first failing frame; runs under 1 s are dropped; at most 6,000
frames per class and person (whole runs, evenly thinned). Crops by the stills' rule, 160 × 160,
JPEG 92. Two tables come with the frames:
- per frame: speaking, others speaking, face width, sharpness, hand over the mouth, SFace score,
  overlay;
- per run: seconds, speaking share, others' share, blinks, median face width, and the audio when
  the person speaks.

The audio is 16 kHz mono of the run. Wherever another voice event overlaps, ±0.5 s with 20 ms
ramps, that stretch is muted, so the audio holds only the person's own voice.
In gallery views the debater's face is often not the largest on stage (in 105094 it was the
smallest of four), which is why each run starts from the face that matches the labelled tile.
Stage time from the stills: Brady 41 min of stretches in 11 classes (66 min of windows to read),
Watson 2 min in one class (5 min to read). Validation on 105094: 63 s kept of 78 s read.

The colour check had to grow:
- A plain saturated-share rule catches large reaction overlays.
- `overlay_dot` catches small bright dots (60-3000 px, round). The 24 frames that carry one are
  marked in the index (`flag-overlays`).
- A semi-transparent blue ring is still not detected.

Two classes (105147, 104615) were read before the cap and the muted audio existed. `fix`
brought them to the same format afterwards; it reads audio only.

**Result** (one recording at a time, 2 threads, about 80 minutes of reading for the 11 classes;
free disk never below 9 GB):

| | classes | runs | frames | minutes | blinks | runs with audio | speaking, usable* | median face width |
|---|---|---|---|---|---|---|---|---|
| Brady | 11 | 262 | 45,813 | 31.8 | 156 | 34 | 2.1 min in 7 classes | 105 px |
| Watson | 1 (104615) | 45 | 4,633 | 3.2 | 12 | 44 | 2.7 min | 233 px |

\* frames where he speaks, no other voice overlaps, no hand covers the mouth and no overlay is
present, in runs with audio.

Per class, Brady has 1,500-6,118 frames (105147: 17,108 before the cap). 50,446 frames, 408
MB. Brady's face is about 105 px wide on stage, so a 160 px autoencoder gains no detail for him
over about 105 px; Watson's crops are real 160 px. Hand over the mouth is flagged on 11-12% of
frames; leave those out of autoencoder training.

## Rung 3: not credible by Thursday

LoRA-adapting a lip-sync model on our own audio-visual bursts. Training code exists for
MuseTalk 1.5 (stages 1-2, no built-in LoRA: a peft wrapper on the UNet's attention would be
needed) and LatentSync (heavy, 512 px, SyncNet first); Wav2Lip could be fine-tuned whole.
The data is the obstacle, not the compute:
- single-speaker audio-visual material: about 7.6 min of Brady and 7.4 min of Watson, in 1.2 s
  bursts, faces 20-25 px wide in an 84 × 68 tile, upscaled ten-fold to the 256 px the models use;
- the supervision signal itself: frame by frame, mouth and sound correlate at r ≈ 0.04 here
  (section 3). An adapted model would learn the blur and compression, not better lips.
What would change it: continuous single-speaker video from the **main stage** (faces 105-141
px), 20-30 min per person at full frame rate with audio. The stage dataset (section 4b) has now
measured what exists. Usable speech on stage (his own voice only, no hand over the mouth) is:
- Watson: 2.7 min at 233 px, all in one class;
- Brady: 2.1 min at 105 px, spread over 7 classes.

LatentSync's own fine-tuning recipe:
- filters training clips by sync confidence (≥ 3, offset within 6 frames) and image quality;
- trains the motion modules and attention layers at learning rate 1e-5;
- needs about 30 GB of GPU memory at 256 px and 55 GB at 512 px.

With a tenth of the data an adaptation needs, and a few hours left, it would most likely learn
the compression rather than better lips. Recommendation: stop at rung 2 for the deadline. The
smallest experiment after the deadline is Watson only: fine-tune on 2.5 min and judge it on
held-out runs, by sync and its drop under shifted audio, against the unadapted model.

## 5. The composed video (`assemble.py`, `classroom.py`)

`--style classroom` (default, 1920 × 1080) redraws the class interface's layout, measured on
the owner's screenshot and on four redacted reference frames (`refframes.py`, below): black
page; top bar with a plain ring (ours), an invented session title and a close button; the strip
of eight 5:4 tiles, the first mirroring the professor's video with a star, then AI "students"
(ChatGPT, Claude, OLMo, Gemini, Grok, Ollama, Qwen; DeepSeek, Phi and Mistral only in chat) as
round avatars: **the owner's own images in `private/talk/assets/students/<name>.png` are used
when present** (contained whole on a light disc, or a dark disc for light marks, aspect kept),
else a coloured disc with initials drawn here; an amber AI banner across the top of the white
page; the debate topic as the poll question in a Georgia-like serif with running captions under
it; the two debaters as stacked 404 px squares (Brady-GPT on top), the face centre-cropped, name
centred at the bottom, a star for the professor, a warning triangle for a poor connection, the
blue bottom line on the active speaker, signal bars top left, the raised hand top right; the
gutter icons; the sidebar's Class Signals exactly as in class: nine signals in a 5 + 4 grid, each
a flat disc with a lighter vector glyph and a white count under it (smile green, sad amber,
pointing hand orange, thinking grey, laughing crimson / surprised blue, white heart red,
clapping teal, raised hand olive), then three outline-only meter tracks (green check, red x,
grey pie; a track fills with its share of the class) with their counts; Class Chat (short seeded
lines from the AI students) and the comment box; a countdown pill. Counts tick up when a signal
fires (it brightens for 0.6 s): from the script (`"react": [{"kind": "laugh", "at": 2.0}]`,
kinds smile, sad, point, think, laugh, wow, heart, clap, hand, and agree / disagree / unsure for
the meters), from `--react T:KIND`, when Brady-GPT's hand goes up (the raised-hand signal), and
from seeded, subtle class activity (on average 0.5 signals and 0.3 meter ticks per line). `--style call` keeps a generic dark call.
No interface pixels are copied and no product logo or wordmark is drawn by this code. Fonts:
Arial and Georgia from macOS (render only), Liberation Sans/Serif on Linux, DejaVu Sans for
the banner and glyphs.

**The gag** (on by default, all in the config): each debater has a connection level (bars 0-3,
colour by level; brady 2 orange, watson 1 red). Level 2: 12 fps (frames held), mild blur,
about one freeze a minute outside his own lines, a few block artefacts. Level 1: 8 fps, more
blur, freezes anywhere, more blocks, "Connection unstable" toasts. Level 3: none. Seeded: the
same script and seed give the same video. Audio is never degraded.

**Inputs.** The script (JSON lines `{speaker, text}`, optional `hand`, `react`, `face`), the
line WAVs (`--wav-dir` with voices' `AIGEN_line_<iii>_<person>.wav`), and per person a face
source: a folder of per-line clips (`*line_<iii>*`: `.npz` from rung 1 or 2, `.mp4`, or an
image) plus `*idle*<person>*`, or one placeholder file. Hands: `--hand T[:DUR]` or a line's
`"hand": true` (badge from 1.6 s before that line). Reactions: `--react T:KIND`. Layout,
students, chat, colours, bars, title and topic: `--config CONFIG.json` (the `layout` key takes
fractions of the frame).

**Long debates** (three segments of about ten turns, 7-9 minutes). Each segment has its own
poll question: a line's `"segment_title"` in the script, or `--topic-at LINE:TITLE` /
`--topic-at 125s:TITLE`, starts it (the captions do not carry the previous line across a
segment change). Rendering a 1080p minute takes about 35 s on the Mac, so an 8-minute debate is
rendered in parts, each a separate short run: `--part 1/4` ... `--part 4/4` (video only, the
frames already labelled), then `--join 4` concatenates them without re-encoding, adds the audio
and metadata, checks the result and deletes the parts. The plan is seeded, so parts match
exactly. Memory stays flat with length (one line's caption sprites are kept at a time).

**The final design: both methods at once** (owner, 15 Dec). In one video:
- The two big debater tiles show pretrained LatentSync on the real-video loops (guidance 2.0,
  20 steps, DeepCache).
- The first two strip tiles, professor first, show our fully-ours 96 px face of the same
  person at the same moment (`--strip-ours PERSON=strip.npz`). The students move one tile to
  the right, so the last one in the row (Qwen) becomes chat-only, like DeepSeek, Phi and
  Mistral.
- The strip tracks come from `talk.stage_a2f strip --plan PLAN`: codes per frame on the
  assembler's timeline, decoded while rendering.
- The strip face uses the same loop and the same clock as the big tile: at time T, loop frame
  floor(25 T) mod period of the topic segment's source. So the head pose and blinks of the two
  renderings match, and only the mouth and the image quality differ.
- The strip tile follows the connection's frame rate and freezes, like its big tile.

Two small tags sit just above the names, readable at 1080p but quiet:
- "pretrained lip-sync" on the big tiles: 13 px regular, near-white;
- "ours · 96 px PCA" on the two strip tiles: 12 px.

Both are configurable (`main_tag`, `strip_tag`). The amber AI banner is unchanged.

`--plan PLAN` makes the idle loops keep their planned periods. A lip-synced idle clip can come
out a frame short of its loop (767 of 768), which would otherwise drift by a frame every loop.

Long lines need nothing special:
- the pod's `rotated_input` continues round the loop for the whole line plus 1 s, so LatentSync
  never loops the video itself;
- the strip clock and the idle footage run round the loop too;
- the loops' wrap seams are no larger than an ordinary frame step: mean frame difference at the
  wrap is 1.2-1.4 for s1, s2 and Watson's loop, 6.2 for s3, whose 99th percentile frame step is
  16.

Strip tracks take about 5 s for an 8-minute debate, both people (0.6 GB, 12 MB per person). A
render costs about 30 s of Mac time per minute of video.

**Checks** (`verify`, run after every render): duration equals the audio track, the banner is
found in frames at five times across the clip, and the AI statement is in the metadata. A
sidecar `.json` records the timeline, events, settings and seed.

**Test renders** (`private/talk/video/`): `AIGEN_test_classroom.mp4` (replay placeholders),
`AIGEN_test_classroom_own.mp4` (rung 1 faces), both 26.7 s, all checks passing; 12-16 s to
render on the Mac, < 0.7 GB.

**Reference frames and an incident.** `refframes.py` reads single frames of class recordings
(opening polls) and redacts them in memory before anything is saved or viewed. Its first
version filled only the tiles listed in Pipeline 1's tile scan; on a frame where the scan had 5
of 10 tiles, four classmates' first names and avatars stayed visible in the one frame viewed.
All frames were deleted at once; the procedure now fills the whole strip band except the
professor's and Brady's tiles, fills the chat area, drops frames whose main area is not the
white poll page, and refuses to write unless the band is flat. Only four re-redacted frames and
their numbers are kept (`private/talk/ref/`).

## 6. Tests (`tests/`, 31, synthetic, 18 s)

`pytest talk/tests -q`: the ridge and the conv net recover a planted audio → "mouth" relation
(r > 0.8 / 0.7) and lose it when the audio is shifted by 0.3 s; the mouth subspace finds a planted
direction (|cos| > 0.95) and is orthonormal; window validity; the generator's frame count is
ceil(duration × 24) for odd durations and the written MP4 matches the audio; silence at the
silent activity level keeps the mouth still; idle motion has no mouth part; the assembler's
durations, gaps, banner in sampled frames, metadata and frame size in both styles; the square
tiles sit under the banner and inside the page; avatars keep dark and light marks visible; the
refusal to write into public code; segment poll questions and part-wise rendering joined into
one labelled file; burst-log audio discovery and its path fallback; box
smoothing; the rung 2 sync score finds a planted lag and drops when shifted; the crop follows
the face box; gentle motion stays within its bounds and moves only the head; previews are never
taken as sources; the stage helpers (box overlap, paced cap, overlay dot).

## 7. Commands, in order

From `pipeline3/`, `PY=../.venv/bin/python`, `OMP_NUM_THREADS=2` (the Mac is shared).

**Rung 1 and replay (Mac, minutes, < 1 GB):**
```
$PY -m talk.bursts status                       # bursts, audio, labels (2 s)
$PY -m talk.bursts build                        # crop cache, 18 s, 205 MB (rebuild when bursts change)
$PY -m talk.bursts codes --ae conv_k128         # 50 s
$PY -m talk.replay motion --ae conv_k128,pca_k128
$PY -m talk.replay video --ae conv_k128 --n 2   # labelled replay clips; swap_k128 --allow-partial later
$PY -m talk.a2f offset --ae conv_k128           # 5 s
$PY -m talk.a2f evaluate --ae conv_k128         # 3.2 min, 0.9 GB: the table in section 3
$PY -m talk.a2f fit --ae conv_k128 --epochs 4   # 21 s -> private/talk/a2f/conv_k128/model.pt
$PY -m talk.generate script --script S.jsonl --wav-dir DIR --out private/talk/own/NAME --display lanczos
$PY -m talk.generate score private/talk/own/NAME --wav-dir DIR
```

**Rung 2 (Mac, then pod; HOST, PORT of the pod):**
```
$PY -m talk.lipsync prep --pick brady=4,6 --pick watson=4,2      # done: sources + contact sheets
bash talk/pod/push.sh root@HOST PORT                             # code, locks, sources, smoke WAVs (16 MB)
ssh -p PORT root@HOST 'bash ~/p3t/code/talk/pod/setup.sh resolve'                    # 1 min, installs nothing
ssh -p PORT root@HOST 'setsid nohup bash ~/p3t/code/talk/pod/setup.sh > ~/p3t/logs/setup.log 2>&1 &'   # 25-40 min, ~20 GB
ssh -p PORT root@HOST 'GPU=1 LOCK=0 bash ~/p3t/code/talk/pod/run.sh check'
ssh -p PORT root@HOST 'GPU=1 LOCK=0 WAVS=smoke bash ~/p3t/code/talk/pod/run.sh smoke'    # one LatentSync item, 3-5 min
ssh -p PORT root@HOST 'GPU=1 LOCK=0 WAVS=smoke setsid nohup bash ~/p3t/code/talk/pod/run.sh all </dev/null >/dev/null 2>&1 &'   # 25-40 min
bash talk/pod/pull.sh root@HOST PORT
$PY -m talk.lipsync project --ae pca_k32,pca_k128,conv_k64,conv_k128 && $PY -m talk.lipsync score
# the debate, when voices has written it on the same pod: one background job, both people at once
ssh -p PORT root@HOST 'WAVS=debate WAVS_FROM=$HOME/p3v/out/voxcpm2/speak/<script> BRADY_SRC=<brady video_...> WATSON_SRC=<watson video_...> LOCK=0 setsid nohup bash ~/p3t/code/talk/pod/run.sh debate </dev/null >/dev/null 2>&1 &'
ssh -p PORT root@HOST 'bash ~/p3t/code/talk/pod/wipe.sh'         # after the last pull
```

**Stage data, stretches, loops, settings (Mac, then pod):**
```
$PY -m talk.stagedense plan                         # stretches per class from the stills
$PY -m talk.stagedense extract --class C            # one recording, 2 threads, 3-12 min; checks free disk
$PY -m talk.stagedense flag-overlays && $PY -m talk.stagedense summary
$PY -m talk.lipsync candidates --person brady --n 8 --min-s 10 --keep 1,2,4 --name choices_brady   # one sheet
$PY -m talk.lipsync loop --person brady --name loop_brady_s1 --parts "brady/105147/001244000:708:1428"
$PY -m talk.lipsync loop --person watson --name loop_watson_a --speaking --parts "watson/104615/004306500:37:229 ..."
bash talk/pod/push.sh root@HOST PORT                 # WHAT=sources: loops included
ssh -p PORT root@HOST 'BRADY_SRC=loop_brady_s1 WATSON_SRC=loop_watson_a WAVS=smoke_debate LOCK=0 bash ~/p3t/code/talk/pod/run.sh sweep'
bash talk/pod/pull.sh root@HOST PORT
$PY -m talk.lipsync sweep --folders F1,F2,... --labels base,s40,g2,g25,nodc
$PY -m talk.lipsync compare --folders F1,F2,... --labels base,s40,... --out private/talk/lipsync/AIGEN_sweep_brady.mp4
```

**The whole debate (one source per topic segment):**
```
$PY -m talk.assemble --script S.jsonl --wav-dir W \
    --sources brady=loop_brady_s1,loop_brady_s2,loop_brady_s3 --sources watson=loop_watson_a \
    --plan-out private/talk/lipsync/plan_S.json                  # no video: the pod's plan
WHAT="sources plan" PLAN_FILE=private/talk/lipsync/plan_S.json bash talk/pod/push.sh root@HOST PORT
ssh -p PORT root@HOST 'PLAN=plan_S.json WAVS=debate WAVS_FROM=$HOME/p3v/out/voxcpm2/speak/S LOCK=0 setsid nohup bash ~/p3t/code/talk/pod/run.sh debate </dev/null >/dev/null 2>&1 &'
bash talk/pod/pull.sh root@HOST PORT
# then the video in parts: --faces PERSON=<pulled debate folder>, --idle-segments PERSON=<the loops' clips>,
# --hands-file hand_cand_seed<S>.json; --part 1/4 ... --part 4/4, then --join 4
```

**The video (Mac):**
```
$PY -m talk.assemble --script S.jsonl --wav-dir private/voices/pod/out/voxcpm2/speak/S \
    --faces brady=private/talk/own/S --faces watson=private/talk/own/S \
    --topic "..." --out private/talk/video/AIGEN_debate.mp4         # or a rung 2 projected folder per person
# 7-9 minutes: the same arguments with --part 1/4 ... --part 4/4 (about 75 s each), then --join 4
$PY -m pytest talk/tests -q
```

## 8. Time and cost

| job | where | time | GPU memory |
|---|---|---|---|
| burst cache, codes, rung 1 evaluate + fit + generate | Mac, 2 threads | ~6 min in all | – |
| pod setup (downloads ~19 GB) | pod | 25-40 min | – |
| rung 2 smoke set (8 sources × 2 WAVs, LatentSync + MuseTalk) | pod | 25-40 min | ≤ 18 GB, one call at a time |
| rung 2 debate (~20 lines, one source per person) | pod | 20-40 min | ≤ 18 GB |
| projection + scores | Mac | a few minutes | – |
| final 8 min video (1080p) | Mac | 4 parts of ~75 s, join ~15 s | – |

On the already-running pod (shared with other jobs) rung 2 adds about 1.5-2 h of light use: a
few dollars at most at $6.20/h for both cards, ~$0 marginal; billed alone, ~$10-12.

## Files

| file | runs on | what |
|---|---|---|
| `common.py` | both | paths, the AI label, fonts, the autoencoder wrapper, clip reading, ffmpeg writing |
| `bursts.py` | Mac | burst table, audio discovery, crops with the AE rule, code cache |
| `replay.py` | Mac | replay clips (and swap), motion carried by each code |
| `a2f.py` | Mac (or pod) | features, mouth subspace, mean/ridge/conv/activity models, evaluation, fit |
| `generate.py` | Mac | rung 1 clips for a WAV or a script, display upscales, scores |
| `lipsync.py` | Mac | rung 2 sources (camera-off guard, stretches, seamless loops), projection through the autoencoder, scores, settings sweep |
| `stage_a2f.py` | Mac | rung 1 at stage resolution: stage codes, mouth projector, held-out evaluation, 96 px lines, comparison clip |
| `versus.py` | Mac | ours only vs pretrained vs pretrained through our autoencoder: one clip and the numbers |
| `stagedense.py` | Mac | every main-stage frame of each debater: checks, crops, audio, index; overlay flags; summary |
| `pins.py`, `pod/` | pod | pinned versions, lock files, push / setup / run / pull / wipe, the pod driver |
| `assemble.py`, `classroom.py` | Mac | the composed video, both styles, verification |
| `refframes.py` | Mac | redacted reference frames of the class interface (see the incident above) |
| `tests/` | Mac | 31 tests on invented signals and images |
