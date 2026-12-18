# Voices: Brady and Watson, cloned with an open model

This component turns each debate line of Brady-GPT and Watson-GPT into speech in that person's
voice.

> **Update, evening of 14 Dec.** After hearing the first clones, the owner judged Watson's good
> but Brady's wrong: "brady is sounding too indian right now". Brady is South African; Watson is
> American. The speaker-similarity scores did not show this. Since then, the main measurement is
> an **accent check** (section 7), the main goal is **keeping Brady's accent**, and there are two
> routes: cheap zero-shot variants plus a third model (section 8), and **fine-tuning on about
> 2 hours of his own speech** (section 9). Sections 1-6 describe the first version and still apply.

The first version has three stages:

1. **Clips (on the Mac).** Clean speech of each person is cut from the class recordings.
2. **Synthesis (on a GPU pod).** Two open zero-shot cloning models speak in those voices.
3. **Checks (on the same pod).** Speaker similarity and word error rate score the result, so the
   write-up can compare the two models with numbers.

**Consent.** Brady consents for himself. On 14 Dec 2026 the professor wrote that Brady may "clone
and reproduce whatever you need to make an accurate comparison".

**Use.** The results are for a class project that the same professor grades, and they stay
private. Every generated file is labelled as AI-generated (see [Labelling](#labelling)).

**Where things live.**
- This folder holds code only. It contains no audio, no class text and no names other than the
  two people's.
- Clips, transcripts, generated audio and scores live in `pipeline3/private/voices/`, which is
  git-ignored.

**Services.** No third-party speech or cloning service is used. The models run on the owner's
rented pod, and nothing is uploaded anywhere else.

```
class recordings (Forum, lowres) ─▶ extract_clips.py ─▶ private/voices/clips/ ─▶ push.sh ─▶ pod ~/p3v
Pipeline 1 tables (who spoke when)    ref + held-out WAVs, index                 │
                                                                 setup.sh ─ run.sh: refs ▸ smoke ▸ listen ▸ speak ▸ score
                                                                                 │
                                       private/voices/pod/ ◀─ pull.sh ◀──────────┘   (wipe.sh after)
```

## 1. Clips: `extract_clips.py`

### The selection rule

| Step | Rule | Number |
|---|---|---|
| Own speech: Brady | His own logged microphone events, in the main room, that carry words | `role == me`, `room_main`, `word_bearing` |
| Own speech: Watson | His turns, inferred from the transcript (Forum never logs the professor's microphone) | `role == prof`, `inferred` |
| Trim | Each event or turn is trimmed at both ends, so a clip never uses a span's uncertain edge | 0.3 s |
| Nobody else | Remove every other voice event (any room, any role, logged or inferred), widened on both sides. For Brady this includes the professor's inferred turns. | margin 1.0 s (the CLI refuses < 0.5 s) |
| | Remove every word attributed to anyone else, widened the same way | 1.0 s |
| | Remove breakouts | Pipeline 1's segments |
| Clip shape | Group the person's own words into clips at pauses | words span 6-14 s, aiming at 9.5 s |
| | A clip starts after a pause and ends before one, measured against every word in the class | pause ≥ 0.2 s |
| | No long pause inside a clip | inner pause ≤ 1.5 s |
| | The cut may reach past the first and last word, but never touches a word outside the clip or a removed span | ≤ 0.5 s past the words, so a clip is 6-15 s |
| Transcript | Enough words | ≥ 12 words |
| | High mean word confidence | ≥ 0.90 |
| | Few low-confidence words | ≤ 10% of words below 0.6 |
| | Normal speaking rate (first word start to last word end) | 1.8-4.2 words/s, and 0.75-1.3× the person's median |
| | No masked name (`[name]`, `[me]`): the audio would hold a name the text lacks | none |
| Classes: Watson | CS156 section 13536 with the main room detected correctly. Not 104726, 105086, 105090 or 105147 (those ran in a second room). | 14 classes |
| Classes: Brady | First the same CS156 classes (same room and microphone as Watson), then his other classes of the same term (IL181.02) | 25 classes |
| Held out | Every 3rd class in preference order, counted from the 2nd, is held out. More classes are held out until they hold 2.5 candidates per clip needed. | ≥ 5 classes |
| | Held-out clips are spread round-robin over those classes | 10 clips |
| | The reference set comes only from the other classes | |
| Reference set | Filled class by class in preference order | ~3 min, ≥ 5 classes, ≤ 4 clips per class |

### Audio checks after cutting

ffmpeg seeks into the class's signed lowres URL and reads the audio track only (AAC 48 kHz). It
decodes to 48 kHz mono PCM in memory. The URL is refreshed every 2 minutes and is never printed.
Pipeline 1's clock is used: media time = master-clock time + the audio stream's start.

1. **Edges.** Each cut edge moves to the quietest 20 ms in its allowed window.
2. **Checks.** Every clip then has to pass all of these:

| Check | Pass if |
|---|---|
| Length after the cut | 6-15 s |
| Clipping | ≤ 0.05% of samples at full scale |
| Speech level | ≥ -45 dBFS |
| Cut edges | ≥ 20 dB below the clip's speech level. A cut inside a word or an untranscribed "um" fails. |
| SNR with the noise gate open | ≥ 15 dB |
| Speech continues | ≥ 80% of 1 s windows active; no silence over 1.6 s |
| Energy follows the transcript's word times | correlation ≥ 0.1 at zero lag (a gross alignment check) |

Then come two voice checks that need no model. Both use MFCC statistics: the mean and spread of
19 cepstral coefficients over active frames.

1. **Within each person.** A clip, or its worst 3 s window, that is far from the person's other
   clips is dropped. The threshold is robust z > 3.5 for a clip and > 4 for a window.
2. **Brady against Watson.** A logistic regression is trained leave-one-class-out, so each clip
   is judged by a model that never saw its class. A clip scored as the other person is dropped.

These checks are crude, because channel and content leak into MFCCs. The pod repeats them with a
real speaker-verification model (`checks refs`).

**Ranking.** Among clips that pass every check, the order is SNR with the gate open (capped at
35 dB), then transcript confidence.

**Two SNRs are reported.**
- `snr_db` is the estimate from the quietest frames, as specified. Forum's audio is noise-gated,
  so pauses are near digital silence and this reads 35-74 dB.
- `snr_open_db` uses only frames where the gate is open. It is closer to the noise heard under
  speech, and it is the one used for ranking.

**Why 24 kHz mono, 16-bit WAV.**
- Both models work at 24 kHz or take any rate and resample.
- The source is AAC at about 108 kbps. Above 12 kHz there is at most 0.4% of a clip's power
  (`hf_share_12k`), and 99% of the power sits below 1.6-11 kHz (`rolloff99_hz`). 48 kHz would
  double the size and add nothing.

**The index.** `clips/index.parquet` and `index.jsonl` (private) hold, per clip:
- class id, cut start and end on the class clock, duration;
- words, mean confidence, speaking rate;
- every quality number above;
- the voice-check scores (`voice_z`, `window_z`, `p_watson`);
- the transcript text, which is the reference text the cloning models need.

The pod gets a slimmer index (`export`). It has no class ids, times or quality columns.

**Re-check of the single-speaker rule.** `check` recomputes, from the tables, each written clip's
distance to the nearest other speaker's event or word.

### Result (run of 14 Dec 2026, 158 s, one process, peak 525 MB, 26 MB written)

| Set | Clips | Minutes | Classes | Clip length | Mean word confidence | SNR (gate open) |
|---|---|---|---|---|---|---|
| Brady, reference | 17 | 3.18 | 7 (all CS156) | 8.6-14.6 s | 0.912-0.991 | 22-44 dB |
| Brady, held out | 10 | 1.91 | 6 (CS156 and IL181.02) | 7.8-14.2 s | 0.933-0.979 | 37-44 dB |
| Watson, reference | 21 | 3.06 | 9 | 6.5-13.3 s | 0.988-0.999 | 29-51 dB |
| Watson, held out | 10 | 1.35 | 5 | 6.6-10.7 s | 0.992-0.999 | 35-48 dB |

**Other numbers from this run.**
- **Distance from other speakers.** Every written clip is at least 1.01 s from any other
  speaker's event or word; the median distance is 16 s. No clip holds an untranscribed own word.
- **Levels.** Speech sits at -19 to -10 dBFS and peaks reach 0 dBFS. At most 0.008% of samples
  are clipped.
- **Brady-vs-Watson check.** Accuracy was 0.92 over the 103 clips that passed the audio checks;
  the 8 it got wrong were dropped. On the kept clips it is 1.00.

**What was dropped.**

| | Candidates | Cut | Cut inside speech | Energy off | Long silence | Voice outlier | Who-check | Passed, not needed |
|---|---|---|---|---|---|---|---|---|
| Brady | 91 | 56 | 3 | 3 | 0 | 1 | 3 | 19 |
| Watson | 743 | 57 | 1 | 0 | 2 | 0 | 5 | 18 |

**Brady is the bottleneck.** His CS156 classes hold only 21 candidate clips, about 230 s. Watson
has far more material than needed.

### Commands (Mac, from the repo root)

```
.venv/bin/python pipeline3/voices/extract_clips.py plan     # counts only: candidates, classes, the split
.venv/bin/python pipeline3/voices/extract_clips.py cut      # both people, ~2-3 min, < 1 GB
.venv/bin/python pipeline3/voices/extract_clips.py check    # re-reads the files; numbers only
```

The Forum cookie is loaded the way Pipeline 1 loads it (`pipeline1/.env`), and goes only to
forum.minerva.edu through `ForumClient`. Output is counts, durations and scores only: no
transcript text, no URLs.

## 2. The two cloning models

I checked the open zero-shot cloning models on 14 Dec 2026 (sources below) and chose two:

| | **VoxCPM2** (`voxcpm2`) | **Qwen3-TTS 1.7B Base** (`qwen3tts`) |
|---|---|---|
| Design | Tokenizer-free: a language model over continuous latents plus a local diffusion stage | Autoregressive language model over discrete 12 Hz codec tokens |
| Size | 2.3B parameters | 1.9B parameters |
| Licence | Apache-2.0 (code and weights) | Apache-2.0 (code and weights) |
| Maintained | Package 2.0.3, 11 May 2026; weights updated 9 Nov 2026 | Package 0.1.1, 6 Feb 2026; repo quiet since Mar 2026 |
| Pinned | `voxcpm==2.0.3`, `openbmb/VoxCPM2@7936080b…` | `qwen-tts==0.1.1` (pins transformers 4.57.3), `Qwen/Qwen3-TTS-12Hz-1.7B-Base@fd4b2543…` |
| Reference | Any WAV (16 kHz or more). Transcript optional; we pass it ("ultimate cloning": the clip is both the continuation prompt and the timbre reference). | Path, URL or array, resampled to 24 kHz; "3-second" cloning. Transcript required for full quality (otherwise x-vector only). |
| Output | 48 kHz | 24 kHz |
| GPU memory | ~8 GB (vendor figure) | ~6-8 GB (estimate; weights 3.9 GB in bf16) |
| Published, Seed-TTS-eval test-en (self-reported) | WER 1.84%, SIM 0.753 | WER 1.24%, SIM 0.717 |

**Why these two.**
- **Licences.** Both are open, with permissive licences for code and weights.
- **Fit.** Both fit far under a 16-24 GB card and install with plain pip on one torch version
  (2.8.0, CUDA 12.8 wheels).
- **Different architectures.** One is continuous, the other discrete-token, which makes the
  comparison meaningful.
- **Published scores.** Among the cleanly installable models, they have the best published
  English similarity (VoxCPM2) and intelligibility (Qwen3-TTS).
- **Same input.** Both get the same reference clip and transcript.

**Not chosen.**
- **Chatterbox** was retired in Aug 2026 (README) and pins torch 2.6.
- **F5-TTS v1** is active, but its weights are CC-BY-NC (fine for this use) and its published
  SIM is lower (~0.67). It is the natural third model if wanted.
- **XTTS-v2** uses the Coqui Public Model License, and Coqui closed.
- **CosyVoice 3** pins torch 2.3.1 / CUDA 12.1.
- **IndexTTS2** has its own licence and a uv-only install.
- **Higgs TTS 3 and Fish S2** are non-commercial and served only.
- **MegaTTS3** cannot encode new voices.
- **Kyutai TTS and VibeVoice** have no open cloning.

**Model settings.**
- **VoxCPM2:** cfg 2.0, 10 diffusion steps, its bad-case retry on, no text normalisation, no
  denoiser (`--denoise` tries its ZipEnhancer on the reference).
- **Qwen3-TTS:** bf16, SDPA attention, its default sampling, torch seeded per item.

**Text handling.** Text longer than 40 words is synthesised sentence by sentence and joined with
0.15 s gaps.

**Reference clip.** The same clip per person goes to both models. `checks refs` chooses it: the
unflagged 7-12 s reference clip whose speaker embedding is closest to the person's other
reference clips. Without that step, the clip with the best SNR is used. `--ref` overrides either.

Sources:
- VoxCPM: https://github.com/OpenBMB/VoxCPM, https://pypi.org/project/voxcpm/, https://huggingface.co/openbmb/VoxCPM2
- Qwen3-TTS: https://github.com/QwenLM/Qwen3-TTS, https://pypi.org/project/qwen-tts/, https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base
- Others:
  - https://github.com/resemble-ai/chatterbox
  - https://github.com/SWivid/F5-TTS
  - https://github.com/idiap/coqui-ai-TTS
  - https://github.com/QwenAudio/CosyVoice
  - https://github.com/index-tts/index-tts
  - https://github.com/bytedance/MegaTTS3

All pins are in `pins.py`.

## 3. Objective checks: `checks.py` (on the pod)

**Speaker similarity** is the cosine between speaker embeddings, on two scales.

| Scale | Model | Licence | Notes |
|---|---|---|---|
| `wavlm_large_sv` | Seed-TTS-eval's WavLM-large + ECAPA-TDNN | checkpoint CC-BY-SA-3.0 | The scale published SIM numbers use. Loaded with the open-tts-leaderboard scorer at a pinned commit; checksum verified. |
| `wavlm_base_plus_sv` | `microsoft/wavlm-base-plus-sv` | | Compressed scale: different speakers often score ~0.8 |

For each generated file the scores are:

| Score | Compared with |
|---|---|
| `sim_prompt` | the reference clip the model was given (Seed-TTS-eval's SIM) |
| `sim_heldout` | the mean over the person's 10 real held-out clips, all from other classes |
| `sim_same` | (listening set only) the real clip with the same words |
| `sim_other` | the other person's held-out clips |

Ceiling and floor, from `checks refs`:

| Bound | Measured as |
|---|---|
| Ceiling | real held-out clips against each other, and against the reference clips |
| Floor | Brady's held-out clips against Watson's |
| Comparable baseline | the real held-out clips themselves, scored like a model (the `real` rows) |

**Intelligibility.**
- Whisper large-v3 (Apache-2.0, pinned) transcribes the generated audio.
- WER against the input text is reported with two normalisers: plain (lower case, no
  punctuation) and Whisper's English normaliser.
- Whisper's WER on the real held-out clips (against Deepgram's transcripts) is the floor that
  comes from the classroom audio alone.

**Outputs.**
- `out/checks/summary.json` has the table per model × task × person.
- `scores.jsonl` has one row per file.
- `refs.json` has the per-clip consistency results, with flagged clips to listen to first.

## Labelling

Every generated file is labelled in five ways:

1. Its name starts with `AIGEN_`.
2. It carries RIFF INFO tags. `INAM` reads "[AI-GENERATED] …" and `ICMT` reads "AI-generated
   speech: a synthetic voice clone made for a CS156 class project. Not a real recording."
3. Every manifest row has `"ai_generated": true` and that label.
4. The combined debate track starts with an audible tone marker: two 180 ms beeps at 880 and
   1320 Hz, at -18 dBFS. `--marker-every-line` adds it to each line file too.
5. The video (stage G) burns in a visible label.

**Why a tone, not a spoken notice.** A spoken "this is AI-generated" would need a third voice,
and it is unclear whose. The tone is deterministic and cannot be confused with either person.

## 4. Commands, in order

**Mac:**
```
.venv/bin/python pipeline3/voices/extract_clips.py cut            # once (done 14 Dec)
cp DEBATE.jsonl pipeline3/private/voices/scripts/                  # {"speaker": "brady"|"watson", "text": ...} per line
bash pipeline3/voices/pod/push.sh root@HOST PORT                   # code, 58 clips, slim index, scripts -> ~/p3v
```

**Pod** (shared with the language-model jobs; everything stays under `~/p3v`):
```
bash ~/p3v/code/voices/pod/setup.sh                                # once: uv, 3 envs, ~14 GB of pinned weights, no token
tmux new -s voices
nvidia-smi                                                         # pick the card with room; we need < 10 GB
GPU=0 MODELS=fake CHECKS_FAKE=1 bash ~/p3v/code/voices/pod/run.sh all   # optional: plumbing dry run, no model, CPU
GPU=0 bash ~/p3v/code/voices/pod/run.sh all                        # refs, smoke, listen, score (both models)
GPU=0 SCRIPT=DEBATE.jsonl bash ~/p3v/code/voices/pod/run.sh speak  # the debate, both models
GPU=0 bash ~/p3v/code/voices/pod/run.sh score                      # scores again, now with the debate lines
```

**Mac:**
```
bash pipeline3/voices/pod/pull.sh root@HOST PORT                   # -> pipeline3/private/voices/pod/, checksums verified
ssh -p PORT root@HOST 'bash ~/p3v/code/voices/pod/wipe.sh'         # deletes ~/p3v only
```

**Settings.**

| Variable | Default | Meaning |
|---|---|---|
| `GPU` | 0 | the card, via `CUDA_VISIBLE_DEVICES` |
| `MAX_GPU_GB` | 20 | cap on each process's GPU memory; the measured peak goes into each `run.json` |
| `MODELS` | `"voxcpm2 qwen3tts"` | models to run |
| `N_LISTEN` | 5 | listening-set sentences per person |
| `FORCE` | unset | `FORCE=1` redoes files that exist; without it, steps resume |

### Commands added on 14 Dec (accent, variants, fine-tuning)

**Stage 1, zero-shot with the accent check:**
```
WHAT="code extra" bash pipeline3/voices/pod/push.sh root@HOST PORT
GPU=0 bash ~/p3v/code/voices/pod/setup_accent.sh        # ~9.3 GB of downloads, 5-15 min
bash ~/p3v/code/voices/pod/setup_ft.sh                  # a few MB
GPU=0 bash ~/p3v/code/voices/pod/run.sh extra           # Whisper transcripts of the quiet-room clips
GPU=0 bash ~/p3v/code/voices/pod/run.sh accent          # the gate: the instrument on real clips first
GPU=0 bash ~/p3v/code/voices/pod/run.sh stage1          # variants, score, accent: ~25-35 min
GPU=0 bash ~/p3v/code/voices/pod/setup_maskgct.sh       # optional third model
GPU=0 MODELS=maskgct bash ~/p3v/code/voices/pod/run.sh variants
bash pipeline3/voices/pod/pull.sh root@HOST PORT
.venv/bin/python pipeline3/voices/compare.py --person brady [--blind]
```

**Stage 2, fine-tuning:**
```
.venv/bin/python pipeline3/voices/extract_clips.py ft-plan && ... ft-cut && ... ft-finish   # done 14 Dec
WHAT="code ft" bash pipeline3/voices/pod/push.sh root@HOST PORT
PERSON=brady RUN=r1 GPU=0 bash ~/p3v/code/voices/pod/ft.sh prepare
PERSON=brady RUN=r1 GPU=0 MINUTES=45 bash ~/p3v/code/voices/pod/ft.sh loop       # in tmux; again to go on
PERSON=brady RUN=r1 bash ~/p3v/code/voices/pod/ft.sh status
bash pipeline3/voices/pod/pull.sh root@HOST PORT       # FT_WEIGHTS=r1/step_0000600 also fetches one LoRA
.venv/bin/python pipeline3/voices/compare.py --person brady --tags voxcpm2,voxcpm2-ft-r1-s000600,...
```

## 5. GPU, time and cost

**GPU and disk.**
- Any CUDA card with a driver ≥ 570 works: Ampere, Ada, Hopper or Blackwell, on torch 2.8 with
  CUDA 12.8.
- One process runs at a time and needs about 8 GB, so a shared 80-96 GB card has ample room.
- Disk on the pod: about 40 GB in total (three environments plus ~14 GB of weights).

**Time.** These are estimates, because nothing has run on a GPU yet.
- `setup.sh`: 20-30 min, mostly downloads.
- `run.sh all`: 10-20 min. Most of it is loading the models; the clips themselves take seconds.
  VoxCPM2 is reported at about 0.3× real time on an RTX 4090.
- The debate: a few minutes.

**Cost.**
- **On the pod already rented for the language models:** the voices add about 45-60 min of light
  use, so no separate machine and roughly $0 extra. If it were billed alone at the H100 rate
  Pipeline 2 used (~$2.36/h, Oct 2026), that is about $2-3.
- **On a small card of its own:** an L4 or A10-class card is enough, at ~$0.6-1.1/h on the
  usual clouds, so about $1 for an hour.
- **Modal** is no longer used for this project. The plan's earlier prices (T4/L4 $0.6-0.8/h, A10G
  ~$1.1/h) were not re-checked.

## 6. Limits, and what needs ears

**Source audio.** Classroom microphones go through Forum's noise gate and AAC at about 108 kbps.
- Pauses are gated to silence.
- Speech is limited to a few kHz of useful bandwidth.
- Peaks reach full scale.
- Cloned voices will copy some of this "conference call" sound.
- VoxCPM2's denoiser (`--denoise`) is an option. Denoising the reference can raise naturalness
  and lower measured similarity to the real (noisy) clips.

**Brady's material.** It is thin: 17 reference clips from 7 classes, and his CS156 classes yield
only about 230 s in total. Watson has far more than is used.

**Transcripts.** Deepgram drops fillers ("um"), so a reference transcript can miss a filler that
is in the audio. The quiet-edge check catches fillers at the clip ends, but not inside.

**Not verified without ears or a GPU.**
1. No clip has been listened to. The single-speaker rule, the margin re-check and two model-free
   voice checks make a classmate's voice unlikely, but **Brady should listen to all 58 clips**
   (9.5 minutes in total). Listen first to any clip that `checks refs` flags.
2. Whether each model installs and runs exactly as pinned. The APIs were read from the packages'
   READMEs and source, and the whole pipeline was dry-run with fake models (`MODELS=fake`).
3. How natural the clones sound. The scores measure similarity and intelligibility, not quality.

## 7. The accent check (`checks.py accent`, its own environment)

**Instrument.** Vox-Profile's narrow English accent classifier
(`tiantiaf/whisper-large-v3-narrow-accent@3a0e270a`, openrail; code
`tiantiaf0627/vox-profile-release@f4c9de59`, RAIL licence, no commercial use).
- It is a Whisper-large-v3 encoder with LoRA and a 16-way head, and it outputs a 256-d accent
  embedding.
- It has separate classes for South African, South Asia, North America and English (England).
  Its authors' confusion matrix puts 4% of South African clips in South Asia, and 0.6% the
  other way.
- Two research passes chose it (sources below). It runs in `~/p3v/envs/accent` with
  transformers 4.46.3, the version its wrapper was written for.

**First result on the real clips, 14 Dec (numbers only):**

| Real clips | Top class | Mass on South African / Indian / US / British |
|---|---|---|
| Watson (31) | North America 0.75 | 0.000 / 0.000 / 0.75 / 0.001 |
| Brady, classroom (27) | Germanic 0.34 (then English 0.31, Irish 0.20) | 0.013 / 0.000 / 0.09 / 0.31 |
| Brady, quiet room (16) | Germanic 0.69 (JS 0.27 from his classroom profile) | 0.067 / – / 0.045 / 0.044 |

- **The classifier never puts real Brady in its South African class.** So "probability of South
  African" cannot be the target. It does separate the two real speakers: posterior AUC 0.89
  (verdict "weak"), and leave-one-out accuracy 0.98 in its embedding space.
- **It registers what the owner heard.** VoxCPM2's first clones of Brady carry an Indian mass of
  0.10 (real: 0.0001). US rises from 0.09 to 0.19, and British falls from 0.31 to 0.03. Watson's
  clones stay on his profile.

**What is reported is therefore relative to the person's own real profile:**

| Measure | What it is |
|---|---|
| `js_matched` | JS divergence between the clones' mean posterior and the real profile recorded in the same condition as the reference: classroom held-out clips for classroom references, the quiet-room clips for `clean` references. The channel moves his profile a lot (Germanic 0.34 to 0.69). |
| `indian_drift`, `us_drift`, `british_drift` | Group mass of the clones minus the matched real profile |
| `emb_margin` | Mean cosine of the clones to his real accent-embedding centroid, minus to Watson's. Real held-out clips give the ceiling (0.17 for Brady). |
| `nn_same` | Share of clones whose nearest real clip in the accent embedding is his. Real held-out clips give the ceiling. |
| `retention` | Probability of the person's real top class. Kept for reference only, since his top class is not a South African one. |

**Gate.** Before any clone is judged, `run.sh accent` prints the real-clip profile, the
separation verdict, and a warning if the instrument calls real Brady South Asian.

**Caveats.**
- The embedding also carries voice and microphone, so a margin alone cannot separate accent
  from timbre. The Indian drift is the most specific signal, because the classifier rarely calls
  South African speech South Asian.
- TTS audio leans "Germanic" (per its model card), so clones are only ever compared with real
  clips.
- Per-utterance agreement between such metrics and human accent judgements is weak
  (ρ ≈ 0.1-0.3 in published studies). The owner's ears decide; the numbers track the direction.

**Do the numbers track listening?** On 14 Dec the owner heard the five VoxCPM2 settings for
Brady on two held-out sentences:

| Setting | Sentence 1 | Sentence 2 |
|---|---|---|
| default | bad | bad |
| `long` | as bad as the default | better than the default |
| `accent` (accent-picked reference) | **best**, slightly American | worse than `long` |
| `refonly` | no | good, some words more American |
| `cfg3` | unsure | "very Indian" |

Overall he said "2 and 3 seem better, but fine-tuning is definitely needed".
- His ears and the accent measures agree on which are worst: the default and `cfg3`, where the
  Indian drift is highest.
- Per-sentence numbers for these clips, to put next to his verdicts:
  `compare.py --person brady --numbers --tags voxcpm2,voxcpm2@long,voxcpm2@accent,voxcpm2@refonly,voxcpm2@cfg3`.
  It prints, for each clone, the JS to his real profile and the four group masses.
- Following this, **`accent+long` is Brady's working reference**: the clips with the best accent
  score, joined up to 30 s. `default` and `cfg3` are dropped for him.

**`accent` variant's reference.** The unflagged 7-12 s clip with the highest
1 - JS(clip, his classroom profile) - P(Indian) - P(US).

**Not built.** A second opinion from GenAID, a speaker-suppressed accent classifier with a
southern African class (SpeechBrain 0.5 era, would need a patch). Also not built: nearest-neighbour
retrieval against accent-labelled public speech, as a fallback if the classifier were unusable.
Candidate sets: VCTK's South African, Indian, American and English speakers via
`mteb/cstr-vctk-accent-mini` (1.6 GB), or the Speech Accent Archive, about 0.3 MB per speaker.

## 8. Zero-shot variants and a third model

`tts.py --variant` takes parts joined by `+`. The default is unchanged. Outputs go to
`out/<model>@<variant>/`, and every variant uses the same seeds as the default.

| Part | What it does | Basis |
|---|---|---|
| `long` | Joins reference clips up to 30 s (MaskGCT 15 s, F5-TTS 12 s), with 0.6 s of trailing silence | VoxCPM2 docs: "5 to 30 seconds is a practical range". No truncation in either model's code. |
| `accent` | The reference chosen by the accent score above | |
| `clean`, `clean+long` | The owner's quiet-room recording as reference (it falls back to the default for Watson) | |
| `refonly` (VoxCPM2) | Timbre reference only, no continuation prompt | The default "ultimate" mode is the one maintainers say carries accent (VoxCPM issue #321) |
| `promptonly`, `longref` (VoxCPM2) | Continuation only, or joined clips as timbre reference with the single clip as prompt | |
| `cfgX`, `stepsN` | Guidance and diffusion steps | VoxCPM2 1.0-3.0 typical; MaskGCT default 2.5 |
| `xvec` (Qwen3-TTS) | Speaker embedding only | In-context mode carries pronunciation (Qwen3-TTS issue #401) |
| `auto`, `cool` (Qwen3-TTS) | No language tag; sampling temperature 0.7 | |

**The accent listening set** (task `accent`) uses the same input for every variant:
- Brady's 5 held-out sentences (the same as `listen`);
- 3 neutral sentences rich in the vowels that mark South African English (TRAP/DRESS raising,
  the KIT split, BATH/START, NURSE, PRICE, non-rhotic R).

`compare.py` turns any set of results into one folder for listening. Each held-out sentence
plays the real clip, then each clone; each vowel set plays that variant's reference, then its
clones. A beep precedes every clone. The folder holds numbered `REAL_`/`AIGEN_` files, `cues.csv`
and one combined track that starts with the tone marker. `--blind` shuffles the order and writes
the key separately. Watson gets `long` on his 5 held-out sentences.

**Per-person settings.** `--variant working` means Brady `accent+long` and Watson default. It is
the default for the debate (`run.sh speak`, `SPEAK_VARIANT`). Any other pair is written
`--variant brady=X,watson=Y`; the two may differ in the reference only, not in the model's settings.

**Watson's "hey man".** His catchphrase opens some of Watson-GPT's turns.
- `extract_clips.py heyman` cuts clips that hold it near their start, under the same
  single-speaker rule, from his non-test CS156 classes. A clip may begin at the last pause up to
  4 s before the phrase, because Deepgram's word times rarely leave a pause right before it.
- **Only 1 reference clip of 6-12 s survives** (7.8 s); with a 4 s minimum (`--min-s 4`) there
  are 2. Of 37 occurrences, 21 fall in clean time, and most open a short turn that a student
  answers, so the clean span is short.
- `heyman` uses that clip as Watson's reference; `heyman+long` joins it with his other clips.
  Brady keeps his own reference in both.
- Task `heyman` synthesises 3 invented "Hey man, ..." sentences about machine learning.
- A listening-only set of 3 short real clips of him saying it (2.9-7.8 s) stays on the Mac.
  `compare.py --task heyman` plays those first.

**Third model: MaskGCT** (Amphion; code MIT at `26f68831`, weights `amphion/MaskGCT@265c6cef`,
CC-BY-NC-4.0, acceptable for private coursework). It was chosen on accent evidence:
- **Human accent-similarity ratings on VCTK,** which include South African speakers
  (CodecMOS-Accent, arXiv 2603.14328): MaskGCT 4.48, Vevo-TTS 4.35, VoiceStar 4.29,
  IndexTTS2 4.25, CosyVoice2 4.10, ground truth 4.68.
- **An Edinburgh study** (arXiv 2610.37912): MaskGCT beat F5-TTS on 3 of 4 accented voices.
- **Accent Analogy Guidance** (arXiv 2609.29123): F5-TTS carried the least reference accent.
- **The MaskGCT paper** (ICLR 2025): accent SMOS 4.38 against CosyVoice's 3.99 on L2-ARCTIC.

How MaskGCT runs here:
- It is prompted in context with the reference and its exact transcript, and keeps the prompt's
  speaking rate.
- The prompt plus the output must stay under 30 s, so text goes in chunks of at most 30 words.
- `setup_maskgct.sh` builds Python 3.10 with torch 2.5.1 and CUDA 12.4 wheels (they include the
  H100's sm_90) and Amphion's requirements.
- **Not run yet.** It is optional; if it fails to install, leave it out of `MODELS`.

## 9. Fine-tuning Brady (`ft_data.py` on the Mac, `ft.py` + `pod/ft.sh` on the pod)

**Data** (`extract_clips.py ft-plan | ft-cut | ft-status | ft-finish`, 14 Dec): the same
single-speaker rule and checks as section 1, with clips of 4-15 s.

| | |
|---|---|
| Classes searched | 118, the last two terms first (Sp26, F26), then F25 and Sp25 |
| Classes excluded | the 6 classes of the 10 test clips, never used |
| Kept | **138.8 min, 872 clips, 117 classes** |
| Train | 133.0 min, 838 clips, 112 classes |
| Validation | 5.8 min, 34 clips, 5 whole classes (5%) |
| By term | Sp26 74.5 min, F25 40.5, Sp25 14.4, F26 9.5 |
| Dropped from 955 candidates | 51 cut inside speech, 20 energy not following the words, 1 clipping, 1 speech not continuing, 8 voice outliers, 2 Brady-vs-Watson |
| Margin re-check | every clip at least 1.01 s from any other speaker (recomputed from the tables), no untranscribed own words |
| Cost on the Mac | 23 min wall, one process, < 600 MB; 383 MB of WAV under `private/voices/ft/brady/` |

How the audio was fetched:
- A class with 6 or more clips has its audio track fetched once (stream copy), cut locally, then
  deleted. Smaller classes are cut by seeking.
- The first downloaded class is checked against the URL's clock (< 20 ms apart).
- Signed URLs and the cookie never leave the Mac.

**The quiet-room recording** (`extra_ref.py`): 185 s cut at pauses (energy-based) into 16 clips
of 8.8-12.7 s. The pod transcribes them with the pinned Whisper (`run.sh extra`). They go into
training only, marked `source=extra_ref`; `NO_EXTRA=1` leaves them out. They are also a `clean`
reference variant and a clean real baseline in the accent check. The owner's caveat stands: they
are clean but read self-consciously, so the classroom clips remain the target.

**Method: VoxCPM2 LoRA with the official trainer** (`scripts/train_voxcpm_finetune.py` and
`conf/voxcpm_v2/voxcpm_finetune_lora.yaml` at tag 2.0.3).

Why VoxCPM2:
- The trainer is official and maintained, under Apache-2.0, and needs about 20 GB of GPU memory.
- It resumes from `ckpt/latest` by itself, logs a validation loss, and saves on SIGINT.
- Its maintainers recommend LoRA on target-accent samples for a consistent accent (issue #285).

Why not the others:
- Qwen3-TTS's single-speaker fine-tuning has open label and alignment bugs (#371, #278, #399),
  and one report of an African-English fine-tune still sounding American (#134).
- F5-TTS fine-tuning wants hours of data (#910), and its zero-shot accent carry-over is the
  weakest of the three.

Settings, as the official YAML except where noted:
- LoRA on the LM and DiT, rank 32; learning rate 1e-4; warm-up 100; effective batch 16 (2 × 8).
- **1,500 steps** (about 29 epochs of the 133 min), with a checkpoint and a validation every
  150 steps.
- 40% of the training rows carry a `ref_audio` (another of his clips); the docs recommend
  30-50%.
- Sample rate 16 kHz. It must be 16 kHz: issue #202 got garbage output at 48 kHz.

**Time:** no H100 figure is published. Issue #272 reports 2,000 steps in about 15 min on an L4.
I estimate **5-15 min per 1,000 steps** on an H100; the first chunk measures it (`ft.log`).
1,500 steps plus about 10 evaluations at about 3 min each comes to roughly 30-60 min.

**The loop (`pod/ft.sh loop`):**
- It trains in 10-minute chunks. `timeout -s INT` stops each chunk, the trainer saves, and the
  next chunk resumes.
- After each chunk, every new checkpoint gets:
  - the accent listening set, synthesised with Brady's working reference `accent+long`
    (`FT_REF`). The newest checkpoint of each round is also synthesised with the old default
    reference, so the reference's effect and the fine-tune's effect can be told apart (column
    `ref`);
  - the accent check, then similarity and WER;
  - a row in `results.csv`: train and validation loss, accent JS, Indian/US/British drift,
    embedding margin, nearest-neighbour share, similarity, WER.
- `MINUTES` is a training budget kept across runs, so run `loop` again with a larger `MINUTES`
  to go on "until it sounds good".
- Flags never delete anything:
  - validation loss above its best for 2 checkpoints;
  - WER above the real clips' (0.089) + 0.05;
  - accent JS 0.05 above its best.
  A suggested checkpoint (the unflagged one with the lowest accent JS) is marked.
- Every GPU step takes `flock ~/.gpu-$GPU.lock`; `LOCK=0` skips it.

### Watson's fine-tune (the same recipe, 15 Dec)

**Data** (`extract_clips.py ft-plan | ft-cut | ft-finish --person watson`, into
`private/voices/ft/watson/`): the same single-speaker rule, checks and code as Brady's set. The
who-check is mirrored: a Brady-vs-Watson classifier with Brady's clips as the other class.

| | |
|---|---|
| Classes usable | **20**: CS156 9 + IL18102 11 |
| CS156, usable | 18 in Pipeline 1's tables, minus 4 with a mis-detected room (104726, 105086, 105090, 105147), minus the 5 classes of his held-out clips (104615, 104897, 105076, 105084, 105094) |
| IL18102, usable | all 11: each has professor turns and a calibrated clock |
| Left out | 7 CS156 classes recorded later. They are not in Pipeline 1's tables, so the rule cannot run on them with this code, and 3 of them have mis-detected rooms |
| Kept | **141.8 min, 913 clips, 20 classes** (CS156 57.0 min, IL18102 84.7) |
| Train | **136.0 min**, 877 clips, 19 classes, 2.7-8.1 min each (median 7.9) |
| Validation | **5.8 min**, 36 clips, 1 whole class (105078, 5%) |
| Matched to Brady | His model trained on 136.0 min (133.0 classroom + 2.9 quiet room) and validated on 5.8. Watson's 149.9 min that passed were trimmed to 136.0: from the class with the most minutes, the lowest SNR first (87 clips) |
| Dropped from 1,109 candidates | 41 cut inside speech, 32 energy not following the words, 7 speech not continuing, 5 long silences, 14 voice outliers, 10 Watson-vs-Brady |
| Who-check | mirrored, with Brady's 17 + 5 zero-shot clips as the other class: recall of Brady 1.00 |
| Margin re-check | every clip at least 1.01 s from any other speaker, no untranscribed own words |
| Clips | 4.1-14.6 s (median 9.3), word confidence ≥ 0.90 (median 0.976), open SNR 20-54 dB (median 39) |
| Cost on the Mac | about 30 min wall, one process. Six classes failed on a network outage and were rerun; two lost most clips to it and were cut again. 391 MB of WAV |

Caveat (true of Brady's set too): the zero-shot reference clips come from training classes and
are inside the training set. That includes the 7.8 s "hey man" clip and 16 of Brady's 17
references. Every evaluation sentence comes from held-out classes.

**Recipe:** the same as Brady's r1: LoRA rank 32, lr 1e-4, warm-up 100, a 1,500-step schedule,
batch 2 × 8, 40% of rows with a `ref_audio`. One difference: a checkpoint every **50** steps
(validation every 150), so step 650 exists directly. The loop stops at `STOP_AT=750`.

**How the two step-650s were reached.** Same schedule, two different paths:
- **Brady (`ft:r2:650`):** r1 saved every 150 steps (plus SIGINT saves at chunk ends: 407,
  557, 704). r2 is r1 resumed from its step-600 state with `save_interval` 50, which gave a
  checkpoint at 650.
- **Watson (`ft:r1:650`):** one uninterrupted schedule with `save_interval` 50 from the start.

On every resume the trainer restores its optimizer, scheduler and step (`optimizer.pth`,
`scheduler.pth`, `training_state.json`). So both 650s had 650 updates under the same
learning-rate schedule. The order of the data is not the same.

**Listening set per checkpoint** (`FT_EVAL_STEPS`, default for Watson 0, 300, 450, 550, 650,
750): his 5 held-out sentences + the 3 "hey man" lines, each with (a) the short `heyman`
reference and (b) the `long` reference (`FT_REF=heyman,long`). Step 0 is the base model through
the same code, i.e. zero-shot. `results.csv` gets, per step and reference:
- accent JS against his own real profile (North America 0.75) and the drifts;
- similarity and WER;
- whisper and breathiness: the same rules as `speak`, giving the number of whispered or breathy
  clips.

Tags: `voxcpm2-ft-watson-r1-s000650@heyman` (Brady's stay `voxcpm2-ft-r1-…`), and file suffix
`_ft_watson_r1`.

**Announced listening track** (Mac, `compare.py --announce`): per sentence,
- "Sentence N";
- then for each version a spoken label (macOS `say`, a system voice, not a clone), the clip and a
  beep;
- REAL first, wherever a real recording exists (the held-out sentences).

`cues.csv` lists every clip with its start time. The track is labelled AI-generated.

```bash
.venv/bin/python pipeline3/voices/compare.py --person watson --task accent --announce \
  --tags voxcpm2-ft-watson-r1-s000000@heyman,voxcpm2-ft-watson-r1-s000650@heyman,voxcpm2-ft-watson-r1-s000650@long \
  --labels "voxcpm2-ft-watson-r1-s000000@heyman=Zero-shot, short reference;voxcpm2-ft-watson-r1-s000650@heyman=Fine-tuned 650, short reference;voxcpm2-ft-watson-r1-s000650@long=Fine-tuned 650, long reference"
# -> private/voices/compare/watson_accent_announced/AIGEN_compare_watson_accent_announced.wav
```

In `speak`: `SPEAK_WATSON=ft:r1:650:heyman` (or `:long`, or `:heyman,long` for both among the
takes).

## 10. Offline and privacy on the pod

- **Offline flags.** After setup, every step runs with `HF_HUB_OFFLINE=1`,
  `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `GRADIO_ANALYTICS_ENABLED=False`,
  `DO_NOT_TRACK=1` and wandb disabled. The setup scripts opt back in with `P3V_ONLINE=1`.
- **Hub-id loads stay pinned.** Models that are loaded by hub id inside third-party code
  (Vox-Profile's Whisper, MaskGCT's w2v-BERT) are cached at pinned revisions, with `refs/main`
  pointed at them.
- **Not covered by the flags:** ModelScope (VoxCPM's denoiser), used only with `--denoise`.
- **Proof.** `NONET=1 run.sh STEP` runs a step without a network (`unshare -n`, needs root), so
  a library that tries to phone home fails loudly.
- **What goes to the pod.** `push.sh` sends only clips, their slim index and transcripts, the
  quiet-room cuts, the fine-tuning set, and the scripts. Never signed URLs, the cookie, Forum
  data or tables.

## 11. The debate, final (`debate.py`, `run.sh speak`)

**Voices, chosen by the owner by ear (14-15 Dec):**
- **Brady:** `ft:r2:650:accent+long`, the default. This is his fine-tuned VoxCPM2 LoRA (r2, step
  650) with the accent-picked long reference. Its weights are kept on the Mac in
  `private/voices/pod/runs/ft/brady/r2/ckpt/step_0000650/`.
  - Step 704 of r1 with the default reference is refused in code; it sounded "a little
    overfitted".
- **Watson:** VoxCPM2 zero-shot with the short "hey man" reference (`voxcpm2@heyman`, the 7.8 s
  clip). The owner asked for a "snappier hey man" and "no whispering". His own fine-tune:
  `SPEAK_WATSON=ft:r1:650:heyman`.

**Brady's checkpoint: ear against numbers.** The write-up should say that the ear decided.

| Step | Validation loss | Accent JS to his real profile (default / accent+long reference) | Owner |
|---|---|---|---|
| 0 | 1.125 | | |
| 150 | 1.060 | | |
| 300 | 1.036 | | |
| 407 | | 0.21 / 0.24, the lowest | "really good, shockingly even" at first |
| 450 | 1.107 | worse after 450 | |
| 557 | | worse | preferred on later sentences |
| 704 | | worse | default reference "starting to sound a little overfitted"; accent+long on par with 557 |

Both measures lean towards 407. The owner's final choice is between 557 and 704 with
`accent+long`. The full table is `runs/ft/brady/r1/results.csv`.

### Takes and the automatic pick

4 takes per line and voice, split over the voice's references: one reference gives 4 seeds, two
give 2 each. `SEEDS_BRADY` and `SEEDS_WATSON` set the seeds per reference.

A line without a passing take gets new seeds, round after round (`MAX_ROUNDS`, 3). After that the
step stops and lists the lines.

Every take is scored:
- **Text fidelity:** WER of Whisper large-v3 against the spoken text, with Whisper's normaliser.
- **Similarity:** WavLM-large similarity to the person's real held-out clips.
- **Voicing:** voiced share, HNR, the longest active-but-unvoiced run, the share of whisper-like
  runs, and the voicing of the first 2 s.
- **Speaking rate:** words per second of active speech.
- **Raw level** before normalisation.
- **Brady only:** accent JS distance to his real classroom profile, plus the Indian, US and
  British masses (Vox-Profile).
  - Without `~/p3v/envs/accent`, `run.sh speak` skips this and passes `--no-accent` to the pick,
    which then ranks Brady's takes without it.
  - Every other check still applies. The pick says so in its log.

**Pass:**
- WER ≤ 0.15.
- A plausible rate: 0.6-1.6× the person's real median.
- Not whispered or breathy. The whisper and breath thresholds come from the person's real clips:
  - a hard reject for an active-but-unvoiced run over max(0.35 s, his real p95 + 0.1 s), a
    whisper share over 0.10, voicing below his real p5 − 0.08, or HNR below his real p5 − 1 dB;
  - a breathy opening on "Hey man" lines;
  - within a line, a take 4 dB quieter than the line's loudest take with an HNR below his real
    median.

**Calibration (14 Dec, on the Mac):**
- None of the nine existing "hey man" takes has a whispered stretch. The longest unvoiced run is
  ≤ 0.24 s, against his real p95 of 0.25 s.
- The breathy rule picks out the two long-reference takes 1 and 3: 4-6 dB quieter, HNR 5.8 and
  5.2 dB against his real median of 6.1. It also picks out default-reference take 2.

**Rank:**
1. WER, in steps of 0.05.
2. Brady: accent JS, lower first. Watson: "snappy", i.e. rate up to 1.15× his real median, faster
   first; then HNR.
3. Similarity.

`OVERRIDE="12=take3"` picks a take by hand; `picks.csv` lists every take with its scores and why
it failed.

### Text spoken

The text is normalised lightly; no word is rewritten.
- Ellipses become a comma pause mid-line, or a full stop at the end.
- Immediate word repeats ("the the", "I I", "so so") are thinned to one, keeping intensifiers
  such as "very very". Transcript-style stutters make cloned speech sound broken and make the WER
  check ambiguous.
- `[name]`/`[me]` placeholders are dropped, never read out.
- The first letter is capitalised, and a final full stop is added where the line has no end mark.
- A line that opens with "hey man" becomes "Hey man, <rest of the same sentence>", so it is said
  briskly as an opener.
- A missing `forced_prefix` is put in front.

`python -m voices.debate text --script FILE` prints the counts of these changes.

### Output, in `~/p3v/out/speak/<script>/` (pulled to `private/voices/pod/out/speak/<script>/`)

| File | Contents |
|---|---|
| `AIGEN_line_<iii>_<speaker>.wav` | The chosen take. `iii` = the line's index in the script, from 0. Mono, 48 kHz, -20 LUFS for both voices. |
| `durations.json` | `{"<line>": seconds}` |
| `manifest.jsonl` | Line, speaker, turn, segment, text and text spoken, the take chosen and how, every score of that take, the AI-generated label |
| `picks.csv` | Every take, its scores, why it failed, which was chosen |
| `takes/` | Every take |
| `AIGEN_debate_<script>.wav` | All lines in order after the tone marker |

Every file is labelled AI-generated in its metadata.

### Voicing single lines again (a script edited after voicing)

```bash
# pod: only line 20; everything goes to ~/p3v/out/speak/<script>@revoice/
SCRIPT=debate_natural_seed2.jsonl REVOICE=20 bash ~/p3v/code/voices/pod/run.sh speak
# Mac
bash pipeline3/voices/pod/pull.sh user@HOST PORT
.venv/bin/python pipeline3/voices/debate.py merge --root pipeline3/private/voices/pod --script debate_natural_seed2
```

- **The pod part:** takes, scores and the pick run for the listed lines only.
  - Takes whose spoken text no longer matches the script are deleted first, so an edited line is
    voiced from scratch.
  - The other lines are not needed on the pod, so this works on a fresh pod.
- **`merge`** (Mac, no GPU, under a second) folds the picked line into the full folder:
  - the replaced line file and the old combined track go to `replaced/<time>/`;
  - `manifest.jsonl` and `durations.json` are updated (the line is marked `revoiced`);
  - `AIGEN_debate_<script>.wav` and `combined.json` are rebuilt from the 24 line files, with the
    same gap and marker.
  - Every other line keeps its chosen take, sample for sample.
- **Pulling is safe:** `pull.sh` never deletes on the Mac, and the full folder is never written
  on the pod.

## 12. A fresh pod (everything under `~/p3v` rebuilt from the Mac)

Nothing on the pod is needed from before; the Mac has all of it. Each `push.sh` part sends:
- `code`, `clips`, `extra`, `scripts`;
- `checks`: the earlier pod's reference choices (`chosen_refs.json`, `accent_refs.json`,
  `refs.json`). The references stay the same, so `refs` and `accent` need not run again;
- `ckpt`: LoRA checkpoints, person-aware (`CKPT="brady/r2/step_0000650"` goes to
  `~/p3v/runs/ft/brady/r2/ckpt/step_0000650/`). Weights and config only: enough to synthesise,
  not to resume training.

```bash
# Mac (1-3 min)
CKPT="brady/r2/step_0000650" bash pipeline3/voices/pod/push.sh root@HOST PORT
# pod: the two environments and pinned weights the debate needs (about 10-15 min)
ENVS="voxcpm eval" GPU=0 bash ~/p3v/code/voices/pod/setup.sh
# pod, optional: Brady's accent score in the pick (about 5-8 min more)
GPU=0 bash ~/p3v/code/voices/pod/setup_accent.sh
# pod: the debate (a 24-line debate about 10-15 min; one line about 3 min, mostly model loading)
SCRIPT=debate_natural_seed2.jsonl GPU=0 bash ~/p3v/code/voices/pod/run.sh speak
# Mac
bash pipeline3/voices/pod/pull.sh root@HOST PORT
```

For fine-tuning, add `WHAT="code ft"` to the push and run `setup_ft.sh` before `ft.sh`.
`pull.sh` brings checkpoints back with `FT_WEIGHTS="watson/r1/step_0000650"`. The older
`r1/step_…` form still means Brady.

## Files

| File | Where it runs | What it does |
|---|---|---|
| `extract_clips.py` | Mac | zero-shot clips: selection, cutting, checks, index, export for the pod; `ft-*` commands |
| `ft_data.py` | Mac | each person's fine-tuning set (`--person`, resumable per class) |
| `extra_ref.py` | Mac | the person's own recordings, cut at pauses |
| `compare.py` | Mac | one listening folder from pulled results (optionally blind, or announced) |
| `debate.py` | pod (`merge`: Mac) | the final debate: takes, scores, automatic pick, outputs for the video; single lines again |
| `audio.py` | both | WAV with INFO tags, quality numbers, MFCCs, BS.1770 loudness, marker, combiner, WER |
| `tts.py` | pod (model envs) | backends `voxcpm2`, `qwen3tts`, `maskgct`, `fake`; tasks `smoke`, `listen`, `accent`, `heyman`, `speak`; variants and per-person settings |
| `checks.py` | pod (eval and accent envs) | `refs`, `score`, `accent`, `transcribe-extra` |
| `ft.py` | pod (voxcpm env) | LoRA fine-tuning: `prepare`, `train`, `synth`, `table` |
| `pins.py`, `fetch.py` | pod | package and weight pins; downloads without a token |
| `pod/` | Mac and pod | `push.sh`, `setup.sh`, `setup_accent.sh`, `setup_ft.sh`, `setup_maskgct.sh`, `run.sh`, `ft.sh`, `pull.sh`, `wipe.sh`, `env.sh` |
| `tests/` | Mac | 74 tests on synthetic tones, noise and invented event tables, including `ft.sh loop` end to end with a fake trainer (`pytest pipeline3/voices/tests`) |

Sources for sections 7-9:
- Vox-Profile: https://github.com/tiantiaf0627/vox-profile-release and https://huggingface.co/tiantiaf/whisper-large-v3-narrow-accent (arXiv 2505.14648)
- CodecMOS-Accent: https://arxiv.org/html/2603.14328v1
- https://arxiv.org/html/2610.37912
- https://arxiv.org/html/2609.29123
- MaskGCT: https://arxiv.org/html/2409.00750, https://github.com/open-mmlab/Amphion, https://huggingface.co/amphion/MaskGCT
- VoxCPM: https://voxcpm.readthedocs.io (usage guide, fine-tuning) and https://github.com/OpenBMB/VoxCPM issues #202, #272, #285, #321
- Qwen3-TTS: https://github.com/QwenLM/Qwen3-TTS issues #134, #401, and its `finetuning/` folder
- F5-TTS: https://github.com/SWivid/F5-TTS issue #910
