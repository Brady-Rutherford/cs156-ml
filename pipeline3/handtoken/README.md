# The hand token

**Question:** can a language model that reads the class as text say, at any moment, whether I am
about to raise my hand, and does it do better than Pipeline 1's model on the same moments?

Pipeline 1 turned each moment into numbers (sentence embeddings, speaker counts, timers) and
fed them to an MLP and a temporal conv net. Here the pretrained 7B model reads the transcript
itself. One new output row, the **hand token**, is read at the last token of every 2-second
moment. Its sigmoid is the probability that my hand goes up 2 to 15 seconds later: the same
label, the same moments and the same held-out classes as Pipeline 1.

## How it works

```
Pipeline 1 tables ──> stream.py ──> encode.py ──> chunks.py ──> model.py ──> score.py ──> evaluate.py
 (words, chat,        causal text    token ids,    4,096-token    LoRA + the    one score     same table as
  polls, hand)        of one class   one position  windows        hand row      per moment    Pipeline 2's
                                     per moment
```

1. **The stream** (`stream.py`). A class becomes one text in the order things became known:
   speaker lines, chat, polls, segment titles, a minute mark every 5 minutes, ` ✋` when my hand
   was confirmed up, and ` …` for every 2 seconds in which nothing arrived. Availability times
   are Pipeline 1's own (`oncue.causal`), so the text before a moment holds only what was known
   then. Call-on phrases are removed as in Pipeline 1.
2. **One position per moment** (`encode.py`). Each of Pipeline 1's 628,079 counted moments maps
   to the last token known at that time. All of them get a distinct position.
3. **Windows** (`chunks.py`). A window is the class header (course, outcomes, study guide, my
   pre-class work) plus 3,700 tokens of stream. Windows overlap by half and each owns only its
   newer half, so after the opening every moment is read with at least half a window (about
   12 minutes of class) before it. Training and scoring cut the class the same way.
4. **The model** (`model.py`). OLMo 3 7B with LoRA (rank 16, every linear layer of the body: the
   recipe of Brady-GPT) and the hand row on the final hidden state.

   ```
   loss = Σ w_i · CE(next token)_i / Σ w_i   +   λ · mean BCE(σ(w·h_j + b), y_j)
   ```

   The first term keeps it a language model, weighted by who speaks (mine 1, classmates 0.3,
   the professor 0.1). The second is the hand token. A second score comes for free: the
   probability that the next token is the inline ` ✋` marker ("now").
5. **Scores** (`score.py`, `evaluate.py`). One row per moment, joined to Pipeline 2's saved
   scores of Pipeline 1's models. The join fails unless both hold exactly the same moments.

## Design choices and where they come from

| Choice | Why | Source |
|---|---|---|
| A sigmoid row, not a new vocabulary token | LoRA on "all-linear" leaves the output layer frozen, and OLMo 3's input and output embeddings are untied, so a new token's output row would never train. Through the softmax its probability would also compete with every word. | [PEFT LoRA reference](https://huggingface.co/docs/peft/main/en/package_reference/lora), [OLMo 3 config](https://huggingface.co/allenai/Olmo-3-1025-7B/raw/main/config.json) |
| A head on the fine-tuned model | A LoRA-tuned LLM with a linear head beat audio features at turn-taking. In another task, probes on hidden states tracked the target better than token probabilities did. | [arXiv 2401.14717](https://arxiv.org/html/2401.14717v1), [arXiv 2304.13734](https://ar5iv.labs.arxiv.org/html/2304.13734) |
| The marker's next-token probability kept as a second score | It is TurnGPT's readout, so the two can be compared. | [Ekstedt & Skantze 2020](https://ar5iv.labs.arxiv.org/html/2010.10874) |
| A pause token every 2 s of silence | Text has no clock. Duplex dialogue models use fixed slices with an idle token. | [arXiv 2406.15718](https://arxiv.org/abs/2406.15718), [Moshi](https://arxiv.org/html/2410.00037) |
| The label is a window (2 to 15 s ahead), not the exact instant | Same as Pipeline 1; onset detectors and voice-activity projection also spread the target in time. | [VAP](https://ar5iv.labs.arxiv.org/html/2205.09812) |
| Mild positive weight (4), not 1/base rate | Heavy class weights fade or hurt ranking once a large network fits. | [Byrd & Lipton 2019](https://arxiv.org/abs/1812.03372) |
| Overlapping windows, loss on the newer half | Tokens early in a window have little history. | [Hugging Face: perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity) |
| Whole classes held out, paired resampling by class | Moments of one class are not independent. | [Berg-Kirkpatrick et al. 2012](https://aclanthology.org/D12-1091/) |

## Run it

Steps 1 to 3 and 7 run on the Mac, from `pipeline3/`. Steps 4 to 6 run on a rented GPU pod (one
card with 80 GB or more), reached over SSH.

```
1  ../.venv/bin/python -m handtoken.encode --out private/data/handtoken        # 446 classes, about 1 min
2  ../.venv/bin/python -m handtoken.split  --data private/data/handtoken --fold 0
3  ../.venv/bin/python -m pytest handtoken/tests -q                            # 16 tests, invented classes
4  bash handtoken/pod/push.sh user@HOST PORT                                   # code + token ids, about 30 MB
   ssh -p PORT user@HOST 'bash ~/p3/handtoken/pod/setup.sh'                    # venv + public base model
   ssh -p PORT user@HOST 'bash ~/p3/handtoken/pod/run.sh check'                # six real steps
5  ssh -p PORT user@HOST 'setsid nohup bash ~/p3/handtoken/pod/run.sh train </dev/null >>~/p3-run.log 2>&1 &'
6  bash handtoken/pod/pull.sh user@HOST PORT                                   # scores and logs, checksummed
7  ../.venv/bin/python -m handtoken.evaluate --run private/runs/fold0
```

The check in step 4 is the paid test before the real run: its log gives tokens per second and
peak GPU memory, and from those the time of step 5 (two epochs are about 19.7 million tokens).
Step 5 trains, then scores the validation and test classes. It stops cleanly at its time limit
and continues when started again. `run.sh probe` trains the frozen-model comparison.

`python -m handtoken.smoke --work DIR --tiny` runs the whole chain on invented classes with a
tiny model in about a minute, on any machine.

## What the tests check

- **Causality:** rebuilding a class from tables cut off at time t gives exactly the stream up to t.
- **Positions:** every counted moment has its own token; nothing known later sits before it.
- **Hand marker:** it never appears before a moment that is still waiting for that raise.
- **Windows:** every stream position is owned by exactly one window.
- **Model:** body plus output layer equals the model; the loss reaches the hand row; a planted
  cue is learned; an interrupted run continues to the same weights; every moment is scored once.

## Privacy

The streams use Pipeline 1's `text_norm` (lower case, no punctuation, names removed). What is
sent to the pod is token ids, labels and times. Nothing here prints or commits text; the
`private/` folder is git-ignored.
