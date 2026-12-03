# Pipeline 2: Brady-GPT

CS156 Second Pipeline: a pretrained 7B language model (OLMo 3) fine-tuned with LoRA to answer
like me, then compared with Pipeline 1's hand-raise models. The write-up is the notebook.

- `brady_gpt_pipeline.ipynb`: the write-up, in the assignment's 11 sections, saved with outputs.
  Every equation is followed by a cell that runs it on made-up numbers. It reads only `results/`
  and `figures/`, so it runs in a fresh clone:
  `../.venv/bin/jupyter nbconvert --to notebook --execute --inplace brady_gpt_pipeline.ipynb`
- `results/`: aggregate numbers (no class text, names or ids), plus the example moments of
  section 9.4. Each table has a `source` column; `results/from_prose.csv` lists the few numbers
  that were not recomputed. `results/SCHEMA.md` describes the files that later runs add
  (`test_scores.json`, `like_check.json`, `cv_handraise.json`, `eye_test.json`).
- `build_results.py`: rebuilds the tables in `results/` from the private Brady-GPT logs and
  evaluation files (`~/ai_lab/experiments/brady-gpt`, or `$BRADY_GPT_DIR`):
  `../.venv/bin/python build_results.py`
- `build_examples.py`: draws the validation examples by a fixed rule and checks each one (name
  scan, copying check) before it is written to `results/examples.json`.
- `cv_handraise.py`: Pipeline 1's hand-raise models under 5-fold cross-validation (condition C6).
- `pod/`: the scripts for the test-set run on a rented GPU, and `pod/PREREG.md`, what was fixed
  before that run.
- `figures/pipeline_diagram.py`: draws `figures/pipeline.png`; the notebook redraws it on each run.
- `PLAN.md`, `QUESTIONS.md`: the plan and the questions asked along the way.

The training code is in [`ai_lab/experiments/brady-gpt`](https://github.com/Brady-Rutherford/ai_lab/tree/main/experiments/brady-gpt);
the reused data pipeline is [`pipeline1/`](../pipeline1/). The fine-tuned weights are private.
