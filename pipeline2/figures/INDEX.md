# Figures of Pipeline 2

Built by `build_figure_pack.py`: it runs the notebook's own plotting cells (numbers 2.1 to 9.4), draws the additional
charts (A.*, and T.*, L.*, C.* once their result file exists) from `../results/`, and puts every figure on its own page of
`all_figures.pdf`. The drawings come from `pipeline_diagram.py` and the `math_*.tex` files (`tectonic`, then `topng.sh`).
Colours: `palette.py` / `palette.tex`. Charts have a `.png` and a vector `.pdf`; drawings a `.png`, `.pdf` and `.tex`.

| Figure | File | Title | From |
|---|---|---|---|
| 2.1 | `pipeline.png` | The pipeline | pipeline_diagram.py |
| 3.1 | `fig_3_1.png` | My examples by kind and split | notebook cell 12 |
| 5.1a | `math_lm.png` | How the pretrained model turns text into next-token probabilities | math_lm.tex (tectonic) |
| 5.1b | `math_block.png` | One transformer block of OLMo 3 | math_block.tex (tectonic) |
| 5.2 | `math_lora.png` | LoRA on one layer | math_lora.tex (tectonic) |
| 5.3 | `math_sft.png` | The fine-tuning loss | math_sft.tex (tectonic) |
| 5.4 | `math_dpo.png` | SPIN pairs and the DPO loss | math_dpo.tex (tectonic) |
| 6.1 | `math_voice.png` | The voice score | math_voice.tex (tectonic) |
| 7.1 | `fig_7_1.png` | Learning curves of the fine-tuning | notebook cell 71 |
| 7.2 | `fig_7_2.png` | The preference stage | notebook cell 73 |
| 7.3 | `fig_7_3.png` | Four DPO settings on the 1B, through the length gate | notebook cell 75 |
| 8.1 | `fig_8_1.png` | The test split | notebook cell 78 |
| 8.2 | `fig_8_2.png` | How the test answers read | notebook cell 80 |
| 8.3 | `fig_8_3.png` | Every model on my 986 validation answers | notebook cell 82 |
| 8.4 | `fig_8_4.png` | Paired differences on my 618 spoken validation answers | notebook cell 84 |
| 9.1 | `fig_9_1.png` | Four verbal habits: me, Brady-GPT and my classmates | notebook cell 96 |
| 9.2 | `fig_9_2.png` | Adding the class to the prompt | notebook cell 102 |
| 9.3 | `fig_9_3.png` | The hand-raise models, scored out-of-fold on every class | notebook cell 107 |
| 9.4 | `fig_9_4.png` | The "like" check | notebook cell 110 |
| A.1 | `fig_A_1.png` | The data behind Brady-GPT, by split | data_counts.csv |
| A.2 | `fig_A_2.png` | What the data preparation dropped or matched | data_filters.csv |
| A.3 | `fig_A_3.png` | The size of the fine-tune | lora_params.csv |
| A.4 | `fig_A_4.png` | What each fine-tuning run cost | runs.csv |
| A.5 | `fig_A_5.png` | All four fine-tuning runs on shared axes | learning_curves.csv |
| A.6 | `fig_A_6.png` | Token accuracy and the learning-rate schedule | learning_curves.csv |
| A.7 | `fig_A_7.png` | Inside the preference stage on the 1B | learning_curves.csv |
| A.8 | `fig_A_8.png` | Validation loss by kind of answer | validation_loss.csv |
| A.9 | `fig_A_9.png` | Model size against everything else | validation_loss.csv |
| A.10 | `fig_A_10.png` | Paired differences on validation, both scopes | validation_paired.csv |
| A.11 | `fig_A_11.png` | The four 7B models on my 618 spoken validation answers | four_models_spoken.csv |
| A.12 | `fig_A_12.png` | The length gate, every model that was checked | drift.csv |
| A.13 | `fig_A_13.png` | The memorization gate | memorization.csv |
| A.14 | `fig_A_14.png` | The copying check | regurgitation.csv |
| A.15 | `fig_A_15.png` | Does the voice score separate me from my classmates? | voice_auc.csv |
| A.16 | `fig_A_16.png` | Four verbal habits in spoken answers | habits.csv |
| A.17 | `fig_A_17.png` | The temperature test (40 held-out spoken asks) | temperature_test.csv |
| A.18 | `fig_A_18.png` | Adding the class to the prompt, by prompt length | context_by_length.csv |
| A.19 | `fig_A_19.png` | The context test: how the generated answers read | context_test.csv |
| A.20 | `fig_A_20.png` | Is the fast engine right on long prompts? | context_crosscheck.csv |
| A.21 | `fig_A_21.png` | Two numbers copied from the 3 November write-up | from_prose.csv (not recomputed) |
| T.1 | `fig_T_1.png` | Verbal habits on the test asks, every system | test_scores.json |
| T.2 | `fig_T_2.png` | How the test answers read, every system | test_scores.json |
| T.3 | `fig_T_3.png` | Two AUCs on the test set | test_scores.json |
| L.1 | `fig_L_1.png` | The "like" check | like_check.json |
| C.1 | `fig_C_1.png` | The hand-raise models, cross-validated | cv_handraise.json |

Shared: `palette.py`, `palette.tex` (the 11 semantic colours), `mathstyle.tex` (preamble of the math visuals), `topng.sh`.
