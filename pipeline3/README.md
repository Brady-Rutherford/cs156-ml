# Final Pipeline: replacing myself in class

Two language models that write like me and like Prof. Watson, two voices fine-tuned on our recordings, our
faces, and a model that decides when my hand goes up, joined in one class: an 8 minute 34 second debate.

**Start here**

| | |
|---|---|
| The write-up | [`paper/paper.pdf`](paper/paper.pdf) |
| The models, one page each, against their base rates | [`final_pipeline.ipynb`](final_pipeline.ipynb) |
| The numbers behind both | [`results/`](results/), built by [`build_results.py`](build_results.py) |

The videos are linked at the top of the write-up. Please read it first.

**The code, one folder per model.** Each has a README with the method, the settings fixed beforehand and how to run it.

| Folder | What it is |
|---|---|
| [`handtoken/`](handtoken/README.md) | the hand token: OLMo 3 7B + LoRA with one new output row, against Pipeline 1's models |
| [`watson/`](watson/README.md) | Watson-GPT, the comparison with Brady-GPT, and the debate between them (`wgdebate.py`) |
| [`voices/`](voices/README.md) | the two fine-tuned voices (VoxCPM2 + LoRA) and how they are checked |
| [`faces/`](faces/README.md) | face pictures from the camera tiles, and the autoencoders in [`faces/ae/`](faces/ae/README.md) |
| [`talk/`](talk/README.md) | the talking faces, the lip-sync runs, and the class the video is set in |
| [`figures/`](figures/) | every chart (`charts.py`) and colour-coded math figure (`*.tex`) |
| [`media/`](media/) | the short clips in the notebook, my own voice and face only (`figures/media.py`) |
| [`paper/`](paper/) | the write-up: `content.py` is the text, `build.sh` makes the PDF and the Google Doc version |

**Run it.** `final_pipeline.ipynb` needs no GPU and no private data. The training ran on rented GPUs; each folder's
`pod/` holds the scripts. Tests: `../.venv/bin/python -m pytest handtoken talk voices faces -q` and `watson/tests/run.py`.

**What is not here.** Transcripts, class recordings, model weights, the full videos, and any picture or voice clip of Prof. Watson.
The models learned from class text that includes classmates' turns, so their weights stay private. Voices and faces
were made with both people's permission, and every generated video says that it is AI-generated.
