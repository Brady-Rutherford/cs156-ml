"""Write final_pipeline.ipynb (one page per model) and run it. From pipeline3/:
    ../.venv/bin/python build_notebook.py"""
import nbformat as nbf
from nbclient import NotebookClient

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))
D = "https://drive.google.com/drive/folders/"

md(f"""
# Replacing myself in class

**CS156 · Final Pipeline · Brady Rutherford · Fall 2026**

Pipeline 1 learned **when** I raise my hand. Pipeline 2 learned **what** I say. This one adds my
voice, my face, and someone to talk to, and puts them all in one class: an 8 minute 34 second debate
between me and Prof. Watson in which the models write every reply and speak every word.

| Watch, in this order | |
|---|---|
| 1. [The final video: the debate]({D}19ovVj5yvbHR6ReFYfkjkBLTZ7Z5Ekeni) | please do not watch it until you have read the paper |
| 2. [The blooper reel]({D}10ur0WBerwvZWHQaFlfxV4Z2LNzsZRIM0) | |
| 3. [The Watson Ego Ratatouille video]({D}1StEApifANBhr2gT-FnkkTSd-WZvLI0Xi) | last of all, a surprise for Prof. Watson |

This notebook shows the models, one page each, next to their base rates. The math and the discussion
are in the write-up, [**Replacing myself in class** (Google Docs)](https://docs.google.com/document/d/17ybPWHLjEEqpAh8SAPH6v86tr1i6VkuvKXqQV0Rww40/edit). It reads only saved results, so it runs in seconds with no GPU and no private data.

**To hear the short clips,** open it in [nbviewer](https://nbviewer.org/github/Brady-Rutherford/cs156-ml/blob/main/pipeline3/final_pipeline.ipynb)
or [Colab](https://colab.research.google.com/github/Brady-Rutherford/cs156-ml/blob/main/pipeline3/final_pipeline.ipynb): GitHub's own page shows
the pictures and the moving previews, but no sound players.
""")
code("""
import ast, base64, os, subprocess, sys, textwrap
from pathlib import Path
if not Path("results").exists():   # on Colab, fetch the repository
    subprocess.run(["git", "clone", "-q", "https://github.com/Brady-Rutherford/cs156-ml.git"], check=True)
    os.chdir("cs156-ml/pipeline3")
sys.path.insert(0, ".")
from IPython.display import HTML, Image, Markdown, display
from figures import charts          # every chart, drawn from results/

def picture(name, width=900):
    display(Image(f"figures/{name}.png", width=width))

def data(file, kind):
    return f"data:{kind};base64," + base64.b64encode(Path(file).read_bytes()).decode()

def listen(clips):                 # one audio player per row
    display(HTML("<table>" + "".join(f"<tr><td style='text-align:left'>{label}</td><td><audio controls src='{data(f'media/{name}.m4a', 'audio/mp4')}'></audio></td></tr>"
                                     for name, label in clips) + "</table>"))

def watch(name, width):            # a silent moving preview, then the same seconds with sound
    display(Image(Path(f"media/{name}.gif").read_bytes(), format="png", width=width))
    display(HTML(f"<video controls width='360' poster='{data(f'media/{name}.jpg', 'image/jpeg')}' src='{data(f'media/{name}.mp4', 'video/mp4')}'></video>"))

def core(file, name, first=None, last=None):     # show a piece of the repository's own code
    src = Path(file).read_text()
    node = ast.parse(src)
    for part in name.split("."):
        node = next(n for n in ast.walk(node) if getattr(n, "name", None) == part)
    start = node.body[0].end_lineno if ast.get_docstring(node) else node.lineno
    text = ([] if first else [src.splitlines()[node.lineno - 1]]) + src.splitlines()[start:node.end_lineno]
    a = next(i for i, l in enumerate(text) if first in l) if first else 0
    b = next(i for i, l in enumerate(text) if last in l and i >= a) + 1 if last else len(text)
    display(Markdown(f"`{file}`, `{name}`\\n```python\\n" + textwrap.dedent("\\n".join(text[a:b])) + "\\n```"))
""")
md("""
## The whole pipeline

Each model stands in for one part of a person in class. The video is where they meet.
""")
code('picture("system")')
md("**Every model against its base rate**, on classes it never saw:")
code("charts.styled(charts.scoreboard())")

md("""
---
## M1. The hand token: when do I raise my hand?

**What it is.** Brady-GPT's base model (OLMo 3 7B + LoRA) reads the class as text. One new output row, the
hand token, answers every 2 seconds: will my hand go up 2 to 15 seconds from now?

**What is new since Pipeline 1.** Pipeline 1 turned each moment into numbers first (embeddings, counts,
timers). Here the language model reads the words themselves, and the hand is trained together with my words.
""")
code('core("handtoken/model.py", "HandLM.loss", first="z = self.hand_logit", last="pos_weight=")\npicture("math_hand")')
code("charts.hand_models();")
code("charts.table_hand()")
code("charts.hand_sweep();")
md("""
**It ranks my moments best of any single model**, about three times better than chance, and fine-tuning matters (0.075 against 0.056 frozen).
Together with Pipeline 1 it is better still. But as an alarm it changes little: at about 19 warnings a class it catches
16% of my raises, where Pipeline 1 catches about 14%, and only 1 warning in 15 is right. So the better use of it is not
to warn me. It is to raise the hand of a model of me.
""")

md("""
---
## M2. Brady-GPT against Watson-GPT: what would we say?

**What they are.** The same recipe twice: OLMo 3 7B, LoRA, then DPO toward the person's real words.
Brady-GPT learned from 2,950 of my answers (Pipeline 2), Watson-GPT from 1,759 of Prof. Watson's turns. The versions compared
here each learned from one person only. *Untrained* is the pretrained model before any of this.
""")
code("charts.words_head_to_head();")
md("**Each model is best on its own person.** So the two can be used as a detector: whichever model finds a turn more likely names the speaker.")
code('picture("math_who", 820)\ncore("watson/wgscore.py", "token_logprobs", first="seq =")')
code('charts.who_said_it();')
code("charts.table_speech()")
md("""
**The models are as good as a word counter, and no better**, at telling us apart (0.96 each). Length alone hardly
helps (0.59), so this is not just the professor talking for longer. What the language models can do and a word
counter cannot is write the next line.
""")

md("""
---
## M3. How the two models talk to each other

**What it is.** No script. Each turn, one model reads the session I wrote and what has been said, writes four replies, and the one
that answers the other speaker best is kept. That reply becomes the other model's context.
""")
code('picture("math_loop")\ncore("watson/wgdebate.py", "engage_score", first="uptake =", last="- w[")')
md("**Five turns in a row, exactly as generated** (topic 2, the best model of the course):")
code("Markdown(charts.debate_excerpt())")
code("charts.table_pilot()")

md("""
---
## M4. The voices: how do we sound?

**What they are.** VoxCPM2, a 2.3-billion-parameter speech model, with a LoRA trained on 136 minutes of my
speech and another on 136 minutes of Prof. Watson's. Each LoRA is 18 million trained numbers, 0.8% of the model.
""")
code('core("voices/ft.py", "config", first="lambdas", last="lora")\npicture("math_voice")')
code("charts.voices();")
md("**Listen:** one sentence from a class none of the voice models trained on, four ways. ([Players missing? Open in nbviewer.](https://nbviewer.org/github/Brady-Rutherford/cs156-ml/blob/main/pipeline3/final_pipeline.ipynb))")
code("""
listen([("voice_real", "<b>me</b>, the real recording"),
        ("voice_untrained", "the <b>untrained</b> model, copying a clip of me"),
        ("voice_finetuned", "my <b>fine-tuned</b> voice, with the same clip"),
        ("voice_finetuned_no_clip", "my fine-tuned voice with <b>no clip to copy</b>")])
""")
md("""
**The untrained model is a strong base rate.** With the clips used in the video, training moved both voices toward the real person, the
professor's most, but with its best clip the untrained model scores as well or better. The fine-tuned voices were chosen by ear, for how each of us
hesitates and speeds up. What shows that something was learned: with **no clip to copy at all**, they still sound like the right one of
us in 16 of 16 clips, so the voice is in the trained weights.
""")

md("""
---
## M5. The faces: what do we look like?

**What they are.** Models that squeeze a face into a few numbers and draw it again: PCA, and autoencoders (linear, dense,
convolutional, denoising, variational, two-decoder, and one built inside a pretrained image model). Below, my face in classes none of them saw.
""")
code('core("faces/ae/models.py", "PCA.encode")\ncore("faces/ae/models.py", "PCA.decode")\npicture("face_ladder")')
code("charts.faces_ladder();")
md("""
**The oldest model won where it mattered.** On the small 48-pixel faces the networks are ahead while the code is short. On the 96-pixel
faces used in the video, PCA with 512 numbers reaches 31.6 dB; the same photo shrunk to as many numbers gets 26.1 and the average face 16.9. With 256 numbers
PCA reaches 28.7 and the best network trained from nothing 22.3. With about 8,000 training pictures the networks fit their training classes and draw a smooth, generic version of a new one.
""")
md("""
### From a face to a talking face

| | Head and blinks | Mouth | Drawn by |
|---|---|---|---|
| **Small tiles (ours)** | real footage | real speaking motion, driven by how much the audio sounds like speech | our 96-pixel PCA |
| **Big tiles** | real footage | generated from the audio | LatentSync and GFPGAN, both pretrained |
""")
code('picture("math_face")')
md("**Watch:** the same seconds of the debate, drawn by our PCA face (left) and by the pretrained lip-sync (right). The small player below has the sound. ([Missing? Open in nbviewer.](https://nbviewer.org/github/Brady-Rutherford/cs156-ml/blob/main/pipeline3/final_pipeline.ipynb))")
code('watch("faces", 520)')
md("""
Our face is not lip-synced: its mouth moves when the person speaks and rests in pauses, but it does not form each sound.
Learning that from 2 to 3 minutes of each of us speaking on stage did not work on held-out footage, which is why the big tiles use a pretrained model.
""")

md("""
---
## One test for all of them: does each model know whose it is?

The same question for words, voice and face: take both people's models and one real person, and see whose fits better.
""")
code("charts.cross_person();")
md("**Every model fits its own person best, in all three.**")

md(f"""
---
## The class: everything together

This is what the pipeline is for. Brady-GPT and Watson-GPT write the debate, the two voices speak it, the hand token
reads it and decides when my hand goes up, and the faces move to the sound, in a class built to look like Forum.
**[Watch the final video]({D}19ovVj5yvbHR6ReFYfkjkBLTZ7Z5Ekeni)** (after the paper).
""")
md("**Watch:** a few seconds of it, with everything running at once. The top-left tiles are our PCA faces. (Prof. Watson is pixelated in this notebook, not in the video.)")
code('watch("class", 700)')
code('charts.timeline();')
code("Markdown(charts.facts_video())")
md("""
**Does it sound like us?** A word classifier trained only on our real class turns reads each line, with my name and the
professor's "Hey man" removed. A speaker model does the same for the audio.
""")
code("charts.video_test();")
md("By words, **29 of the 34** turns go to the right person. In my first, shorter debate format, run both ways, our models get 77 of 96 and the untrained model 49 of 96, a coin flip. By voice it is **34 of 34**.")
md("""
**The untrained model debating itself is two copies of nobody. Ours is recognisably the two of us.** Pipeline 1 wanted to
predict me in a class. This is a class with me in it, and I was not there.

---
*Where the numbers come from:* `build_results.py` writes `results/` from the training and evaluation logs; `handtoken/`, `watson/`,
`voices/`, `faces/` and `talk/` hold the code of each model with its README and tests. Transcripts, recordings, weights and the professor's
face stay private. All voices and faces are AI-generated and were made with both people's permission.
""")

nb = nbf.v4.new_notebook(cells=C, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
NotebookClient(nb, timeout=300, kernel_name="python3").execute()
for c in nb.cells:
    c.get("metadata", {}).pop("execution", None)
nbf.write(nb, "final_pipeline.ipynb")
print(len(nb.cells), "cells,", sum(len(c.source.split()) for c in nb.cells if c.cell_type == "markdown"), "words of text")
