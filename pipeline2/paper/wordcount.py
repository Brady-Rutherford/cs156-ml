"""Word count of paper.tex as Pipeline 1's paper counted it: Overview through Discussion, without
equations, figure titles and captions (and without the AI statement and references, which sit
outside the counted block). Writes wordcount.tex.

    cd pipeline2/paper && ../../.venv/bin/python wordcount.py

Number macros are replaced by their text from numbers.tex and the \\if... switches are resolved
the way LaTeX will resolve them, so the count is of what the PDF actually prints.
"""

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
tex = (HERE / "paper.tex").read_text()
num = (HERE / "numbers.tex").read_text()
body = tex.split("%%WC-BEGIN", 1)[1].split("%%WC-END", 1)[0]
body = re.sub(r"%%CAP-BEGIN.*?%%CAP-END", " ", body, flags=re.S)                    # figures, titles, captions
switches = dict(re.findall(r"\\(\w+?)(true|false)\n", num))
for name, state in switches.items():                                                 # \ifX ... \else ... \fi
    def pick(m, on=(state == "true")):
        return m.group(1) if on else m.group(2)
    body = re.sub(r"\\if%s\b(.*?)\\else\b(.*?)\\fi\b" % name, pick, body, flags=re.S)
body = re.sub(r"(?<!\\)%.*", "", body)                                               # comments
body = re.sub(r"\\\[.*?\\\]", " ", body, flags=re.S)                                 # display equations
body = re.sub(r"\\begin\{align\*?\}.*?\\end\{align\*?\}", " ", body, flags=re.S)
macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}\n", num))
for _ in range(3):                                                                   # clauses hold other macros' output
    body = re.sub(r"\\([A-Za-z]+)\b", lambda m: macros.get(m.group(1), m.group(0)), body)
body = re.sub(r"\\ensuremath\{([^{}]*)\}", r"\1", body)
body = re.sub(r"\$[^$]*\$", " x ", body)                                             # inline math: one token
body = re.sub(r"\\url\{[^{}]*\}", " link ", body)
body = re.sub(r"Figure~\\ref\{[^{}]*\}", "Figure 1", body)
body = re.sub(r"\\textcolor\{[^{}]*\}", "", body)
body = re.sub(r"\\[A-Za-z]+\*?(\[[^\]]*\])?", " ", body)                             # remaining commands, keep their text
body = body.replace("\\%", "%").replace("~", " ")
body = re.sub(r"[{}\\]", " ", body)
words = [w for w in body.split() if re.search(r"[A-Za-z0-9]", w)]
(HERE / "wordcount.tex").write_text("% Written by wordcount.py. Do not edit by hand.\n\\newcommand{\\WordCount}{" + f"{len(words):,}" + "}\n")
print(f"word count (Overview through Discussion, no equations or captions): {len(words):,}")
