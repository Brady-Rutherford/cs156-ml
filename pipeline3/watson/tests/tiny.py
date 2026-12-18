"""A tiny world for the tests, laid out like the Modal Volume. Invented rows only; no network.

    python watson/tests/tiny.py ROOT          (the end-to-end tests run this in a subprocess)

ROOT/base                   a word-level tokenizer (67 tokens) and a tiny random OLMo 3 (2 layers,
                            width 32). Its logits are near uniform, so a sampled answer reaches the
                            end token within 256 tokens almost always, as SPIN's pairs need.
ROOT/data/watson/sft        rows in Watson-GPT's schema: train 24 (4 classes), val 8 (2), test 15 (5)
ROOT/data/brady             15 spoken test rows in Brady-GPT's schema, with their row numbers
ROOT/data/classmates        classmates' rows under "Answer as: a classmate" (train 12, val 6), as
                            podstage.py sends them for variant B
ROOT/fake_bg/data/sft       Brady-GPT-style test.jsonl (spoken rows at those numbers, written rows
                            between) and train.jsonl, for analyze.py
ROOT/adapters/<name>        random LoRA adapters standing in for Brady-GPT's four (dpobest-* sit on
                            the merged sft-*)
ROOT/runs/fixed/{sft,dpo}   random adapters standing in for a trained Watson-GPT (variant A)
ROOT/runs/fixedB/{sft,dpo}  the same for Watson-GPT variant B
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from watson import wglib  # noqa: E402

SPECIAL = ["<|endoftext|>", "<|pad|>", "[UNK]"]
PIECES = ["<|", "|>", "user", "assistant", "system", ":", ".", "?", ",", "-", "'"]
FIXED = ["Answer", "as", "Professor", "Watson", "Brady", "a", "classmate", "Class", "discussion", "in", "X101",
         "Session", "What", "do", "you", "say"] + [str(d) for d in range(10)]
WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau "
         "upsilon phi chi psi omega model data bias").split()


def tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(SPECIAL + PIECES + FIXED + WORDS)}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>", pad_token="<|pad|>",
                                   unk_token="[UNK]")


def tiny_model(path: Path, tok, seed=0):
    import torch
    from transformers import Olmo3Config, Olmo3ForCausalLM

    torch.manual_seed(seed)
    cfg = Olmo3Config(vocab_size=len(tok), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=2, intermediate_size=64, sliding_window=64, max_position_embeddings=4096,
                      initializer_range=0.02, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                      bos_token_id=None)
    Olmo3ForCausalLM(cfg).save_pretrained(path)
    tok.save_pretrained(path)


def row(rng, persona, class_id, k):
    tag = wglib.TAG_CLASSMATE if persona == "classmate" else wglib.TAGS[persona]
    ctx = " ".join(rng.choice(WORDS) for _ in range(rng.randint(12, 30)))
    content = f"{tag}\nClass discussion in X101 - Session {class_id % 10}\n\n{ctx}\n\nWhat do you say?"
    answer = " ".join(rng.choice(WORDS) for _ in range(rng.randint(18, 28))) + "."
    return {"prompt": [{"role": "user", "content": content}], "completion": [{"role": "assistant", "content": answer}],
            "source": "class_turn", "speaker": persona if persona == "watson" else "Brady", "class_id": class_id,
            "los": [], "grade": None, "grade_z": None}


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def random_adapter(base: Path, out: Path, seed: int, below: Path | None = None, scale=0.3):
    """A LoRA adapter with Brady-GPT's settings (common.LORA) and random B matrices (a fresh one
    would be a no-op), on the base or on the base with `below` merged in."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base)
    if below:
        model = PeftModel.from_pretrained(model, str(below)).merge_and_unload()
    pm = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
                                          target_modules="all-linear"))
    g = torch.Generator().manual_seed(seed)
    for n, p in pm.named_parameters():
        if "lora_B" in n:
            p.data = torch.randn(p.shape, generator=g) * scale
    pm.save_pretrained(out)


def build(root: Path):
    root = Path(root)
    tok = tokenizer()
    tiny_model(root / "base", tok)
    rng = random.Random(156)
    w = lambda classes, k: [row(rng, "watson", c, i) for c in classes for i in range(k)]  # noqa: E731
    sft = root / "data/watson/sft"
    write_jsonl(sft / "train.jsonl", w(range(1, 5), 6))
    write_jsonl(sft / "val.jsonl", w(range(5, 7), 4))
    write_jsonl(sft / "test.jsonl", w(range(7, 12), 3))
    # Brady's test file: a written answer between spoken ones, so the row numbers are not 0..n-1
    full, spoken = [], []
    for c in range(9, 14):
        for i in range(3):
            r = row(rng, "brady", c, i)
            spoken.append({**r, "row": len(full)})
            full.append(r)
            full.append({**row(rng, "brady", c, i), "source": "pcw"})
    write_jsonl(root / "data/brady/test_spoken.jsonl", spoken)
    write_jsonl(root / "fake_bg/data/sft/test.jsonl", full)
    write_jsonl(root / "fake_bg/data/sft/train.jsonl", [row(rng, "brady", c, i) for c in range(20, 26) for i in range(5)])
    write_jsonl(root / "data/classmates/train.jsonl", [row(rng, "classmate", c, i) for c in range(20, 24) for i in range(3)])
    write_jsonl(root / "data/classmates/val.jsonl", [row(rng, "classmate", c, i) for c in range(30, 32) for i in range(3)])
    base = root / "base"
    a = root / "adapters"
    random_adapter(base, a / "sft-B", 1)
    random_adapter(base, a / "dpobest-B", 2, below=a / "sft-B")
    random_adapter(base, a / "sft-A", 3)
    random_adapter(base, a / "dpobest-A", 4, below=a / "sft-A")
    r = root / "runs/fixed"
    random_adapter(base, r / "sft", 5)
    random_adapter(base, r / "dpo", 6, below=r / "sft")
    r = root / "runs/fixedB"
    random_adapter(base, r / "sft", 7)
    random_adapter(base, r / "dpo", 8, below=r / "sft")
    return root


if __name__ == "__main__":
    build(Path(sys.argv[1]))
    print("tiny world built")
