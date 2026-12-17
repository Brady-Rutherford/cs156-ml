"""A language model with a hand token.

The pretrained model reads a window of the class. Two things are read from it:

* **The hand score.** At the last token of each 2-second moment, a single new output row
  (the "hand token": a weight vector w and a bias b on the final hidden state h) gives
  z = w.h + b, and sigmoid(z) is the probability that my hand goes up 2 to 15 s later. It is
  trained with binary cross-entropy against Pipeline 1's label. A full new vocabulary entry
  would be scored through the softmax, where its probability competes with every word; a
  sigmoid on its own row asks only the yes/no question.
* **The next token**, as in any language model. It is trained with cross-entropy, weighted by
  who is speaking, so the model keeps learning how the class (and I) talk. The probability of
  the inline hand marker being the next token is kept as a second, "pure language model"
  score for comparison.

    loss = sum_i w_i * CE_i / sum_i w_i  +  lambda * mean_j BCE(z_j, y_j; pos_weight)

Only LoRA matrices (when used) and the hand row are trained.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class LossCfg:
    # language-model weight per token owner: struct, prof, student, me, pause, hand marker
    lm_weights: tuple = (0.1, 0.1, 0.3, 1.0, 0.0, 1.0)
    lam_hand: float = 5.0             # weight of the hand term
    pos_weight: float = 4.0           # positives are about 1 in 65 moments
    lam_lm: float = 1.0               # 0 turns the language-model term off (ablation)


def full_precision(device):
    """Switch mixed precision off for a block. Inside autocast a linear layer runs in bfloat16
    whatever its input, which would round the hand score to steps of about 1/32."""
    if device.type in ("cuda", "cpu"):
        return torch.autocast(device.type, enabled=False)
    return contextlib.nullcontext()


def split_lm(lm):
    """(causal LM, its body, its output layer), with or without a PEFT wrapper."""
    core = lm.get_base_model() if hasattr(lm, "get_base_model") else lm
    body = core.base_model
    assert body is not core, "this model has no separate body"
    return core, body, core.get_output_embeddings()


class HandLM(nn.Module):
    def __init__(self, lm, hand_token_id: int, *, head_layer: int = -1, prior: float = 0.015):
        super().__init__()
        self.lm = lm
        self.hand_token_id = int(hand_token_id)
        self.head_layer = int(head_layer)
        core, _, out = split_lm(lm)
        hidden = out.weight.shape[1]
        layers = [] if head_layer == -1 else [nn.LayerNorm(hidden)]   # mid layers are unnormalised
        row = nn.Linear(hidden, 1)
        nn.init.zeros_(row.weight)
        nn.init.constant_(row.bias, math.log(prior / (1 - prior)))
        self.hand = nn.Sequential(*layers, row)

    # ---- forward pieces

    def hidden(self, ids, mask):
        """(final hidden states, the states the hand row reads)."""
        _, body, _ = split_lm(self.lm)
        out = body(input_ids=ids, attention_mask=mask, use_cache=False,
                   output_hidden_states=self.head_layer != -1)
        h = out.last_hidden_state
        return h, (h if self.head_layer == -1 else out.hidden_states[self.head_layer])

    def hand_logit(self, h_head, b, pos):
        with full_precision(h_head.device):
            return self.hand(h_head[b, pos].float()).squeeze(-1)

    def marker_logprob(self, h, b, pos):
        """log P(next token = hand marker) at each position, in float32."""
        _, _, out = split_lm(self.lm)
        with full_precision(h.device):
            x = h[b, pos].float()
            parts = []
            for i in range(0, len(x), 256):                 # the vocabulary is large: go in slices
                logits = torch.nn.functional.linear(
                    x[i:i + 256], out.weight.float(),
                    None if out.bias is None else out.bias.float())
                parts.append(logits[:, self.hand_token_id] - torch.logsumexp(logits, dim=-1))
            return torch.cat(parts) if parts else x.new_zeros(0)

    def token_logits(self, h, b, pos):
        _, _, out = split_lm(self.lm)
        return out(h[b, pos]).float()

    # ---- training

    def loss(self, batch: dict, cfg: LossCfg) -> dict:
        h, hh = self.hidden(batch["ids"], batch["mask"])
        res = {}
        w = torch.tensor(cfg.lm_weights, device=h.device)[batch["lm_wclass"]]
        use = w > 0
        if cfg.lam_lm > 0 and bool(use.any()):
            logits = self.token_logits(h, batch["lm_b"][use], batch["lm_pos"][use])
            ce = F.cross_entropy(logits, batch["lm_tgt"][use], reduction="none")
            wu = w[use]
            res["lm"] = (ce * wu).sum() / wu.sum()
            me = batch["lm_wclass"][use] == 3
            res["lm_me"] = ce[me].mean().detach() if bool(me.any()) else None
        else:
            res["lm"], res["lm_me"] = h.new_zeros((), dtype=torch.float32), None
        c = batch["dec_counted"]
        if bool(c.any()):
            z = self.hand_logit(hh, batch["dec_b"][c], batch["dec_pos"][c])
            y = batch["dec_y"][c].float()
            res["hand"] = F.binary_cross_entropy_with_logits(
                z, y, pos_weight=torch.tensor(cfg.pos_weight, device=z.device))
        else:
            res["hand"] = sum(p.sum() for p in self.hand.parameters()) * 0.0
        res["loss"] = cfg.lam_lm * res["lm"] + cfg.lam_hand * res["hand"]
        res["n_dec"], res["n_lm"] = int(c.sum()), int(use.sum())
        return res

    # ---- scoring

    @torch.no_grad()
    def score(self, batch: dict) -> dict:
        """Per moment in the batch: the hand logit and log P(next token = hand marker)."""
        h, hh = self.hidden(batch["ids"], batch["mask"])
        b, pos = batch["dec_b"], batch["dec_pos"]
        if len(pos) == 0:
            e = np.zeros(0, np.float32)
            return {"z": e, "lp_now": e}
        z = self.hand_logit(hh, b, pos)
        lp = self.marker_logprob(h, b, pos)
        return {"z": z.float().cpu().numpy(), "lp_now": lp.float().cpu().numpy()}

    # ---- what is trained

    def trainable_state(self) -> dict:
        return {n: p.detach().cpu() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable(self, state: dict) -> None:
        own = dict(self.named_parameters())
        missing = [n for n in state if n not in own]
        assert not missing, f"unknown parameters: {missing[:3]}"
        with torch.no_grad():
            for n, v in state.items():
                own[n].copy_(v.to(own[n].device, own[n].dtype))


def to_device(batch: dict, device) -> dict:
    keep = ("ids", "mask", "lm_b", "lm_pos", "lm_tgt", "lm_wclass", "dec_b", "dec_pos",
            "dec_y", "dec_counted")
    out = dict(batch)
    for k in keep:
        out[k] = torch.as_tensor(batch[k], device=device)
    return out


def check_split(lm, ids) -> float:
    """Largest gap between the model's own logits and body -> output layer (should be ~0)."""
    core, body, out = split_lm(lm)
    with torch.no_grad():
        a = core(input_ids=ids).logits.float()
        b = out(body(input_ids=ids).last_hidden_state).float()
    return float((a - b).abs().max())


@dataclass
class ModelCfg:
    base: str = "allenai/Olmo-3-1025-7B"
    lora_r: int = 16                  # 0 = no LoRA: the pretrained model is frozen (probe)
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    head_layer: int = -1
    dtype: str = "bfloat16"
    grad_ckpt: bool = True
    train_all: bool = False           # train every weight (tiny from-scratch models in tests)
    extra: dict = field(default_factory=dict)


def build(cfg: ModelCfg, hand_token_id: int, prior: float, device) -> HandLM:
    """The pretrained model, LoRA on every linear layer of its body (as Brady-GPT), the hand row."""
    from transformers import AutoModelForCausalLM

    lm = AutoModelForCausalLM.from_pretrained(cfg.base, dtype=getattr(torch, cfg.dtype),
                                              **cfg.extra)
    for p in lm.parameters():
        p.requires_grad_(cfg.train_all)
    if cfg.lora_r > 0 and not cfg.train_all:
        from peft import LoraConfig, get_peft_model
        lm = get_peft_model(lm, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                                           lora_dropout=cfg.lora_dropout,
                                           target_modules="all-linear", task_type="CAUSAL_LM"))
        if cfg.grad_ckpt:
            lm.gradient_checkpointing_enable()
            lm.enable_input_require_grads()
    model = HandLM(lm, hand_token_id, head_layer=cfg.head_layer, prior=prior)
    return model.to(device)
