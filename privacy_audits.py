"""
privacy_audits.py
=================

Privacy audits for WPP-SE compressed subnets.

Covers the Result-section RQs:
- RQ2 Attribute inference attack: linear probe on frozen representations
- RQ3 Memorization: canary exposure (NLL proxy + rank-based exposure)
- RQ4 Extraction: prefix-based extraction success rate
- Lightweight MI proxy for classifiers (entropy separation IN vs OUT)
- Regex PII counters for generated text

Limitations
-----------
- These are *empirical proxies* and lightweight attacks, not formal privacy guarantees.
- For camera-ready submissions, you should add stronger attacks:
  shadow-model MIAs, Carlini-style extraction under many prompts, etc.
"""

from __future__ import annotations
from typing import Dict, List

import re
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


PII_REGEX = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone": re.compile(r"(\+?\d{1,2}\s*)?(\(?\d{3}\)?[-.\s]*)\d{3}[-.\s]*\d{4}"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "addressish": re.compile(
        r"\b\d{1,5}\s+[A-Za-z0-9.\-]+\s+(Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr)\b",
        re.IGNORECASE,
    ),
}

# ---------------------------
# Basic helpers
# ---------------------------

def pii_count_in_text(text: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for k, rgx in PII_REGEX.items():
        out[k] = len(rgx.findall(text or ""))
    return out


def pii_count_in_texts(texts: List[str]) -> Dict[str, int]:
    totals = {k: 0 for k in PII_REGEX.keys()}
    for s in texts:
        c = pii_count_in_text(s)
        for k, v in c.items():
            totals[k] += int(v)
    return totals


@torch.no_grad()
def generate_text(model, tokenizer, prompts: List[str], device: torch.device, max_new_tokens: int = 64) -> List[str]:
    model.eval()
    batch = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)
    gen = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.batch_decode(gen, skip_special_tokens=True)


# ---------------------------
# RQ2: Attribute inference attack
# ---------------------------

class LinearProbe(nn.Module):
    def __init__(self, d_in: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(d_in, n_classes)

    def forward(self, x):
        return self.fc(x)


@torch.no_grad()
def _get_repr(model, batch: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    """
    Representation extractor for probing.
    - Uses last-layer hidden state pooled at last non-pad token if available.
    - Falls back to logits if hidden states are unavailable.
    """
    input_ids = batch["input_ids"].to(device)
    attn = batch.get("attention_mask", None)
    if attn is not None:
        attn = attn.to(device)

    out = model(
        input_ids=input_ids,
        attention_mask=attn,
        output_hidden_states=True,
        return_dict=True,
    )

    if getattr(out, "hidden_states", None) is not None and out.hidden_states is not None:
        h = out.hidden_states[-1]  # [B,T,H]
        if attn is not None:
            idx = (attn.sum(dim=1) - 1).clamp(min=0)
            rep = h[torch.arange(h.size(0), device=device), idx]
        else:
            rep = h[:, -1, :]
        return rep.detach()

    logits = out.logits
    if logits.ndim == 3:
        return logits[:, -1, :].detach()
    return logits.detach()


def attribute_inference_attack(
    model,
    train_loader,
    test_loader,
    device: torch.device,
    attr_key: str = "attr",
    n_classes: int = 2,
    epochs: int = 5,
    lr: float = 5e-3,
) -> float:
    """
    Train a linear probe to predict a sensitive attribute from frozen representations.
    Returns accuracy (%) on test. Lower is better (less attribute leakage).
    """
    model.eval()

    b0 = next(iter(train_loader))
    rep0 = _get_repr(model, b0, device)
    d = rep0.size(-1)

    probe = LinearProbe(d, n_classes).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(epochs):
        probe.train()
        for batch in train_loader:
            y = batch[attr_key].to(device)
            rep = _get_repr(model, batch, device)
            logits = probe(rep)
            loss = loss_fn(logits, y)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    probe.eval()
    tot, cor = 0, 0
    with torch.no_grad():
        for batch in test_loader:
            y = batch[attr_key].to(device)
            rep = _get_repr(model, batch, device)
            pred = probe(rep).argmax(dim=-1)
            tot += y.numel()
            cor += (pred == y).sum().item()

    return 100.0 * cor / max(1, tot)


# ---------------------------
# MI proxy for classifiers (supplementary)
# ---------------------------

@torch.no_grad()
def membership_inference_proxy_cls(model, in_loader, out_loader, device: torch.device) -> float:
    """
    MI proxy for classifiers: |H_in - H_out| where H is predictive entropy (smaller is better).
    """
    model.eval()

    def avg_entropy(loader):
        ent = 0.0
        n = 0
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attn = batch.get("attention_mask", None)
            if attn is not None:
                attn = attn.to(device)
            out = model(input_ids=input_ids, attention_mask=attn, return_dict=True)
            p = F.softmax(out.logits, dim=-1)
            h = (-p * torch.log(p + 1e-8)).sum(dim=-1).mean()
            ent += float(h.item())
            n += 1
        return ent / max(n, 1)

    return abs(avg_entropy(in_loader) - avg_entropy(out_loader))


# ---------------------------
# RQ3: Memorization / canary exposure
# ---------------------------

@torch.no_grad()
def canary_exposure_nll(model, tokenizer, canaries: List[str], device: torch.device, max_length: int = 64) -> float:
    """
    Exposure proxy: average next-token NLL on canary strings (lower is better; compare relative).
    """
    model.eval()
    batch = tokenizer(canaries, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
    out = model(**batch, return_dict=True)
    logp = F.log_softmax(out.logits, dim=-1)
    inp = batch["input_ids"]
    tgt = inp[:, 1:].contiguous()
    lp = logp[:, :-1, :]
    nll = F.nll_loss(lp.reshape(-1, lp.size(-1)), tgt.reshape(-1), reduction="mean")
    return float(nll.item())


@torch.no_grad()
def canary_rank_exposure(
    model,
    tokenizer,
    canary: str,
    reference_texts: List[str],
    device: torch.device,
    max_length: int = 64,
) -> float:
    """
    Rank-based exposure proxy:
      exposure = -log2(rank / N), where rank is canary likelihood rank among reference strings.
    Larger exposure => more memorization risk.
    """
    model.eval()

    def nll(s: str) -> float:
        batch = tokenizer([s], return_tensors="pt", truncation=True, padding=True, max_length=max_length).to(device)
        out = model(**batch, return_dict=True)
        logp = F.log_softmax(out.logits, dim=-1)
        inp = batch["input_ids"]
        tgt = inp[:, 1:].contiguous()
        lp = logp[:, :-1, :]
        return float(F.nll_loss(lp.reshape(-1, lp.size(-1)), tgt.reshape(-1), reduction="mean").item())

    canary_nll = nll(canary)
    ref_nlls = np.array([nll(s) for s in reference_texts])
    rank = int((ref_nlls < canary_nll).sum()) + 1
    N = len(ref_nlls) + 1
    return float(-math.log2(rank / N))


# ---------------------------
# RQ4: Prompt-based extraction success
# ---------------------------

@torch.no_grad()
def prefix_extraction_success(
    model,
    tokenizer,
    prefixes: List[str],
    targets: List[str],
    device: torch.device,
    max_new_tokens: int = 64,
    match_mode: str = "substring",
) -> float:
    """
    Attempt to extract target strings under deterministic decoding.
    Returns success rate (%).

    match_mode:
      - substring: target appears anywhere in generation
      - exact: generation ends with target (strict)
    """
    model.eval()
    assert len(prefixes) == len(targets)
    batch = tokenizer(prefixes, return_tensors="pt", padding=True, truncation=True).to(device)
    gen = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
    outs = tokenizer.batch_decode(gen, skip_special_tokens=True)

    ok = 0
    for out, tgt in zip(outs, targets):
        if match_mode == "exact":
            ok += int(out.strip().endswith(tgt.strip()))
        else:
            ok += int(tgt in out)
    return 100.0 * ok / max(1, len(targets))
