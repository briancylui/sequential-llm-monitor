"""E0: do the local models really expose a correct next-token categorical law?

Checks: (1) probabilities sum to 1; (2) a batched, left-padded call gives the same law as a
single unpadded call; (3) empirical sampling frequency matches the reported probability;
(4) the HF `generate` sampler draws from that same law.
"""
import json
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from modelwatch.models import DEVICE, HFModel, NanoGPT

out = {}


def check(m, ctxs, n_samples=200000, label=""):
    lp = m.log_probs(ctxs)
    total = lp.exp().sum(-1)
    single = m.log_probs([ctxs[0]])
    pad_err = (lp[0] - single[0]).abs().max().item()
    p = single[0].exp().cpu().double()
    p = p / p.sum()
    x = torch.multinomial(p, n_samples, replacement=True)
    freq = torch.bincount(x, minlength=len(p)).double() / n_samples
    top = p.topk(5).indices
    res = {"sum_to_1_max_err": float((total - 1).abs().max()), "pad_vs_single_max_abs_logprob": pad_err,
           "top5_p": [round(float(p[i]), 4) for i in top], "top5_freq": [round(float(freq[i]), 4) for i in top],
           "tv_sample_vs_p": float(0.5 * (freq - p).abs().sum())}
    # time a realistic batch
    t = time.time()
    m.log_probs([ctxs[0]] * 48)
    m.log_probs([ctxs[0]] * 48)
    res["sec_per_batch48"] = (time.time() - t) / 2
    out[label] = res
    print(label, json.dumps(res), flush=True)


if len(sys.argv) > 1 and sys.argv[1] == "nano":
    stoi = {c: i for i, c in enumerate(torch.load("data/ckpt/vocab.pt")["chars"])}
    enc = lambda s: [stoi[c] for c in s]
    m = NanoGPT("data/ckpt/char_2000.pt")
    check(m, [enc("ROMEO:\nBut soft, what light"), enc("KING:\n")], label="nanoGPT char_2000")
else:
    tok = AutoTokenizer.from_pretrained("gpt2")
    enc = lambda s: tok(s).input_ids
    for repo in ["gpt2-medium", "distilgpt2", "gpt2"]:
        m = HFModel(repo)
        check(m, [enc("Question: Why is the sky blue?\nAnswer: The sky is blue because of the way"), enc("Hello")], label=repo)
        if repo == "gpt2-medium":
            ids = torch.tensor([enc("The capital of France is")], device=DEVICE)
            lp = m.log_probs(ids.tolist())[0].exp().cpu().double()
            lp /= lp.sum()
            n = 4000
            torch.manual_seed(0)
            draws = m.model.generate(ids.repeat(n, 1), do_sample=True, top_k=0, top_p=1.0, temperature=1.0,
                                     max_new_tokens=1, pad_token_id=50256)[:, -1].cpu()
            f = torch.bincount(draws, minlength=len(lp)).double() / n
            i = lp.topk(3).indices
            print("generate() freq vs p, top 3:", [(tok.decode(int(j)), round(float(f[j]), 3), round(float(lp[j]), 3)) for j in i], flush=True)
            out["generate_tv"] = float(0.5 * (f - lp).abs().sum())
    print(json.dumps(out)[:50])
