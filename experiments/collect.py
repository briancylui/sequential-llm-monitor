"""Collect paired traces. Usage: collect.py --pair {nano,gpt2,smol} --runs null alt chg b8 ...

Run names:  null  X~p                alt  X~q from token 0     chg  switch at --nu
            b8/b4 X~(p with 8/4-bit weights), alt slot = quantized p   mixE  turn-level mix with prob E
            tauX  X~q re-tempered by X (temperature-tuning attack; the alt slot is the tempered q)
            suffix _T0.7 changes temperature.
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import torch

from modelwatch import engine as E
from modelwatch.models import HFModel, NanoGPT, Tempered
from modelwatch.prompts import ALL_PROMPTS, CHAR_ALL

ap = argparse.ArgumentParser()
ap.add_argument("--pair", required=True)
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--streams", type=int, default=None)
ap.add_argument("--tokens", type=int, default=None)
ap.add_argument("--nu", type=int, default=None)
ap.add_argument("--window", type=int, default=128)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--suffix", default="")
a = ap.parse_args()

CK = "data/ckpt"
if a.pair == "nano":
    stoi = {c: i for i, c in enumerate(torch.load(f"{CK}/vocab.pt")["chars"])}
    openers = [(d, [stoi[c] for c in "\n\n" + p]) for d, p in CHAR_ALL]
    turns = E.Turns(openers, turn_len=200)
    mk = {"p": lambda b=None: NanoGPT(f"{CK}/char_2000.pt", "P", quant_bits=b),
          "q": lambda: NanoGPT(f"{CK}/char_1000.pt", "Q"),
          "s": lambda: NanoGPT(f"{CK}/char_500.pt", "S")}
    defaults = dict(streams=256, tokens=6000, nu=1500)
elif a.pair == "gpt2":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    openers = [(d, tok(f"\n\nQuestion: {p}\nAnswer:").input_ids) for d, p in ALL_PROMPTS]
    turns = E.Turns(openers, turn_len=48, eos={50256})
    mk = {"p": lambda b=None: HFModel("gpt2-medium", "P", a.window, quant_bits=b),
          "q": lambda: HFModel("gpt2", "Q", a.window),
          "s": lambda: HFModel("distilgpt2", "S", a.window)}
    defaults = dict(streams=32, tokens=1000, nu=250)
elif a.pair == "smol":
    from transformers import AutoTokenizer
    R = "HuggingFaceTB/SmolLM2-"
    tok = AutoTokenizer.from_pretrained(R + "360M-Instruct")
    end = tok.convert_tokens_to_ids("<|im_end|>")
    openers = [(d, tok(f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).input_ids)
               for d, p in ALL_PROMPTS]
    turns = E.Turns(openers, turn_len=64, eos={end})
    mk = {"p": lambda b=None: HFModel(R + "360M-Instruct", "P", a.window, quant_bits=b, pad_id=end),
          "q": lambda: HFModel(R + "135M-Instruct", "Q", a.window, pad_id=end),
          "s": lambda: HFModel(R + "135M", "S", a.window, pad_id=end)}
    defaults = dict(streams=32, tokens=1000, nu=250)
else:
    raise SystemExit("unknown pair")
B = a.streams or defaults["streams"]
L = a.tokens or defaults["tokens"]
nu = a.nu if a.nu is not None else defaults["nu"]

out = Path("data/traces")
out.mkdir(parents=True, exist_ok=True)
P, Q, S = mk["p"](), None, mk["s"]()
for name in a.runs:
    m = re.match(r"(.+?)(?:_T([\d.]+))?$", name)
    base, temp = m.group(1), float(m.group(2) or 1.0)
    if base.startswith("b"):
        alt = mk["p"](int(base[1:]))
    elif base.startswith("tau"):
        Q = Q or mk["q"]()
        alt = Tempered(Q, float(base[3:]))
    else:
        Q = Q or mk["q"]()
        alt = Q
    if base == "null":
        src = E.always("p")
    elif base == "alt" or base.startswith(("b", "tau")):
        src = E.always("q")
    elif base == "chg":
        src = E.change_at(nu)
    elif base.startswith("mix"):
        src = E.per_turn_mix(float(base[3:]))
    else:
        raise SystemExit(name)
    seed = a.seed + sum(map(ord, name))
    t0 = time.time()
    res = E.run(P, alt, S, turns, B, L, src, temperature=temp, seed=seed)
    np.savez_compressed(out / f"{a.pair}_{name}{a.suffix}.npz", **res)
    print(f"[{a.pair}/{name}] {B}x{L} in {time.time()-t0:.0f}s, mean KL(q||p)={res['kl_qp'].mean():.3f}, mean TV={res['tv'].mean():.3f}", flush=True)
