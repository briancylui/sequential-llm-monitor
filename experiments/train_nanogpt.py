"""Train a char-level nanoGPT on Shakespeare and save checkpoints along the way."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from modelwatch.models import DEVICE
from modelwatch.third_party.nanogpt_model import GPT, GPTConfig

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=4000)
ap.add_argument("--save", type=int, nargs="+", default=[250, 500, 1000, 2000, 4000])
ap.add_argument("--layer", type=int, default=4)
ap.add_argument("--embd", type=int, default=192)
ap.add_argument("--head", type=int, default=4)
ap.add_argument("--block", type=int, default=128)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--seed", type=int, default=1337)
ap.add_argument("--tag", default="char")
a = ap.parse_args()

torch.manual_seed(a.seed)
text = Path("data/shakespeare/input.txt").read_text()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = np.array([stoi[c] for c in text], dtype=np.int64)
n = int(0.9 * len(data))
train, val = data[:n], data[n:]
out = Path("data/ckpt")
out.mkdir(parents=True, exist_ok=True)
torch.save({"chars": chars}, out / "vocab.pt")


def batch(d):
    ix = np.random.randint(0, len(d) - a.block - 1, a.batch)
    x = np.stack([d[i:i + a.block] for i in ix])
    y = np.stack([d[i + 1:i + 1 + a.block] for i in ix])
    return torch.from_numpy(x).to(DEVICE), torch.from_numpy(y).to(DEVICE)


np.random.seed(a.seed)
args = dict(n_layer=a.layer, n_head=a.head, n_embd=a.embd, block_size=a.block,
            bias=False, vocab_size=len(chars), dropout=0.0)
model = GPT(GPTConfig(**args)).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
t0 = time.time()
for it in range(1, a.iters + 1):
    lr = 1e-3 * min(1.0, it / 100) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * it / a.iters)))
    for g in opt.param_groups:
        g["lr"] = lr
    x, y = batch(train)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if it in a.save:
        model.eval()
        with torch.no_grad():
            v = np.mean([model(*batch(val))[1].item() for _ in range(40)])
        model.train()
        print(f"iter {it} train {loss.item():.3f} val {v:.3f} ({time.time()-t0:.0f}s)", flush=True)
        torch.save({"model": model.state_dict(), "model_args": args, "iter": it, "val_loss": float(v)},
                   out / f"{a.tag}_{it}.pt")
