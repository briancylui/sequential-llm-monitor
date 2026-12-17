"""Collects canary responses from hosted LLM APIs (OpenRouter or OpenAI).

Usage:
  python experiments/collect_api.py probe --model openai/gpt-4.1-mini
  python experiments/collect_api.py logprob --model openai/gpt-4.1-mini --n 200
  python experiments/collect_api.py text --model openai/gpt-4.1-nano --n 200

Keys are read from .env (git-ignored). OpenAI models go to OPENAI_API_KEY when
it is set (OpenRouter limits new accounts to 20 requests per minute); other
models go through OPENROUTER_API_KEY with the provider pinned, no fallbacks.

Modes:
  logprob: one output token; stores the top-20 log-probabilities of the first
    position. Under honest serving these vary only through nondeterminism.
  text: up to 64 sampled tokens at temperature 1; stores the text and the
    self-reported log-probabilities of the sampled tokens.

Each call is one line in data/api/<model>_<mode>.jsonl. Reruns skip finished
calls, and a spending guard stops the run when the estimated cost exceeds
--max-usd.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from modelwatch.prompts import PROMPTS

OUT_DIR = Path("data/api")
CANARIES_PER_DOMAIN = 3
# USD per million (input, output) tokens; used only by the spending guard.
PRICES = {
    "gpt-4.1-mini": (0.4, 1.6), "gpt-4.1-nano": (0.1, 0.4),
    "gpt-4o-2024-08-06": (2.5, 10.0), "gpt-4o-2024-11-20": (2.5, 10.0),
    "gpt-4o-mini": (0.15, 0.6),
}
_lock = threading.Lock()


def canaries() -> list[str]:
  """The 12 canary prompts: the first three of each domain."""
  return [p for d in PROMPTS for p in PROMPTS[d][:CANARIES_PER_DOMAIN]]


def make_client(model: str, provider: str | None = None
                ) -> tuple[OpenAI, str, dict]:
  """Returns a client, the provider's model name, and extra request fields."""
  load_dotenv(".env") or load_dotenv("../.env")  # Keys stay outside.
  if model.startswith("openai/") and os.environ.get("OPENAI_API_KEY"):
    return OpenAI(), model.split("/")[-1], {}
  if os.environ.get("OPENROUTER_API_KEY"):
    client = OpenAI(base_url="https://openrouter.ai/api/v1",
                    api_key=os.environ["OPENROUTER_API_KEY"])
    vendor = model.split("/")[0]
    host = provider or {"openai": "OpenAI"}.get(vendor, vendor)
    extra = {"provider": {"order": [host], "allow_fallbacks": False}}
    return client, model, extra
  if os.environ.get("OPENAI_API_KEY"):
    return OpenAI(), model.split("/")[-1], {}
  raise SystemExit("No API key in .env")


def _price(model: str) -> tuple[float, float]:
  """(input, output) USD per million tokens, with a high default."""
  return PRICES.get(model.split("/")[-1], (5.0, 15.0))


def call(client: OpenAI, model: str, extra: dict, prompt: str,
         mode: str) -> dict:
  """Makes one request and returns a JSON-serializable record."""
  kwargs = dict(model=model, messages=[{"role": "user", "content": prompt}],
                temperature=1.0, top_p=1.0, logprobs=True, top_logprobs=20,
                max_tokens=1 if mode == "logprob" else 64, extra_body=extra)
  for attempt in range(5):
    try:
      resp = client.chat.completions.create(**kwargs)
      break
    except Exception as err:  # pylint: disable=broad-except
      if attempt == 4:
        return {"error": repr(err)}
      time.sleep(2 ** attempt)
  choice = resp.choices[0]
  content = (choice.logprobs.content or []) if choice.logprobs else []
  return {
      "text": choice.message.content,
      "fingerprint": getattr(resp, "system_fingerprint", None),
      "served_model": resp.model,
      "tokens": [c.token for c in content],
      "logprobs": [c.logprob for c in content],
      "top": [{t.token: t.logprob for t in c.top_logprobs}
              for c in content[:1 if mode == "logprob" else 64]],
      "usage": [resp.usage.prompt_tokens, resp.usage.completion_tokens],
  }


def collect(model: str, mode: str, n: int, workers: int,
            max_usd: float, provider: str | None = None) -> None:
  """Collects n calls per canary, resuming from an existing file."""
  client, api_model, extra = make_client(model, provider)
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  path = OUT_DIR / f"{model.replace('/', '_')}_{mode}.jsonl"
  done = set()
  spent = 0.0
  pin, pout = _price(model)
  if path.exists():
    for line in path.read_text().splitlines():
      rec = json.loads(line)
      if "error" not in rec:
        done.add((rec["canary"], rec["rep"]))
        spent += (rec["usage"][0] * pin + rec["usage"][1] * pout) / 1e6
  jobs = [(c, r) for r in range(n) for c in range(len(canaries()))
          if (c, r) not in done]
  print(f"{model} {mode}: {len(done)} done, {len(jobs)} to go, "
        f"${spent:.3f} spent", flush=True)
  state = {"spent": spent}

  def work(job: tuple[int, int]) -> None:
    if state["spent"] > max_usd:
      return
    c, r = job
    rec = call(client, api_model, extra, canaries()[c], mode)
    rec.update(canary=c, rep=r, model=model, time=time.time())
    with _lock:
      if "usage" in rec:
        state["spent"] += (rec["usage"][0] * pin
                           + rec["usage"][1] * pout) / 1e6
      with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")

  with ThreadPoolExecutor(workers) as pool:
    list(pool.map(work, jobs))
  print(f"{model} {mode}: finished, ~${state['spent']:.3f}", flush=True)


def main() -> None:
  """Parses arguments and runs a probe or a collection."""
  parser = argparse.ArgumentParser()
  parser.add_argument("mode", choices=("probe", "logprob", "text"))
  parser.add_argument("--model", required=True)
  parser.add_argument("--n", type=int, default=200)
  parser.add_argument("--workers", type=int, default=12)
  parser.add_argument("--max-usd", type=float, default=2.5)
  parser.add_argument("--provider", default=None,
                      help="OpenRouter host to pin, e.g. CoreWeave")
  args = parser.parse_args()
  if args.mode == "probe":
    client, api_model, extra = make_client(args.model, args.provider)
    rec = call(client, api_model, extra, "Say hi.", "logprob")
    print(json.dumps({k: rec.get(k) for k in
                      ("error", "served_model", "fingerprint", "tokens")}))
    print("top-k entries:", len(rec.get("top", [{}])[0]) if rec.get("top")
          else 0)
    return
  collect(args.model, args.mode, args.n, args.workers, args.max_usd,
          args.provider)


if __name__ == "__main__":
  main()
