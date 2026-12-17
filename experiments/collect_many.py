"""First-token canaries on every OpenRouter model that declares log-probs.

Usage:
  python experiments/collect_many.py pilot              # 1 call per model
  python experiments/collect_many.py retry              # other hosts
  python experiments/collect_many.py full --n 50        # 12 canaries x n

Candidates are the distinct text-output models in the saved catalogue
(data/survey/openrouter_models_2026-12-09.json) whose supported parameters
include top_logprobs, excluding routers and :batch / :tee / :free variants.
For each model the pilot looks up its hosts (a free metadata call), pins the
cheapest host that lists top_logprobs, disables reasoning where the model
accepts the parameter, and makes one one-token call. The full run uses only
models whose pilot call returned at least 5 top log-probabilities and at most
4 completion tokens (so no hidden reasoning is billed).

Spending: every response carries OpenRouter's own cost accounting
(usage.cost, in USD), which the guard sums across the pilot and the full run;
calls stop once the total reaches --max-usd (default 5). Keys come from .env.

Outputs: data/api_many/pilot.jsonl and data/api_many/<model>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from modelwatch.prompts import PROMPTS

CATALOGUE = Path("data/survey/openrouter_models_2026-12-09.json")
OUT = Path("data/api_many")
PILOT = OUT / "pilot.jsonl"
CANARIES_PER_DOMAIN = 3
_lock = threading.Lock()


def canaries() -> list[str]:
  """The 12 canary prompts used for the four original API models."""
  return [p for d in PROMPTS for p in PROMPTS[d][:CANARIES_PER_DOMAIN]]


def candidates() -> list[dict]:
  """Distinct text models that declare top_logprobs."""
  models = json.loads(CATALOGUE.read_text())["data"]
  keep = []
  for m in models:
    mid = m["id"]
    params = m.get("supported_parameters") or []
    if "top_logprobs" not in params:
      continue
    if any(t in mid for t in (":batch", ":tee", ":free")):
      continue
    if mid.startswith(("openrouter/", "~")) or "router" in mid:
      continue
    if (m.get("architecture", {}).get("output_modalities") or ["text"]) != [
        "text"]:
      continue
    keep.append(m)
  return keep


def client() -> OpenAI:
  load_dotenv(".env") or load_dotenv("../.env")  # Keys stay outside.
  return OpenAI(base_url="https://openrouter.ai/api/v1",
                api_key=os.environ["OPENROUTER_API_KEY"])


def hosts(model_id: str) -> list[str]:
  """Hosts of a model that list top_logprobs, cheapest first (free call)."""
  load_dotenv(".env") or load_dotenv("../.env")  # Keys stay outside.
  req = urllib.request.Request(
      f"https://openrouter.ai/api/v1/models/{model_id}/endpoints",
      headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
  try:
    with urllib.request.urlopen(req, timeout=30) as resp:
      body = json.loads(resp.read())
  except (urllib.error.URLError, TimeoutError, ValueError):
    return []
  eps = [e for e in body.get("data", {}).get("endpoints", [])
         if "top_logprobs" in (e.get("supported_parameters") or [])]
  eps.sort(key=lambda e: float(e["pricing"]["prompt"])
           + float(e["pricing"]["completion"]))
  return [e.get("provider_name") or e.get("tag") for e in eps]


def pick_host(model_id: str) -> str | None:
  """Cheapest host of a model that lists top_logprobs."""
  found = hosts(model_id)
  return found[0] if found else None


def call(cli: OpenAI, model: dict, host: str, prompt: str) -> dict:
  """One one-token call with top-20 log-probabilities and billed cost."""
  extra = {"provider": {"order": [host], "allow_fallbacks": False,
                        "require_parameters": True},
           "usage": {"include": True}}
  if "reasoning" in (model.get("supported_parameters") or []):
    extra["reasoning"] = {"enabled": False, "exclude": True}
  try:
    resp = cli.chat.completions.create(
        model=model["id"], messages=[{"role": "user", "content": prompt}],
        temperature=1.0, top_p=1.0, logprobs=True, top_logprobs=20,
        max_tokens=1, extra_body=extra, timeout=60)
  except Exception as err:  # pylint: disable=broad-except
    return {"error": repr(err)[:300], "cost": 0.0}
  choice = resp.choices[0]
  content = (choice.logprobs.content or []) if choice.logprobs else []
  usage = resp.usage.model_dump() if resp.usage else {}
  return {
      "tokens": [c.token for c in content[:1]],
      "top": [{t.token: t.logprob for t in c.top_logprobs}
              for c in content[:1]],
      "served_model": resp.model,
      "fingerprint": getattr(resp, "system_fingerprint", None),
      "usage": [usage.get("prompt_tokens"), usage.get("completion_tokens")],
      "cost": float(usage.get("cost") or 0.0),
  }


def spent() -> float:
  """Total billed USD over all saved calls."""
  total = 0.0
  for path in OUT.glob("*.jsonl"):
    for line in path.read_text().splitlines():
      total += json.loads(line).get("cost", 0.0)
  return total


def passes(rec: dict) -> bool:
  """At least 5 top log-probs and no hidden reasoning tokens billed."""
  usage = rec.get("usage") or [0, None]
  return bool(rec.get("top") and len(rec["top"][0]) >= 5
              and usage[1] is not None and usage[1] <= 4)


def retry(max_usd: float) -> None:
  """Retries failed pilot models on their other hosts.

  Skips models whose endpoint makes reasoning mandatory (no first-token
  law is observable) and models that answered without log-probs.
  """
  recs = [json.loads(x) for x in PILOT.read_text().splitlines()]
  ok = {r["model"] for r in recs if r["ok"]}
  failed = {r["model"]: r for r in recs
            if r["model"] not in ok and "error" in r
            and "Reasoning is mandatory" not in r["error"]}
  cli = client()
  models = {m["id"]: m for m in candidates() if m["id"] in failed}
  print(f"retry: {len(models)} models", flush=True)

  def work(mid: str) -> None:
    for host in hosts(mid):
      if spent() > max_usd:
        return
      rec = call(cli, models[mid], host, canaries()[0])
      rec.update(model=mid, host=host, time=time.time())
      rec["ok"] = passes(rec)
      with _lock, PILOT.open("a") as f:
        f.write(json.dumps(rec) + "\n")
      print(f"{mid:<45} host={host} ok={rec['ok']} "
            f"{rec.get('error', '')[:70]}", flush=True)
      if rec["ok"]:
        return
      time.sleep(2)

  with ThreadPoolExecutor(8) as pool:
    list(pool.map(work, models))
  print(f"retry done: ${spent():.4f} spent", flush=True)


def pilot(max_usd: float) -> None:
  """One call per candidate on canary 0; records whether log-probs return."""
  OUT.mkdir(parents=True, exist_ok=True)
  done = set()
  if PILOT.exists():
    done = {json.loads(x)["model"] for x in PILOT.read_text().splitlines()}
  cli = client()
  todo = [m for m in candidates() if m["id"] not in done]
  print(f"pilot: {len(todo)} models, ${spent():.4f} spent so far", flush=True)

  def work(m: dict) -> None:
    if spent() > max_usd:
      return
    host = pick_host(m["id"])
    rec = ({"error": "no host lists top_logprobs", "cost": 0.0} if host is None
           else call(cli, m, host, canaries()[0]))
    rec.update(model=m["id"], host=host, time=time.time())
    rec["ok"] = passes(rec)
    with _lock, PILOT.open("a") as f:
      f.write(json.dumps(rec) + "\n")
    print(f"{m['id']:<45} host={host} ok={rec['ok']} "
          f"k={len(rec['top'][0]) if rec.get('top') else 0} "
          f"cost=${rec['cost']:.5f} {rec.get('error', '')[:80]}", flush=True)

  with ThreadPoolExecutor(8) as pool:
    list(pool.map(work, todo))
  print(f"pilot done: ${spent():.4f} spent", flush=True)


def full(n: int, max_usd: float, workers: int) -> None:
  """12 canaries x n calls for every model that passed the pilot."""
  recs = [json.loads(x) for x in PILOT.read_text().splitlines()]
  ok = {r["model"]: r["host"] for r in recs if r["ok"]}
  models = {m["id"]: m for m in candidates() if m["id"] in ok}
  cli = client()
  state = {"spent": spent()}
  jobs = []
  for mid in models:
    path = OUT / f"{mid.replace('/', '_')}.jsonl"
    have = set()
    if path.exists():
      have = {(json.loads(x)["canary"], json.loads(x)["rep"])
              for x in path.read_text().splitlines()
              if "error" not in json.loads(x)}
    jobs += [(mid, c, r) for r in range(n) for c in range(len(canaries()))
             if (c, r) not in have]
  print(f"full: {len(models)} models, {len(jobs)} calls to go, "
        f"${state['spent']:.4f} spent", flush=True)

  def work(job: tuple[str, int, int]) -> None:
    if state["spent"] >= max_usd:
      return
    mid, c, r = job
    rec = call(cli, models[mid], ok[mid], canaries()[c])
    rec.update(model=mid, host=ok[mid], canary=c, rep=r, time=time.time())
    with _lock:
      state["spent"] += rec["cost"]
      with (OUT / f"{mid.replace('/', '_')}.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")

  # Interleave models so a budget stop leaves every model partly covered.
  jobs.sort(key=lambda j: (j[2], j[1], j[0]))
  with ThreadPoolExecutor(workers) as pool:
    list(pool.map(work, jobs))
  print(f"full done: ${state['spent']:.4f} spent", flush=True)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("mode", choices=("pilot", "retry", "full"))
  parser.add_argument("--n", type=int, default=50)
  parser.add_argument("--max-usd", type=float, default=5.0)
  parser.add_argument("--workers", type=int, default=16)
  args = parser.parse_args()
  if args.mode == "pilot":
    pilot(args.max_usd)
  elif args.mode == "retry":
    retry(args.max_usd)
  else:
    full(args.n, args.max_usd, args.workers)


if __name__ == "__main__":
  main()
