"""Survey: which hosted models expose token log-probabilities?

Reads a saved copy of OpenRouter's public model list
(https://openrouter.ai/api/v1/models, fetched 2026-12-09 without an API key)
and counts the models whose declared parameters include ``top_logprobs``.
The flags are self-declared by OpenRouter and can disagree with first-party
documentation, so the counts describe the catalogue, not verified behaviour.

Writes results/final/survey.json and results/final/figures/survey.{pdf,png}.

Usage: python experiments/survey_logprobs.py
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

SRC = Path("data/survey/openrouter_models_2026-12-09.json")
OUT = Path("results/final")
DEVELOPERS = {"openai": "OpenAI", "google": "Google", "qwen": "Qwen",
              "anthropic": "Anthropic", "z-ai": "Z.ai", "mistralai": "Mistral",
              "deepseek": "DeepSeek", "meta": "Meta", "meta-llama": "Meta",
              "x-ai": "xAI", "nvidia": "NVIDIA"}
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def has(model: dict, param: str) -> bool:
  return param in (model.get("supported_parameters") or [])


def summarize(models: list[dict]) -> dict:
  """Counts overall, by developer, and for image-output models."""
  by_dev = collections.defaultdict(lambda: [0, 0])
  for m in models:
    dev = DEVELOPERS.get(m["id"].split("/")[0])
    if dev:
      by_dev[dev][0] += 1
      by_dev[dev][1] += has(m, "top_logprobs")
  image_out = [m for m in models
               if "image" in m.get("architecture", {}).get(
                   "output_modalities", [])]
  image_in = [m for m in models
              if "image" in m.get("architecture", {}).get(
                  "input_modalities", [])]
  return {
      "models": len(models),
      "logprobs": sum(has(m, "logprobs") for m in models),
      "top_logprobs": sum(has(m, "top_logprobs") for m in models),
      "by_developer": {k: {"models": v[0], "top_logprobs": v[1]}
                       for k, v in by_dev.items()},
      "image_input": len(image_in),
      "image_input_top_logprobs": sum(has(m, "top_logprobs")
                                      for m in image_in),
      "image_output": len(image_out),
      "image_output_top_logprobs": sum(has(m, "top_logprobs")
                                       for m in image_out)}



def ramp(v: float, lo: float, hi: float) -> str:
  """Sequential blue: light for small values, dark for large ones."""
  a = np.array([0xcf, 0xe1, 0xf7]) / 255
  b = np.array([0x0b, 0x3d, 0x91]) / 255
  w = float(np.clip((v - lo) / (hi - lo), 0, 1)) if hi > lo else 1.0
  r, g, bl = (255 * (a + w * (b - a))).round().astype(int)
  return f"#{r:02x}{g:02x}{bl:02x}"

def figure(res: dict) -> None:
  """Share of catalogue models that declare top-k log-probabilities."""
  rows = sorted(res["by_developer"].items(),
                key=lambda kv: kv[1]["top_logprobs"] / kv[1]["models"])
  rows.append(("All Models", {"models": res["models"],
                              "top_logprobs": res["top_logprobs"]}))
  names = [k for k, _ in rows]
  share = [100 * v["top_logprobs"] / v["models"] for _, v in rows]
  text = [f"{v['top_logprobs']} / {v['models']}" for _, v in rows]
  colors = [INK2 if k == "All Models" else ramp(v, 0, 100)
            for k, v in zip(names, share)]
  fig = go.Figure(go.Bar(y=names, x=share, orientation="h", text=text,
                         textposition="outside", marker_color=colors,
                         cliponaxis=False))
  fig.update_xaxes(title_text="Declaring Top-k (%)",
                   range=[0, 135], gridcolor=GRID, tickvals=[0, 25, 50, 75,
                                                             100])
  fig.update_yaxes(linecolor=INK2)
  fig.update_layout(template="plotly_white", width=400, height=440,
                    font=dict(family="Helvetica, Arial, sans-serif", size=22,
                              color=INK),
                    margin=dict(l=125, r=20, t=10, b=70), showlegend=False)
  fig.write_image(OUT / "figures" / "survey.pdf")
  fig.write_image(OUT / "figures" / "survey.png", scale=2)


def main() -> None:
  models = json.loads(SRC.read_text())["data"]
  res = summarize(models)
  (OUT / "survey.json").write_text(json.dumps(res, indent=1))
  figure(res)
  print(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
