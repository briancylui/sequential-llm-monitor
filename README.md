# sequential-llm-monitor

Code and results for **"Model Identification and Change Detection of LLM
Inference with Confidence Sequences and E-Detectors"** (STATS 323, Stanford,
Fall 2026).

A client of an LLM endpoint cannot see which model serves it. This repository
implements a client-side verifier that

- **identifies** the served model among a few candidates with an anytime-valid
  confidence sequence (Bayes-mixture e-processes), and
- **detects a change** of the served model with e-detectors (e-SR and
  e-CUSUM), including when the pre-change model is unknown
  (identify-then-detect),

using whatever likelihood access the provider offers: full vocabularies for
local open-weight models, or top-20 log-probabilities of first-token
"canaries" for remote chat APIs.

## Layout

| Path | Contents |
|---|---|
| `src/modelwatch/` | Library: e-detectors (`detectors.py`), paired inference engine (`engine.py`), model wrappers (`models.py`), canary prompts (`prompts.py`) |
| `experiments/` | One script per experiment, figure or table (see below) |
| `tests/` | Unit tests (`pytest`) |
| `results/final/` | Saved Monte Carlo summaries (JSON) behind every number in the paper |
| `results/figures/` | Paper figures (PDF) |
| `results/tables/` | Paper tables and numbers (LaTeX fragments) |

Raw data (`data/`: token traces, nanoGPT checkpoints, API responses; about
200 MB) and API keys (`.env`) are not in the repository.

## Setup

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e .
source .venv/bin/activate
export PYTHONPATH=src:experiments
python -m pytest -q          # 20 tests
```

Run every script from this directory. All experiments are inference only on
downloaded open weights, apart from the optional nanoGPT training step.

## Reproduce the figures and tables from saved results

These steps need only `results/final/` and run in seconds:

```bash
python experiments/summary_figs.py         # Figures 6-8 (identification, detection, live APIs)
python experiments/make_tables.py          # Appendix tables (validity, delay, growth, unknown reference, APIs)
python experiments/distance_sim.py --plot  # Figure 9 (power and false alarms against model separation)
```

## Reproduce everything from scratch

1. **Local traces** (about 2.5 h on an M1 Pro, throttled):

   ```bash
   mkdir -p data/shakespeare && curl -sL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/shakespeare/input.txt
   TRAIN=1 NANO=1 ./experiments/run_all.sh    # nanoGPT checkpoints, then SmolLM2 and GPT-2 traces
   ```

2. **Live API calls** (needs `OPENAI_API_KEY` and `OPENROUTER_API_KEY` in a
   `.env` file here or in the parent directory; about $0.80 in total):

   ```bash
   python experiments/collect_api.py logprob --model openai/gpt-4o-2024-08-06 --n 100
   python experiments/collect_api.py logprob --model openai/gpt-4o-2024-11-20 --n 100
   python experiments/collect_api.py logprob --model openai/gpt-4o-mini --n 100
   python experiments/collect_api.py logprob --model meta-llama/llama-3.1-8b-instruct --n 50 --provider HOST  # pin one host
   python experiments/survey_logprobs.py                  # OpenRouter catalogue survey (Figure 3)
   python experiments/collect_many.py pilot && python experiments/collect_many.py retry
   python experiments/collect_many.py full --n 50         # 67 API models (Appendix C)
   ```

3. **Analysis** (Monte Carlo summaries with MCSE):

   ```bash
   python experiments/final_mc.py          # validity, delays, unknown reference, second-order values
   python experiments/ident_variants.py    # identification bets
   python experiments/final_theory.py      # Figure 2 and checkpoint losses
   python experiments/analyze_api.py       # live-API identification and detection
   python experiments/analyze_many.py      # delays across 67 API models
   python experiments/distance_sim.py      # difficulty against model distance
   python experiments/delay_bound_sim.py   # worst-case delay against the Lecture 9 bound
   python experiments/delay_scaling_sim.py # delay against A and 1/g (not in the final paper)
   python experiments/access_example.py    # Figure 4 (local against live-API access, first-token canary)
   python experiments/canary_example.py    # first-token canary averages (used by Figure 4)
   ```

   then the three commands of the previous section.

## Where each paper result comes from

| Paper item | Script | Output |
|---|---|---|
| Figure 2 | `final_theory.py` | `results/final/figures/hero.pdf` |
| Figure 3 | `survey_logprobs.py` | `results/final/figures/survey.pdf` |
| Figure 4 | `access_example.py` | `results/figures/access_example.pdf` |
| Figures 6-8 | `summary_figs.py` | `results/figures/{ident,detect,api}_summary.pdf` |
| Figure 9 | `distance_sim.py` | `results/figures/distance.pdf` |
| Appendix figures | `final_mc.py`, `final_theory.py`, `delay_bound_sim.py` | `results/final/figures/`, `results/figures/` |
| Tables | `make_tables.py`, `ident_variants.py` | `results/tables/*.tex` |

Every reported mean comes with its Monte Carlo standard error over independent
runs; each figure caption in the paper states the number of runs.

## AI use

Code, experiments and figures were developed with Claude (Anthropic) through
Claude Code, under the author's direction; see Section 9 of the paper.
