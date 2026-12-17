#!/bin/bash
# Pure inference on downloaded open weights, one process at a time, throttled.
#   MODELWATCH_DUTY=0.5  fraction of time the GPU works (default 0.5; lower is cooler)
#   TRAIN=1              also train the nanoGPT checkpoints locally (off by default)
#   NANO=1               also run the extended nanoGPT inference set (needs the checkpoints)
set -e
PY=${PY:-python}
c() { $PY experiments/collect.py "$@" 2>&1 | grep -E '^\[|Error|Traceback' ; }
if [ "${TRAIN:-0}" = "1" ]; then $PY experiments/train_nanogpt.py; fi
if [ "${NANO:-0}" = "1" ]; then
  c --pair nano --runs null --streams 256 --tokens 3000
  c --pair nano --runs alt b8 b4 tau0.6 tau0.7 tau0.8 tau0.9 --streams 256 --tokens 600
  c --pair nano --runs chg --streams 256 --tokens 1400 --nu 1000
  c --pair nano --runs mix0.05 mix0.1 mix0.3 --streams 256 --tokens 1500
fi
# SmolLM2: open weights, real chat format
c --pair smol --runs alt --streams 16 --tokens 250
c --pair smol --runs null --streams 32 --tokens 500
c --pair smol --runs b8 b4 tau0.7 tau0.85 --streams 16 --tokens 200
c --pair smol --runs chg --streams 16 --tokens 300 --nu 100
c --pair smol --runs mix0.3 mix0.1 --streams 16 --tokens 300
# GPT-2: open weights, distilgpt2 as a true teacher-student surrogate
c --pair gpt2 --runs alt --streams 16 --tokens 250
c --pair gpt2 --runs null --streams 32 --tokens 500
c --pair gpt2 --runs b8 --streams 16 --tokens 200
c --pair gpt2 --runs chg --streams 16 --tokens 300 --nu 100
echo ALLDONE
