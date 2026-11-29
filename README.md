# DevBench — local harness for Slayer 1B (private experiments)

A self-contained harness for [microsoft/devbench](https://github.com/microsoft/devbench) (MIT, arXiv 2601.11895),
kept outside the team repo. It reproduces the benchmark's fill-in-the-middle protocol and scores a model's
completion by running the hidden `assertions` of each task.

- **Benchmark**: 1800 code-completion tasks = 6 languages (Python, JavaScript, TypeScript, Java, C++, C#) ×
  6 categories × 50 tasks. The model sees `prefix` + a `#TODO: Your Code Here` marker + `suffix` and writes the
  completion; `golden_completion` and `assertions` are never shown to it.
- **Metric**: pass@1 over the tasks (percent), stderr `sqrt(p*(1-p)/n)`; the paper's protocol is 5 samples per
  task at temperature 0.2, top-p 1.0, max 800 output tokens.
- **This repo's scope**: local measurements of **Slayer 1B 1.09 Instruct** (and later other models) with the
  native Slayer loader (`research/common/slayer_model.py` + `slayer_batch.py` from
  `slayerlabs/benchmarks-fabryka-ai`), greedy decoding, and the paper's 800-token output cap.

## Layout

```
setup.sh                     clone upstream microsoft/devbench at the pinned commit into .cache/
scripts/devbench.py          prompt builder, Slayer generation, evaluation, report
results/                     per-model result JSONs (committed)
results/generations/         per-completion JSONL (git-ignored; large)
.cache/                      upstream clone (git-ignored)
```

## Quick start (GPU machine)

```bash
bash setup.sh                       # upstream clone + Python deps for the evaluator
export HF_TOKEN=...                 # optional; the model and data are public
python3 scripts/devbench.py prompts --languages python          # check the prompt builder
python3 scripts/devbench.py generate-slayer \
    --languages python --samples 1 --max-new-tokens 800 --batch-size 4 \
    --model-dir /workspace/slayer-model --repo-dir /workspace/benchmarks-fabryka-ai \
    --out results/generations/slayer1b-1.09-instruct-python.jsonl
python3 scripts/devbench.py evaluate \
    --generations results/generations/slayer1b-1.09-instruct-python.jsonl \
    --out results/slayer1b-1.09-instruct-python.json
python3 scripts/devbench.py report --result results/slayer1b-1.09-instruct-python.json
```

Full six-language evaluation additionally needs the language runtimes from upstream's `Dockerfile`
(Node.js + `tsc`, JDK, g++, .NET SDK); see `PROTOCOL.md`.

## Results (local)

| model | scope | samples | pass@1 | stderr | n | date |
|---|---|---:|---:|---:|---:|---|
| Slayer 1B 1.09 Instruct (`slayer1b-1.09-instruct-26.11`) | Python, 6 categories | 1 (greedy) | **0.67** | 0.47 | 300 | 2026-11-29 |
| Slayer 1B 1.09 Instruct (`slayer1b-1.09-instruct-26.11`) | **all 6 languages, 6 categories** | 1 (greedy) | **0.17** | 0.10 | 1800 | 2026-11-29 |

Per language (full run): Python **0.67**, JavaScript **0.33**, TypeScript / Java / C++ / C# **0.00**.
Per category: api_usage 0.33, code2NL_NL2code 0.33, low_context 0.33, the other three 0.00.
Result files: `results/slayer1b-1.09-instruct-python.json`,
`results/slayer1b-1.09-instruct-full.json` and `results/lang-<language>.json`.

**Reading.** 3 passing tasks out of 1800: the model almost never finishes a realistic completion — 449
of 450 completions per shard hit the 800-token cap (`truncated`), i.e. it loops instead of closing the
function. This is consistent with Slayer's other code results (0/1055 on LiveCodeBench v6, 0/30 on the
`rozmowy-1.08` Python tasks) and is a measurement of a 1B model whose context is 4096, not a harness bug
(the harness was validated to 100% on golden completions). The paper's protocol uses 5 samples at
temperature 0.2; this run is greedy and one sample (see `PROTOCOL.md`, Deviations).

## Status

- [x] Python pilot (300 tasks)
- [x] full six languages (1800 tasks; Node/tsc, JDK, g++, .NET runtimes)
- [ ] Bielik 11B v3.1 / LFM3-1.7B comparison
- [ ] five-sample sampled protocol for Slayer (needs a sampling decode loop)

See `PROTOCOL.md` for the exact protocol, deviations and pins.
