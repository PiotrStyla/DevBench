# DevBench protocol (local harness)

## What is measured

`microsoft/devbench` (MIT, arXiv 2601.11895) is a telemetry-informed **code completion** benchmark:
1800 tasks = 6 languages × 6 categories × 50. Each task has `prefix` (code before the cursor), `suffix`
(code after the cursor), a `golden_completion` and hidden `assertions`.

The model sees `prefix + "\n#TODO: Your Code Here\n" + suffix` and must produce the completion only.
The completion is inserted between `prefix` and `suffix`, the hidden `assertions` are appended, and the
program is executed. A task passes when the program exits successfully.

## Metric

`pass@1` over tasks (percent), with the paper's estimator `pass_at_k(n=5, c, k=1) = c/5`; stderr
`sqrt(p*(1-p)/n)` over tasks. One model run per protocol.

## Pins

| element | pin |
|---|---|
| upstream repo | `microsoft/devbench` @ `831495a11bd14fa0f060d99c87121fa83406a734` (see `setup.sh`) |
| dataset | files in upstream `benchmark/` at that commit |
| evaluator | upstream `evaluation/execute_benchmark.py` at that commit |

## Generation settings

| setting | paper | this repo |
|---|---|---|
| samples per task | 5 | 1 for the Slayer pilot (greedy) — deviation |
| temperature | 0.2 | 0 (greedy; the native Slayer loader has no sampling path) |
| top-p | 1.0 | n/a (greedy) |
| max output | 800 tokens | 800 tokens, but also bounded by Slayer's 4096-token context |
| prompt | `prefix + #TODO + suffix` | same, with explicit newlines around the marker |
| execution timeout | 30 s/case | 30 s/case |

## Deviations to state with every result

1. **Slayer is greedy, one sample per task.** The paper uses 5 samples at temperature 0.2; the native
   `slayer_batch.py` implements greedy batched decoding only. `pass@1` with one sample is still `c/1`, but
   the run is not the paper's sampling protocol. A sampled variant would need a custom decoding loop.
2. **Slayer's context is 4096 tokens.** A task whose prompt leaves fewer than `max_new_tokens` tokens is
   recorded as `unsupported` (empty completion, counted as a failure).
3. **Greedy decoding can loop.** Completions that hit the 800-token cap are recorded (`truncated`); they
   are scored as they are, not retried.
4. **Runtimes for the six languages** must match upstream's `Dockerfile` (Node.js + tsc, JDK, g++, .NET
   SDK). The Python pilot needs only the Python interpreter.
5. **Execution is on the machine that runs the evaluator**, so a program near the 30 s limit can depend on
   the CPU (same caveat as LiveCodeBench).

## Data handling

- `results/` holds only score JSONs (no question text).
- `results/generations/` holds model completions (code) and is git-ignored; `golden_completion` and
  `assertions` are never copied into the repo.
- `.cache/devbench/` (the upstream clone with the data) is git-ignored.
