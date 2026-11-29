#!/usr/bin/env bash
# Clone upstream microsoft/devbench at the pinned commit and install evaluator dependencies.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
UPSTREAM_COMMIT="831495a11bd14fa0f060d99c87121fa83406a734"
CACHE="$HERE/.cache/devbench"

mkdir -p "$HERE/.cache" "$HERE/results/generations"
if [ ! -d "$CACHE/.git" ]; then
  git clone -q https://github.com/microsoft/devbench.git "$CACHE"
fi
git -C "$CACHE" checkout -q "$UPSTREAM_COMMIT"

python3 -m pip install -q numpy pandas python-dotenv

echo "upstream: $(git -C "$CACHE" rev-parse HEAD)"
python3 - <<'PY'
import pathlib

cache = pathlib.Path(".cache/devbench")
tasks = list((cache / "benchmark").glob("*/*/*.jsonl"))
print("benchmark files:", len(tasks))
languages = sorted({path.parts[-3] for path in tasks})
print("languages:", languages)
PY
echo "SETUP_DONE"
