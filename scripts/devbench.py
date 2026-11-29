#!/usr/bin/env python3
"""DevBench harness for the local experiments (PiotrStyla/DevBench).

Commands
  prompts          build the fill-in-the-middle prompts and print a sample
  generate-slayer  generate completions with the native Slayer loader (greedy)
  evaluate         run upstream's hidden assertions and compute pass@1
  report           print a result JSON as a markdown table

The upstream clone (`.cache/devbench`) is pinned in setup.sh; this script only reads its `benchmark/`
files and imports its `evaluation/execute_benchmark.py` runners. See PROTOCOL.md for the protocol.
"""

import argparse
import hashlib
import json
import math
import pathlib
import sys
import time
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / ".cache" / "devbench"
LANGUAGES = ("python", "javascript", "typescript", "java", "cpp", "c_sharp")
CATEGORIES = (
    "api_usage",
    "code2NL_NL2code",
    "code_purpose_understanding",
    "low_context",
    "pattern_matching",
    "syntax_completion",
)
TODO_MARKER = "\n#TODO: Your Code Here\n"
CONTEXT = 4096
MIN_ANSWER = 32
EOS = 0

RUNNERS = {
    "python": "run_python_test_case",
    "javascript": "run_javascript_test_case",
    "typescript": "run_typescript_test_case",
    "java": "run_java_test_case",
    "cpp": "run_cpp_test_case",
    "c_sharp": "run_csharp_test_case",
}


def load_tasks(languages, categories, limit=None):
    tasks = []
    for language in languages:
        for category in categories:
            path = UPSTREAM / "benchmark" / language / category / f"{category}.jsonl"
            if not path.is_file():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                row["language"] = language
                row["category"] = category
                tasks.append(row)
    if limit:
        tasks = tasks[:limit]
    return tasks


def prompt_text(task):
    return task["prefix"] + TODO_MARKER + task["suffix"]


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def record(path, data):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in data:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def read_jsonl(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------- prompts
def cmd_prompts(args):
    tasks = load_tasks(args.languages, args.categories, args.limit)
    print(f"tasks: {len(tasks)} | languages: {args.languages} | categories: {args.categories}")
    task = tasks[0]
    prompt = prompt_text(task)
    print(f"first task: {task['language']}/{task['category']}/{task['id']} | prompt chars: {len(prompt)}")
    print("prompt head:", prompt[:400].replace("\n", " | "))
    print("prompt tail:", prompt[-300:].replace("\n", " | "))


# ---------------------------------------------------------------- generation
def load_slayer(repo_dir, model_dir, device, dtype):
    common = pathlib.Path(repo_dir) / "research" / "common"
    sys.path.insert(0, str(common))
    import slayer_batch  # noqa: E402
    import slayer_model  # noqa: E402
    import torch

    torch_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    model = slayer_model.Slayer(model_dir, device=device, dtype=torch_dtype)
    return model, slayer_batch, model.tok


def cmd_generate_slayer(args):
    model, slayer_batch, tokenizer = load_slayer(args.repo_dir, args.model_dir, args.device, args.dtype)
    print(f"model loaded: {args.model_dir} | dtype={args.dtype}", flush=True)

    tasks = load_tasks(args.languages, args.categories, args.limit)
    if args.num_shards > 1:
        tasks = [task for index, task in enumerate(tasks) if index % args.num_shards == args.shard_index]
        print(f"shard {args.shard_index}/{args.num_shards}: {len(tasks)} tasks", flush=True)
    items = []
    for task in tasks:
        for sample in range(args.samples):
            items.append({"task": task, "sample": sample})
    print(f"tasks: {len(tasks)} | samples/task: {args.samples} | generations: {len(items)}", flush=True)

    prepared = []
    for item in items:
        prompt = prompt_text(item["task"])
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        prepared.append({**item, "prompt": prompt, "ids": ids})
    prepared.sort(key=lambda item: len(item["ids"]))

    output = pathlib.Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    started = time.time()
    for offset in range(0, len(prepared), args.batch_size):
        chunk = prepared[offset: offset + args.batch_size]
        prompts, kept = [], []
        for item in chunk:
            task = item["task"]
            if len(item["ids"]) + 1 + MIN_ANSWER > CONTEXT:
                records.append(
                    {
                        "language": task["language"],
                        "category": task["category"],
                        "id": task["id"],
                        "sample": item["sample"],
                        "status": "unsupported",
                        "completion": "",
                        "prompt_tokens": len(item["ids"]) + 1,
                        "output_tokens": 0,
                    }
                )
                continue
            prompts.append(item["ids"])
            kept.append(item)
        if prompts:
            cap_total = min(CONTEXT, max(len(ids) for ids in prompts) + 1 + args.max_new_tokens)
            generated = slayer_batch.generate_batch(model, prompts, max_total=cap_total, stop_id=EOS)
            for item, ids, out_ids in zip(kept, prompts, generated):
                text = tokenizer.decode(out_ids, skip_special_tokens=True)
                task = item["task"]
                records.append(
                    {
                        "language": task["language"],
                        "category": task["category"],
                        "id": task["id"],
                        "sample": item["sample"],
                        "status": "ok",
                        "completion": text,
                        "prompt_tokens": len(ids) + 1,
                        "output_tokens": len(out_ids),
                        "truncated": len(out_ids) >= (cap_total - (len(ids) + 1)) - 1,
                    }
                )
        done = len(records)
        rate = done / max(time.time() - started, 1)
        print(f"{done}/{len(prepared)} done ({rate:.2f}/s)", flush=True)

    record(output, records)
    ok = sum(1 for item in records if item["status"] == "ok")
    truncated = sum(1 for item in records if item.get("truncated"))
    print(f"wrote {len(records)} generations to {output} | ok={ok} | truncated={truncated}")


# ---------------------------------------------------------------- evaluation
def load_executor():
    if not (UPSTREAM / "evaluation" / "execute_benchmark.py").is_file():
        sys.exit("run setup.sh first: .cache/devbench is missing")
    sys.path.insert(0, str(UPSTREAM / "evaluation"))
    import execute_benchmark  # noqa: E402

    return execute_benchmark


def cmd_evaluate(args):
    executor = load_executor()
    tasks = {(task["language"], task["category"], task["id"]): task
             for task in load_tasks(args.languages, args.categories)}
    generations = read_jsonl(args.generations)

    by_task = {}
    for generation in generations:
        key = (generation["language"], generation["category"], generation["id"])
        by_task.setdefault(key, []).append(generation)

    per_language = {}
    per_category = {}
    task_scores = []
    failures = []
    for key, samples in by_task.items():
        task = tasks.get(key)
        if task is None:
            continue
        runner = getattr(executor, RUNNERS[task["language"]])
        passed = []
        for sample in samples:
            if sample["status"] != "ok" or not sample["completion"].strip():
                passed.append(False)
                continue
            try:
                result = runner(task["prefix"], sample["completion"], task["suffix"],
                                task["assertions"], verbose=False, timeout=args.timeout)
                passed.append(bool(result[0]) if isinstance(result, tuple) else bool(result))
            except Exception as exc:  # noqa: BLE001 - a broken runner is a failed case
                passed.append(False)
                failures.append(f"{key}: {type(exc).__name__}: {exc}"[:200])
        score = sum(passed) / len(passed)
        task_scores.append(score)
        per_language.setdefault(task["language"], []).append(score)
        per_category.setdefault(task["category"], []).append(score)

    n = len(task_scores)
    score = 100 * sum(task_scores) / n if n else 0.0
    p = score / 100
    stderr = 100 * math.sqrt(p * (1 - p) / n) if n else 0.0
    result = {
        "benchmark": "DevBench (microsoft/devbench)",
        "model": args.model,
        "metric": "pass@1 (percent, mean over tasks; one sample per task in this run)",
        "score": round(score, 2),
        "stderr": round(stderr, 2),
        "n": n,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "upstream_commit": (UPSTREAM / ".git" / "HEAD").read_text(encoding="utf-8").strip(),
        "languages": args.languages,
        "categories": args.categories,
        "samples_per_task": args.samples,
        "max_new_tokens": args.max_new_tokens,
        "task_timeout_s": args.timeout,
        "generations_sha256": sha256(args.generations),
        "per_language": {language: round(100 * sum(values) / len(values), 2)
                         for language, values in sorted(per_language.items())},
        "per_category": {category: round(100 * sum(values) / len(values), 2)
                         for category, values in sorted(per_category.items())},
        "runner_exceptions": len(failures),
        "runner_exception_examples": failures[:5],
        "deviations": "see PROTOCOL.md",
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------- report
def cmd_report(args):
    result = json.loads(pathlib.Path(args.result).read_text(encoding="utf-8"))
    print(f"| model | score | stderr | n |")
    print(f"|---|---:|---:|---:|")
    print(f"| {result['model']} | {result['score']:.2f} | {result['stderr']:.2f} | {result['n']} |")
    if result.get("per_language"):
        print("\n| language | pass@1 |\n|---|---:|")
        for language, value in result["per_language"].items():
            print(f"| {language} | {value:.2f} |")
    if result.get("per_category"):
        print("\n| category | pass@1 |\n|---|---:|")
        for category, value in result["per_category"].items():
            print(f"| {category} | {value:.2f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--languages", nargs="+", default=list(LANGUAGES))
        p.add_argument("--categories", nargs="+", default=list(CATEGORIES))
        p.add_argument("--limit", type=int, default=0)

    p = sub.add_parser("prompts")
    common(p)
    p.set_defaults(func=cmd_prompts)

    p = sub.add_parser("generate-slayer")
    common(p)
    p.add_argument("--repo-dir", required=True, help="clone of slayerlabs/benchmarks-fabryka-ai")
    p.add_argument("--model-dir", required=True, help="Slayer 1.09 Instruct weights (config.json, model.safetensors, tokenizer.json)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=800)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_generate_slayer)

    p = sub.add_parser("evaluate")
    p.add_argument("--generations", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="slayer1b-1.09-instruct-26.11")
    p.add_argument("--languages", nargs="+", default=["python"])
    p.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=800)
    p.add_argument("--timeout", type=int, default=30)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("report")
    p.add_argument("--result", required=True)
    p.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
