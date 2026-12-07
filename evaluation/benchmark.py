import argparse
import contextlib
import csv
import hashlib
import json
import re
import statistics
from pathlib import Path
from inference.model import DEFAULT, Engine, MODELS
from training.data import ROOT, DATA
from training.run import encoded, atomic
from evaluation.sandbox import run_case, verify_sandbox, IMAGE


def extract(text):
    match = re.search(r"```(?:python|py)?\s*\n(.*?)\n?```", text, re.S | re.I)
    if match:
        return match.group(1).strip()
    # Even when the token budget cuts off a closing fence, score the returned Python.
    return re.sub(r"^\s*```(?:python|py)?\s*\n", "", text, count=1, flags=re.I).strip()


def aggregate(rows):
    total = sum(r["tests"] for r in rows)
    return {
        "pass_at_1": statistics.mean(r["passed"] == r["tests"] for r in rows),
        "test_pass_rate": sum(r["passed"] for r in rows) / total,
        "syntax_validity": statistics.mean(r["syntax_valid"] for r in rows),
        "instruction_score": statistics.mean(r["instruction_score"] for r in rows),
        "latency_s": statistics.mean(r["seconds"] for r in rows),
        "tokens_per_second": sum(r["tokens"] for r in rows)
        / sum(r["seconds"] for r in rows),
    }


def validation(engine, variant, data_path=DATA):
    import torch

    manager = (
        engine.model.disable_adapter()
        if engine.adapter and variant == "base"
        else contextlib.nullcontext()
    )
    losses = []
    with manager, torch.inference_mode():
        for row in json.loads(data_path.read_text())["samples"]:
            if row["split"] != "validation":
                continue
            ex = encoded(row, engine.tokenizer, 512)
            if not ex:
                continue
            ids = torch.tensor([ex["input_ids"]], device=engine.model.device)
            labels = ids.masked_fill(
                torch.tensor([ex["completion_mask"]], device=ids.device) == 0, -100
            )
            n = (labels[:, 1:] != -100).sum().item()
            losses.append((engine.model(ids, labels=labels).loss.item(), n))
    return sum(loss * n for loss, n in losses) / sum(n for _, n in losses)


def main():
    import torch
    from datetime import datetime, timezone

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--model", default=DEFAULT)
    p.add_argument("--adapter", action="append", type=Path, default=[])
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument(
        "--mbpp",
        type=int,
        default=0,
        help="Add the first N sanitized MBPP test problems",
    )
    p.add_argument(
        "--nf4",
        action="store_true",
        help="Use identical NF4 precision for all variants",
    )
    args = p.parse_args()
    verify_sandbox()
    tasks = json.loads((ROOT / "evaluation/tasks.json").read_text())
    if args.mbpp:
        from datasets import load_dataset

        data = load_dataset(
            "google-research-datasets/mbpp",
            "sanitized",
            revision="4bb6404fdc6cacfda99d4ac4205087b89d32030c",
            split="test",
        )
        import ast

        for row in data.select(range(min(len(data), args.mbpp))):
            fn = next(
                n.name
                for n in ast.parse(row["code"]).body
                if isinstance(n, ast.FunctionDef)
            )
            tasks.append(
                dict(
                    id="mbpp-" + str(row["task_id"]),
                    function=fn,
                    objective=row["prompt"],
                    assertions=row["test_list"],
                )
            )
    prepared = json.loads(args.data.read_text())
    from training.data import shingles

    for t in tasks:
        grams = shingles(t["objective"])
        for row in prepared["samples"]:
            other = shingles(row["prompt"])
            if len(grams & other) / len(grams | other) >= 0.75:
                raise ValueError("Benchmark overlaps dataset: " + t["id"])
    report = {
        "created": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "revision": MODELS[args.model],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "seed": 42,
        "sandbox": IMAGE,
        "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "task_sha256": hashlib.sha256(
            json.dumps(tasks, sort_keys=True).encode()
        ).hexdigest(),
        "tasks": len(tasks),
        "summary": [],
        "questions": [],
    }
    variants = [("base", None)] + [(a.parent.name, a) for a in args.adapter]
    for variant, adapter in variants:
        engine = Engine(args.model, adapter, args.nf4)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        rows = []
        for t in tasks:
            prompt = f"Write a Python function named {t['function']}. {t['objective']} Return only the function in a Python code block."
            output = ""
            for event in engine.generate(
                prompt, "tuned" if adapter else "base", 0, args.max_tokens
            ):
                if event["type"] == "delta":
                    output += event["text"]
            code = extract(output)
            cases = (
                [run_case(code, t["function"], assertion=s) for s in t["assertions"]]
                if "assertions" in t
                else [run_case(code, t["function"], a, b) for a, b in t["cases"]]
            )
            only_code = bool(
                re.fullmatch(r"\s*```(?:python|py)?\s*\n.*?\n?```\s*", output, re.S)
            )
            rows.append(
                dict(
                    variant=variant,
                    id=t["id"],
                    prompt=prompt,
                    response=output,
                    seconds=event["seconds"],
                    tokens=event["tokens"],
                    tokens_per_second=event["tokens_per_second"],
                    passed=sum(c["passed"] for c in cases),
                    tests=len(cases),
                    syntax_valid=cases[0]["syntax"],
                    instruction_score=(int(cases[0]["named"]) + int(only_code)) / 2,
                )
            )
        report["questions"].extend(rows)
        report["summary"].append(
            dict(
                variant=variant,
                **aggregate(rows),
                validation_loss=validation(
                    engine, "tuned" if adapter else "base", args.data
                ),
                model_bytes=engine.model.get_memory_footprint(),
                adapter_bytes=(adapter / "adapter_model.safetensors").stat().st_size
                if adapter
                else 0,
                gpu_peak_mb=torch.cuda.max_memory_allocated() / 1048576
                if torch.cuda.is_available()
                else None,
                device=str(engine.model.device),
                precision="NF4"
                if args.nf4
                else str(next(engine.model.parameters()).dtype),
            )
        )
        del engine
    atomic(ROOT / "artifacts/evaluation.json", report)
    with (ROOT / "artifacts/evaluation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=report["questions"][0])
        writer.writeheader()
        writer.writerows(report["questions"])
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
