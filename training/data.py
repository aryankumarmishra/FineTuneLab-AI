"""Prepare instruction pairs, removing duplicates and splitting connected task families."""

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
from inference.model import DEFAULT, SYSTEM, tokenizer_for

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts" / "dataset.json"


def normalize(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def shingles(s):
    words = normalize(s).split()
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)} or {tuple(words)}


def prepare(rows, tokenizer, seed=42, max_length=512):
    seen_prompt, seen_answer = set(), set()
    buckets = defaultdict(list)
    groups = defaultdict(list)
    audit = Counter()
    for raw in rows:
        if not isinstance(raw, dict):
            audit["invalid"] += 1
            continue
        row = {k: v.strip() if isinstance(v, str) else v for k, v in raw.items()}
        p, a = row.get("prompt", ""), row.get("answer", "")
        if any(
            not isinstance(row.get(k), str) or not row[k]
            for k in ("prompt", "answer", "family", "license", "source", "category")
        ):
            audit["invalid"] += 1
            continue
        if normalize(p) in seen_prompt or normalize(a) in seen_answer:
            audit["duplicate"] += 1
            continue
        try:
            for block in re.findall(r"```python\s*\n(.*?)```", a, re.S):
                ast.parse(block)
        except SyntaxError:
            audit["invalid_python"] += 1
            continue
        near = False
        for field, value in (("prompt", p), ("answer", a)):
            grams = shingles(value)
            candidates = {old for g in grams for old in buckets[(field, g)]}
            if any(len(grams & old) / len(grams | old) >= 0.75 for old in candidates):
                near = True
                break
        if near:
            audit["near_duplicate"] += 1
            continue
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": p},
            {"role": "assistant", "content": a},
        ]
        ids = tokenizer.apply_chat_template(messages)
        if len(ids) > max_length:
            audit["over_length"] += 1
            continue
        for field, value in (("prompt", p), ("answer", a)):
            grams = frozenset(shingles(value))
            for gram in grams:
                buckets[(field, gram)].append(grams)
        seen_prompt.add(normalize(p))
        seen_answer.add(normalize(a))
        row.update(id=hashlib.sha256(p.encode()).hexdigest()[:12], tokens=len(ids))
        groups[row["family"]].append(row)
    families = sorted(groups)
    random.Random(seed).shuffle(families)
    if len(families) < 3:
        raise ValueError("At least three distinct task families required")
    n = sum(map(len, groups.values()))
    counts = Counter()
    result = []
    for i, f in enumerate(families):
        split = (
            "train"
            if counts["train"] < round(0.8 * n) and i < len(families) - 2
            else "validation"
            if (counts["validation"] < max(1, round(0.1 * n)) and i < len(families) - 1)
            else "test"
        )
        for row in groups[f]:
            result.append(dict(row, split=split))
        counts[split] += len(groups[f])
    return result, dict(audit)


def curated():
    for cat, f, p, a in json.loads((ROOT / "datasets/curated.json").read_text()):
        yield dict(
            category=cat,
            family=f,
            prompt=p,
            answer=a,
            source="FineTuneLab originals",
            license="MIT",
        )


def stdlib(limit, archive=None):
    """Download selected pure-Python CPython modules from a pinned release."""
    import io, tarfile, urllib.request

    url = "https://www.python.org/ftp/python/3.12.8/Python-3.12.8.tgz"
    if archive is None:
        with urllib.request.urlopen(url, timeout=120) as response:
            content = response.read(32 * 1024 * 1024)
    else:
        content = Path(archive).read_bytes()
    if (
        hashlib.sha256(content).hexdigest()
        != "5978435c479a376648cb02854df3b892ace9ed7d32b1fead652712bee9d03a45"
    ):
        raise ValueError("Unexpected CPython source archive digest")
    with tarfile.open(fileobj=io.BytesIO(content), mode="r|gz") as tar:
        total = 0
        for member in tar:
            prefix = "Python-3.12.8/Lib/"
            if not member.name.startswith(prefix) or not member.name.endswith(".py"):
                continue
            rel = member.name[len(prefix) : -3]
            if any(
                x.startswith(
                    (
                        "_",
                        "test",
                        "idlelib",
                        "ensurepip",
                        "lib2to3",
                        "tkinter",
                        "turtledemo",
                    )
                )
                for x in rel.split("/")
            ):
                continue
            module = rel.replace("/", ".")
            if not member.isfile() or member.size > 1_000_000:
                continue
            try:
                tree = ast.parse(tar.extractfile(member).read())
            except (SyntaxError, ValueError):
                continue
            module_doc = ast.get_docstring(tree)
            if module_doc and 60 <= len(module_doc) <= 1400:
                yield dict(
                    category="Python Q&A",
                    family=module.split(".")[0],
                    prompt=f"When would I use the {module} module in Python?",
                    answer=module_doc,
                    source=f"CPython 3.12.8 / Lib/{rel}.py",
                    license="PSF-2.0 with upstream notices",
                )
                total += 1
                if total >= limit:
                    return
            for node in tree.body:
                pairs = (
                    [(node.name, node)]
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    else [(node.name, node)]
                    + [
                        (node.name + "." + f.name, f)
                        for f in node.body
                        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ]
                    if isinstance(node, ast.ClassDef)
                    else []
                )
                for name, fn in pairs:
                    doc = ast.get_docstring(fn)
                    if (
                        not doc
                        or len(doc) < 60
                        or len(doc) > 1400
                        or fn.name.startswith("_")
                    ):
                        continue
                    yield dict(
                        category="Python Q&A",
                        family=module.split(".")[0],
                        prompt=f"What does Python's {module}.{name} do?",
                        answer=doc,
                        source=f"CPython 3.12.8 / Lib/{rel}.py",
                        license="PSF-2.0 with upstream notices",
                    )
                    total += 1
                    if total >= limit:
                        return


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT)
    p.add_argument("--stdlib-limit", type=int, default=0)
    p.add_argument(
        "--archive",
        type=Path,
        help="Verified CPython 3.12.8 .tgz file for offline preparation",
    )
    p.add_argument("--output", type=Path, default=DATA)
    p.add_argument("--max-length", type=int, default=512)
    args = p.parse_args()
    rows = list(curated())
    if args.stdlib_limit:
        rows.extend(stdlib(args.stdlib_limit, args.archive))
    data, audit = prepare(rows, tokenizer_for(args.model), max_length=args.max_length)
    payload = {"model": args.model, "seed": 42, "audit": audit, "samples": data}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(dict(Counter(r["split"] for r in data)), audit)


if __name__ == "__main__":
    main()
