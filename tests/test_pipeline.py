import json
import os
import pytest
from fastapi.testclient import TestClient
from backend import main
from evaluation.benchmark import aggregate, extract
from training.data import prepare, curated, DATA, shingles
from inference.model import load_base


class Tokenizer:
    def apply_chat_template(self, msgs, **kwargs):
        return list(range(sum(len(m["content"].split()) for m in msgs)))


def test_clean_split_and_leakage():
    source = list(curated())
    extras = [
        dict(source[0], prompt=source[0]["prompt"].upper()),
        dict(source[1], answer=""),
        dict(
            source[2],
            prompt="Show a new syntax example.",
            answer="```python\ndef ):\n```",
        ),
        dict(
            source[0],
            prompt="Describe tuple slots and their contents briefly.",
            answer="Immutable slots allow their mutable contents to change.",
        ),
    ]
    rows, audit = prepare(source + extras, Tokenizer())
    assert (
        audit["duplicate"] == 1
        and audit["invalid"] == 1
        and audit["invalid_python"] == 1
    )
    for family in {r["family"] for r in rows}:
        assert len({r["split"] for r in rows if r["family"] == family}) == 1
    assert rows == prepare(source + extras, Tokenizer())[0]
    assert {r["split"] for r in rows} == {"train", "validation", "test"}


def test_near_duplicates_and_length():
    examples = list(curated())
    prompt = "Explain how an immutable tuple stores references to a mutable list in Python step by step for a beginning programmer"
    examples.extend(
        [
            dict(
                examples[0], prompt=prompt, answer="A tuple can store a list in a slot."
            ),
            dict(
                examples[0],
                prompt=prompt + " please",
                answer="A list inside a tuple may change.",
            ),
        ]
    )
    _, audit = prepare(examples, Tokenizer())
    assert audit["near_duplicate"] == 1
    with pytest.raises(ValueError):
        prepare(examples, Tokenizer(), max_length=1)


def test_published_dataset():
    data = json.loads(DATA.read_text())["samples"]
    assert len(data) == len({r["id"] for r in data})
    for i, r in enumerate(data):
        assert r["tokens"] > 0
        for other in data[i + 1 :]:
            if other["split"] != r["split"]:
                assert r["family"] != other["family"]
                for key in ("answer", "prompt"):
                    a, b = shingles(r[key]), shingles(other[key])
                    assert len(a & b) / len(a | b) < 0.75


def test_evaluation_math_and_code_extraction():
    rows = [
        dict(
            passed=2,
            tests=2,
            syntax_valid=True,
            instruction_score=0.5,
            seconds=1,
            tokens=4,
        ),
        dict(
            passed=1,
            tests=3,
            syntax_valid=False,
            instruction_score=0,
            seconds=2,
            tokens=2,
        ),
    ]
    score = aggregate(rows)
    assert score["pass_at_1"] == 0.5 and score["test_pass_rate"] == 0.6
    assert score["tokens_per_second"] == 2 and score["instruction_score"] == 0.25
    assert extract("```python\ndef f(): pass\n```") == "def f(): pass"
    assert extract("```python\ndef f(): pass") == "def f(): pass"


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "test.sqlite")
    monkeypatch.setattr(main, "LIVE", False)
    with TestClient(main.app) as client:
        yield client


@pytest.mark.parametrize(
    "url",
    [
        "health",
        "models",
        "system/metrics",
        "dataset/stats",
        "dataset/samples",
        "training/status",
        "training/history",
        "evaluation/results",
        "evaluation/compare",
        "reports/download?format=csv",
        "reports/download?format=json",
    ],
)
def test_api_reads(api, url):
    assert api.get("/api/" + url).status_code == 200


def test_errors_and_filtering(api):
    assert api.get("/api/dataset/samples?limit=1000").status_code == 422
    assert api.get("/api/dataset/samples?q=tuple").json()["total"] > 0
    assert api.post("/api/generate", json={"prompt": " "}).status_code == 422
    assert api.post("/api/compare", json={"prompt": "hello"}).status_code == 503
    assert (
        api.post("/api/compare", json={"prompt": "x", "max_tokens": 99999}).status_code
        == 422
    )
    assert api.post("/api/admin/train").status_code == 403
    assert api.get("/api/does-not-exist").status_code == 404


def test_local_admin_requires_loopback_and_token(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "admin.sqlite")
    monkeypatch.setenv("ADMIN_TOKEN", "x" * 40)
    cfg = json.loads((main.ROOT / "configs/cpu-smoke.json").read_text())
    with TestClient(main.admin) as c:
        assert (
            c.post(
                "/api/admin/train",
                json=cfg,
                headers={"Authorization": "Bearer " + "x" * 40},
            ).status_code
            == 403
        )
    with TestClient(main.admin, client=("127.0.0.1", 5000)) as c:
        assert c.post("/api/admin/train", json=cfg).status_code == 403


def test_recorded_report_recalculation():
    report = main.report()
    for s in report["summary"]:
        rows = [q for q in report["questions"] if q["variant"] == s["variant"]]
        for k, v in aggregate(rows).items():
            assert s[k] == pytest.approx(v)


@pytest.mark.skipif(
    not os.getenv("MODEL_PATH"), reason="Requires downloaded Qwen weights"
)
def test_model_adapter_and_determinism():
    import torch
    from inference.model import Engine

    run = main.runs()[0]
    with pytest.raises(ValueError, match="CUDA"):
        if torch.cuda.is_available():
            pytest.skip("CPU-specific NF4 check")
        load_base(run["config"]["model"], True)
    engine = Engine(run["config"]["model"], main.RUNS / run["id"] / "adapter")
    assert run["delta_l2"] > 0

    def generate(variant):
        events = list(engine.generate("Print the number two.", variant, 0, 5))
        assert events[-1]["tokens"] > 0 and events[-1]["tokens_per_second"] > 0
        return "".join(e.get("text", "") for e in events)

    assert generate("base") == generate("base")
    assert generate("tuned") == generate("tuned")


@pytest.mark.skipif(
    not os.getenv("TEST_DOCKER"), reason="Requires isolated Docker runner"
)
def test_isolated_execution():
    from evaluation.sandbox import run_case, verify_sandbox

    verify_sandbox()
    assert run_case("def double(n): return 2*n", "double", [3], 6)["passed"]
    assert not run_case("def double(n): return n", "double", [3], 6)["passed"]
    assert not run_case("def (", "double", [3], 6)["syntax"]


def test_rejects_wrong_local_weights(tmp_path, monkeypatch):
    from inference.model import DEFAULT, location

    (tmp_path / "model.safetensors").write_bytes(b"other weights")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path))
    with pytest.raises(ValueError, match="does not match"):
        location(DEFAULT)


def test_rate_limit_and_busy_worker(api, monkeypatch):
    monkeypatch.setattr(main, "LIVE", True)
    main.gate.acquire()
    try:
        for _ in range(8):
            response = api.post("/api/generate", json={"prompt": "hello"})
            assert response.status_code == 429 and "busy" in response.json()["detail"]
        response = api.post("/api/generate", json={"prompt": "hello"})
        assert "minute" in response.json()["detail"]
    finally:
        main.gate.release()


def test_expanded_artifacts_and_family_partition():
    data = main.dataset("expanded")["samples"]
    assert len(data) > 2000
    family_splits = {}
    for row in data:
        assert family_splits.setdefault(row["family"], row["split"]) == row["split"]
