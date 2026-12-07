"""Build a static Pages snapshot from recorded artifacts, with no model worker or live metrics."""

import json
from pathlib import Path
from backend.main import stats, runs, report, dataset

r = report()
history = runs()
out = Path("frontend/public")
out.mkdir(exist_ok=True)
models = {
    "model": r.get("model") or dataset()["model"],
    "mode": "recorded",
    "adapter": None,
    "state": "recorded",
    "error": None,
}
data = {
    "workspace": {
        "models": models,
        "stats": stats(),
        "runs": history,
        "report": r,
        "metrics": {"gpu": None, "generations": 0},
    },
    "samples": dataset()["samples"],
}
(out / "recorded.json").write_text(json.dumps(data))
(out / "expanded.json").write_text(
    json.dumps({"stats": stats("expanded"), "samples": dataset("expanded")["samples"]})
)
for fmt in ["csv", "json"]:
    src = Path("artifacts") / ("evaluation." + fmt)
    if src.exists():
        (out / src.name).write_bytes(src.read_bytes())
