"""Public research workspace. The local admin application is a separate ASGI entry point."""

import asyncio
from collections import Counter
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import os
from pathlib import Path
import queue
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Literal
from uuid import uuid4

import psutil
from fastapi import FastAPI, HTTPException, Request, Query, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from inference.model import DEFAULT, MODELS
from training.data import ROOT, DATA
from training.run import RUNS, Config

MODEL = os.getenv("MODEL_ID", DEFAULT)
LIVE = os.getenv("INFERENCE_MODE", "recorded") == "live"
ADAPTER = Path(os.environ["ADAPTER_PATH"]) if os.getenv("ADAPTER_PATH") else None
DB = Path(os.getenv("SQLITE_PATH", str(ROOT / "artifacts/workspace.sqlite")))
gate = threading.Lock()
engine = None
loading = False
load_error = None
boot = time.monotonic()
identity_key = secrets.token_bytes(32)


def connect():
    DB.parent.mkdir(exist_ok=True, parents=True)
    return sqlite3.connect(DB, timeout=5)


@asynccontextmanager
async def lifespan(app):
    with connect() as con:
        con.execute("CREATE TABLE IF NOT EXISTS requests (client TEXT, at REAL)")
        con.execute("CREATE INDEX IF NOT EXISTS request_time ON requests(at)")
        con.execute(
            "CREATE TABLE IF NOT EXISTS generations (variant TEXT, tokens INTEGER, seconds REAL, at REAL)"
        )
    yield


app = FastAPI(title="FineTuneLab AI", version="1.0", lifespan=lifespan)
admin = FastAPI(title="FineTuneLab Local Administration", lifespan=lifespan)


def read(path, default):
    return json.loads(path.read_text()) if path.is_file() else default


def runs():
    return sorted(
        [read(p, {}) for p in RUNS.glob("*/run.json")],
        key=lambda r: r["started"],
        reverse=True,
    )


def dataset(corpus="smoke"):
    return read(
        DATA if corpus == "smoke" else ROOT / "artifacts/expanded.json",
        {"samples": [], "audit": {}},
    )


def report():
    return read(
        ROOT / "artifacts/evaluation.json", {"questions": [], "summary": [], "tasks": 0}
    )


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "service": "FineTuneLab AI",
        "mode": "live" if LIVE else "recorded",
    }


@app.get("/api/models")
def models():
    return {
        "model": MODEL if LIVE else report().get("model", MODEL),
        "supported": list(MODELS),
        "mode": "live" if LIVE else "recorded",
        "adapter": ADAPTER.parent.name
        if ADAPTER and (ADAPTER / "adapter_model.safetensors").is_file()
        else None,
        "state": "loading"
        if loading
        else "ready"
        if engine
        else "error"
        if load_error
        else "cold"
        if LIVE
        else "recorded",
        "error": load_error,
        "precision": "NF4" if os.getenv("INFERENCE_NF4") == "1" else "native",
    }


@app.get("/api/dataset/stats")
def stats(corpus: Literal["smoke", "expanded"] = "smoke"):
    d = dataset(corpus)
    samples = d["samples"]
    return {
        "total": len(samples),
        "categories": Counter(r["category"] for r in samples),
        "splits": Counter(r["split"] for r in samples),
        "tokens": sum(r["tokens"] for r in samples),
        "lengths": Counter(
            f"{r['tokens'] // 32 * 32}–{r['tokens'] // 32 * 32 + 31}" for r in samples
        ),
        "sources": sorted({r["source"] for r in samples}),
        "licenses": sorted({r["license"] for r in samples}),
        "audit": d["audit"],
    }


@app.get("/api/dataset/samples")
def samples(
    corpus: Literal["smoke", "expanded"] = "smoke",
    q: str = Query("", max_length=200),
    category: str = "",
    split: str = "",
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
):
    rows = [
        r
        for r in dataset(corpus)["samples"]
        if (not category or r["category"] == category)
        and (not split or r["split"] == split)
        and q.casefold() in (r["prompt"] + " " + r["answer"]).casefold()
    ]
    return {"total": len(rows), "samples": rows[offset : offset + limit]}


@app.get("/api/training/status")
def status():
    history = runs()
    return {"latest": history[0] if history else None, "admin": False}


@app.get("/api/training/history")
def history():
    return {"runs": runs()}


@app.get("/api/evaluation/results")
def results():
    return report()


@app.get("/api/evaluation/compare")
def compared():
    return {"summary": report()["summary"]}


@app.get("/api/system/metrics")
def metrics():
    gpu = None
    try:
        fields = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=1,
            )
            .splitlines()[0]
            .split(", ")
        )
        gpu = dict(
            name=fields[0],
            utilization=int(fields[1]),
            used_mb=int(fields[2]),
            total_mb=int(fields[3]),
        )
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        pass
    with connect() as con:
        count = con.execute("SELECT count(*) FROM generations").fetchone()[0]
    return {
        "gpu": gpu,
        "cpu_percent": psutil.cpu_percent(),
        "ram_used_mb": round(psutil.virtual_memory().used / 1048576),
        "generations": count,
        "uptime_s": time.monotonic() - boot,
    }


@app.get("/api/reports/download")
def download(format: Literal["json", "csv"] = "json"):
    path = ROOT / "artifacts" / f"evaluation.{format}"
    if not path.is_file():
        raise HTTPException(404, "Run an evaluation to create a report.")
    return FileResponse(path, filename=path.name)


class Prompt(BaseModel):
    prompt: str = Field(min_length=1, max_length=6000)
    max_tokens: int = Field(128, ge=1, le=512)
    temperature: float = Field(0, ge=0, le=1.5)
    variant: Literal["base", "tuned"] = "base"


def reserve(req):
    now = time.time()
    addr = req.client.host if req.client else "unknown"
    client = hmac.new(identity_key, addr.encode(), hashlib.sha256).hexdigest()
    with connect() as con:
        con.execute("BEGIN IMMEDIATE")
        con.execute("DELETE FROM requests WHERE at<?", (now - 60,))
        if (
            con.execute(
                "SELECT count(*) FROM requests WHERE client=?", (client,)
            ).fetchone()[0]
            >= 8
        ):
            raise HTTPException(
                429, "Eight requests per minute are available. Try again shortly."
            )
        con.execute("INSERT INTO requests VALUES (?,?)", (client, now))


async def stream(req, body, variants):
    if not body.prompt.strip():
        raise HTTPException(422, "Enter a prompt.")
    if not LIVE:
        raise HTTPException(503, "Recorded-results mode. Live inference is disabled.")
    if "tuned" in variants and not models()["adapter"]:
        raise HTTPException(409, "A matching trained adapter is required.")
    reserve(req)
    if not gate.acquire(blocking=False):
        raise HTTPException(
            429, "The inference worker is busy. Retry when the current generation ends."
        )
    events = queue.SimpleQueue()
    cancel = threading.Event()
    deadline = time.monotonic() + int(os.getenv("REQUEST_TIMEOUT", "240"))

    def work():
        global engine, loading, load_error
        try:
            if engine is None:
                loading = True
                events.put({"type": "status", "text": "Loading model weights"})
                from inference.model import Engine

                engine = Engine(MODEL, ADAPTER, os.getenv("INFERENCE_NF4") == "1")
                loading = False
                load_error = None
            for v in variants:
                if cancel.is_set():
                    break
                events.put({"type": "status", "variant": v, "text": "Generating"})
                for e in engine.generate(
                    body.prompt,
                    v,
                    body.temperature,
                    body.max_tokens,
                    cancel,
                    max(0.1, deadline - time.monotonic()),
                ):
                    events.put(e)
                    if e["type"] == "done":
                        with connect() as con:
                            con.execute(
                                "INSERT INTO generations VALUES (?,?,?,?)",
                                (v, e["tokens"], e["seconds"], time.time()),
                            )
        except Exception as exc:
            if engine is None:
                load_error = str(exc)
            events.put({"type": "error", "text": str(exc)})
        finally:
            loading = False
            events.put(None)
            gate.release()

    threading.Thread(target=work, daemon=True).start()

    async def iterate():
        try:
            while True:
                if await req.is_disconnected():
                    break
                if time.monotonic() > deadline:
                    yield 'data: {"type":"error","text":"Request timed out."}\n\n'
                    break
                try:
                    e = events.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.04)
                    continue
                if e is None:
                    break
                yield "data: " + json.dumps(e) + "\n\n"
        finally:
            cancel.set()

    return StreamingResponse(
        iterate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/generate")
async def generate(req: Request, body: Prompt):
    return await stream(req, body, [body.variant])


@app.post("/api/compare")
async def compare(req: Request, body: Prompt):
    return await stream(req, body, ["base", "tuned"])


@app.post("/api/admin/train")
def public_train():
    raise HTTPException(
        403, "Training is available only on the local administrator service."
    )


@admin.post("/api/admin/train", status_code=202)
def local_train(
    req: Request,
    body: Config,
    credential: HTTPAuthorizationCredentials | None = Depends(
        HTTPBearer(auto_error=False)
    ),
):
    token = os.getenv("ADMIN_TOKEN", "")
    if (
        len(token) < 32
        or not req.client
        or req.client.host not in {"127.0.0.1", "::1"}
        or not credential
        or not secrets.compare_digest(credential.credentials, token)
    ):
        raise HTTPException(403, "Local administrator authentication required.")
    from filelock import FileLock, Timeout

    try:
        with FileLock(ROOT / "artifacts/.admin.lock", timeout=0):
            global child
            with FileLock(ROOT / "artifacts/.training.lock", timeout=0):
                pass
            if child and child.poll() is None:
                raise HTTPException(409, "Training is already running.")
            run_id = uuid4().hex[:10]
            cfgdir = ROOT / "artifacts/configs"
            cfgdir.mkdir(exist_ok=True, parents=True)
            cfgpath = cfgdir / (run_id + ".json")
            cfgpath.write_text(body.model_dump_json())
            with (cfgdir / (run_id + ".log")).open("w") as logfile:
                child = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "training.run",
                        "--config",
                        str(cfgpath),
                        "--id",
                        run_id,
                    ],
                    cwd=ROOT,
                    stdout=logfile,
                    stderr=subprocess.STDOUT,
                )
            return {"id": run_id, "status": "submitted"}
    except Timeout:
        raise HTTPException(
            409, "A training job or administrator request is already running."
        )


child = None
dist = ROOT / "frontend/dist"
if (dist / "assets").exists():
    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")


@app.get("/{path:path}", include_in_schema=False)
def website(path: str):
    if path.startswith("api/"):
        raise HTTPException(404, "Unknown API route")
    if not (dist / "index.html").exists():
        raise HTTPException(503, "Build the frontend with npm run build.")
    return FileResponse(dist / "index.html")
