# FineTuneLab AI

A reproducible Python coding-assistant lab built by **Aryan Kumar Mishra**. Prepare licensed instruction data, train a real LoRA or QLoRA adapter, compare it with the original Qwen checkpoint, and inspect measured results in a React workspace.

[Public recorded workspace](https://aryankumarmishra.github.io/FineTuneLab-AI/) · [Model card](docs/model-card.md) · [Dataset card](docs/dataset.md) · [API reference](docs/api.md) · [Interview Q&A](docs/interview.md)

![FineTuneLab desktop research workspace](docs/screenshots/overview.png)

## Research question

Can a small update specialize a general coding model for Python tutoring under laptop memory constraints? FineTuneLab exposes the evidence behind that question, from sample provenance and assistant-token masking to individual generated programs and their test outcomes.

## What you can run

- A low-memory profile with the original **Qwen2.5-Coder-0.5B-Instruct**, a trained 2.07 MiB adapter, and real streamed comparisons.
- A **1.5B default** profile for LoRA or NF4 QLoRA on compatible NVIDIA hardware. The 8 GB RTX 4060 configuration is a starting point. Actual capacity depends on the GPU, sequence length, attention implementation and driver.
- Two explorable datasets. The smoke corpus has 40 original examples. The expanded corpus has 2,540 cleaned examples including 2,101 in its training split.
- A read-only training dashboard with checkpoint history, losses, hyperparameters, measured token counts and adapter size. A separate authenticated local service can start a job.
- Network-isolated offline evaluation, recorded model responses, JSON/CSV reports and an interactive guide to the model architecture.

## Architecture

```mermaid
flowchart LR
    A[Original examples and CPython docs] --> B[Clean and split by task family]
    B --> C[Qwen chat template and tokenization]
    C --> D[Frozen base and trainable adapter]
    D --> E[PEFT and TRL supervised training]
    E --> F[Checkpoints and adapter]
    F --> G[Offline Docker evaluation]
    F --> H[Single inference worker]
    G --> I[JSON and CSV reports]
    H --> J[FastAPI and SQLite]
    I --> J
    J --> K[React workspace and SSE playground]
```

The frontend uses TypeScript, Tailwind, Framer Motion, Recharts, Lucide and a locally bundled Monaco editor. Python services use FastAPI, Pydantic, PyTorch, Transformers, Datasets, PEFT, TRL, Accelerate, BitsAndBytes and Safetensors. Each live prompt is submitted once. The worker streams the original response, switches to the adapter and streams the second response with identical settings. Serial execution controls peak memory.

## Start locally

Clone the repository, then run the following from its root. Docker Compose automatically reads `.env`.

**Linux or macOS**

```bash
git clone https://github.com/aryankumarmishra/FineTuneLab-AI.git
cd FineTuneLab-AI
cp .env.example .env
docker compose up --build -d
```

**Windows PowerShell with Docker Desktop**

```powershell
git clone https://github.com/aryankumarmishra/FineTuneLab-AI.git
Set-Location FineTuneLab-AI
Copy-Item .env.example .env
docker compose up --build -d
```

Open **http://localhost:7860** for the app and **http://localhost:7860/docs** for the API. The example environment explicitly selects live CPU inference with the included 0.5B adapter. The first request downloads the base checkpoint into a persistent cache. To start the smaller recorded-results image, set `INFERENCE_MODE=recorded` before building.

### Native Python environment

Use Python 3.12 and Node 22 or newer. On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. On Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ml.txt -r requirements-dev.txt
npm ci --prefix frontend
npm run build --prefix frontend
export MODEL_ID=Qwen/Qwen2.5-Coder-0.5B-Instruct
export ADAPTER_PATH=artifacts/runs/cpu-smoke-01/adapter
export INFERENCE_MODE=live
python -m uvicorn backend.main:app --host 127.0.0.1 --port 7860
```

In PowerShell use `$env:MODEL_ID="Qwen/Qwen2.5-Coder-0.5B-Instruct"`, `$env:ADAPTER_PATH="artifacts/runs/cpu-smoke-01/adapter"` and `$env:INFERENCE_MODE="live"`. For frontend development, use `npm run dev --prefix frontend` with the API on port 7860. Use one inference worker.

## Reproduce the experiment

```bash
python -m scripts.base_smoke --model Qwen/Qwen2.5-Coder-0.5B-Instruct
python -m training.data --model Qwen/Qwen2.5-Coder-0.5B-Instruct
python -m training.run --config configs/cpu-smoke.json --id my-smoke
docker pull python:3.12-alpine@sha256:c5ba3deef00c7758561a0f03c26f44f10589263d40e732b8748e0d1f38f6dd89
python -m evaluation.benchmark --model Qwen/Qwen2.5-Coder-0.5B-Instruct --adapter artifacts/runs/my-smoke/adapter --max-tokens 256
```

The smoke configuration uses six updates, rank 8 and CPU float32. The recorded run processed 430 formatted input tokens and changed adapter weights by L2 distance 0.244921. The saved adapter was reloaded for generation and benchmarking. The complete base weights stay in the model cache. An optional MODEL_PATH override must contain the exact selected pretrained safetensors file.

**Prepare the expanded corpus**

```bash
python -m training.data --model Qwen/Qwen2.5-Coder-0.5B-Instruct --stdlib-limit 10000 --output artifacts/expanded.json
```

**Train on an NVIDIA host**

Install a PyTorch 2.8 CUDA wheel compatible with your driver, then install `requirements-gpu.txt`. Verify the actual GPU before choosing a model:

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_properties(0))"
python -m pip install -r requirements-gpu.txt
python -m training.data --stdlib-limit 10000 --output artifacts/expanded.json
python -m training.run --config configs/default.json --data artifacts/expanded.json --id qlora-python
python -m training.run --config configs/rtx4060-lora.json --data artifacts/expanded.json --id lora-python
python -m evaluation.benchmark --data artifacts/expanded.json --adapter artifacts/runs/lora-python/adapter --adapter artifacts/runs/qlora-python/adapter --max-tokens 256
```

The GPU profiles start with rank 16, alpha 32, dropout 0.05, batch size 1, accumulation 8, two epochs, a 512-token cap and learning rate 0.0002. The QLoRA profile uses NF4 double quantization. The trainer selects bf16 on supporting GPUs and fp16 on other CUDA devices. Edit the JSON to change hyperparameters. Reduce context length or select 0.5B if available VRAM is insufficient. Set `--nf4` during evaluation to compare all variants at the same quantized inference precision.

Checkpoints include optimizer, scheduler, random-state and trainer state. Resume with the original configuration and dataset:

```bash
python -m training.run --config configs/cpu-smoke.json --resume artifacts/runs/my-smoke/checkpoint-3
```

### Local administrator

Generate a private token in a trusted local shell. Keep the admin server on loopback. Its Swagger UI exposes a configuration editor and the **Authorize** button accepts the bearer token.

```bash
export ADMIN_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
python -m uvicorn backend.main:admin --host 127.0.0.1 --port 7861 --no-proxy-headers
# In a shell with the same ADMIN_TOKEN:
curl -H "Authorization: Bearer $ADMIN_TOKEN" -H "Content-Type: application/json" \
  --data-binary @configs/cpu-smoke.json http://127.0.0.1:7861/api/admin/train
```

## Evaluation

Four independent Python tasks exercise twelve unit tests. Each generated program runs in a disposable non-root container with networking disabled, a read-only filesystem, dropped capabilities, a PID cap, a memory limit, a CPU quota and a wall-clock deadline. The public API never executes generated Python. Run the offline evaluator on a dedicated trusted worker. A hardened VM boundary is appropriate for adversarial submissions.

| Variant | Tasks passed | Tests passed | Syntax valid | Instruction score | Validation loss | Mean latency | Tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 1/4 | 4/12 | 75% | 37.5% | 2.935 | 38.84 s | 5.86 |
| cpu-smoke-01 | 2/4 | 7/12 | 100% | 50.0% | 2.838 | 26.05 s | 6.13 |

These CPU timings were recorded on a shared two-core machine during integration work. Response lengths also differed. They describe this run and do not establish a throughput advantage.

The report uses greedy decoding, seed 42, one candidate per question and the same generation budget. Pass@1 counts tasks passing every test. Unit-test pass rate gives partial credit. The instruction rubric assigns half a point for the requested top-level function name and half for returning a single fenced code block. Token-weighted held-out loss differs from the trainer's mean batch loss. Latency excludes model loading and sandbox time. The model footprint measures parameter and buffer memory. Adapter size is the saved tensor file size. GPU measurements are inapplicable to CPU runs.

A tiny benchmark cannot establish a general improvement. Base pretraining contamination is unknown. Both incomplete code and overlong explanations can reduce pass rates. Review individual responses in the evaluation dashboard or [JSON report](artifacts/evaluation.json). For a larger independent benchmark, add `--mbpp 100` to evaluate the first 100 tasks from the pinned sanitized MBPP test split. The optional MBPP results are not included in the published custom benchmark.

## Verification

```bash
python -m pytest -q
TEST_DOCKER=1 python -m pytest -q
# Include real-weight tests with a verified local snapshot directory:
MODEL_PATH=/path/to/Qwen2.5-Coder-0.5B-Instruct TEST_DOCKER=1 python -m pytest -q
python -m playwright install chromium
# Against the running native live service:
TEST_URL=http://127.0.0.1:7860 TEST_LIVE=1 python tests/browser_check.py
```

The smoke-weight and container tests skip explicitly if their prerequisites are absent. Browser checks cover navigation, theme switching, reports, dataset filtering, recorded responses and all eight mobile layouts. TEST_LIVE adds genuine streamed output, token measurements, Monaco loading and clearing the prompt.

<details><summary>Mobile workspace screenshot</summary>

![FineTuneLab mobile research workspace](docs/screenshots/mobile.png)

</details>

## Project layout

| Directory | Contents |
|---|---|
| frontend | React application, visualization, charts and prompt editor |
| backend | Public FastAPI server, local admin app and SQLite request accounting |
| inference | Pinned checkpoint loading, quantization, adapter switching and streaming |
| training, configs | Dataset processing, masked SFT, optimizer profiles and recovery |
| datasets | Original instructions, provenance and CPython license notices |
| evaluation | Held-out problems, sandbox and offline benchmark runner |
| artifacts | Prepared datasets, measured reports, run metadata and trained adapter |
| notebooks | Inspect the recorded experiment interactively |
| tests | API, leakage, ML, sandbox and browser checks |
| scripts, docs | Publication utilities, dataset/model cards, deployment and interview guide |
| .github/workflows | Continuous verification and recorded-site deployment |

## Deployment and limitations

GitHub Pages serves the public **recorded** workspace. The live inference server requires a Python host. A Hugging Face upload requires an authorized Hub namespace and write credential. The supplied publication command builds a Docker Space and publishes the trained adapter and tokenizer. [Deployment guide](docs/deployment.md)

The recorded CPU run covers the 0.5B LoRA path. QLoRA training, the 1.5B GPU profile and memory usage on an RTX 4060 remain hardware-dependent. The expanded collection was prepared and inspected, while the committed adapter was trained on the original smoke corpus. Practical next experiments include multiple random seeds, independent task authoring, GPU memory profiling and reviewing errors by category.

**Developer** · [Aryan Kumar Mishra](https://github.com/aryankumarmishra). Application code and original examples use the [MIT license](LICENSE). Dataset and model licenses are documented separately.
