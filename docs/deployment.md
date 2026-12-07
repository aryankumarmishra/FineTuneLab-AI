# Deployment

## Local or remote Docker host

The recorded image serves the React workspace, FastAPI, OpenAPI, dataset collections and saved reports. It omits the heavy ML dependencies. The live image additionally installs CPU PyTorch and the pinned inference stack. The full-stack app stores request counts in SQLite and caches Hugging Face downloads in its named data volume.

```sh
# Recorded full stack
docker compose up --build -d
curl http://localhost:7860/api/health
# Live CPU comparison with the included adapter
cp .env.example .env
docker compose up --build -d
curl http://localhost:7860/api/models
```

The first live generation downloads roughly 1 GB of 0.5B weights. Allow several GiB of RAM and disk. The default inference deadline is 240 seconds. A slow cold start can exceed the first client's deadline. The loading worker retains its single slot until it returns, and the next request reuses the loaded model. Set REQUEST_TIMEOUT in the web process to change the deadline. The live Cloud preview uses a locally cached pinned checkpoint.

The public server returns 403 on administrator training requests. Run the administrator app only on a trusted machine, bound to loopback, with proxy-header processing disabled. Keep the Docker daemon inaccessible to the web containers. The offline evaluator requires its own trusted Docker host.

## Hugging Face Docker Space and model repository

Create an account and use a write token scoped to the chosen repositories. Run from a clean checkout. The script publishes the adapter with its pinned tokenizer, then uploads tracked source into a Docker Space configured for live CPU comparison. Supply names in your authorized namespace.

```sh
python -m pip install -r requirements-ml.txt
hf auth login
python -m scripts.publish_hf --adapter-repo YOUR_NAMESPACE/finetunelab-python-lora --space-repo YOUR_NAMESPACE/finetunelab-ai
```

After the Space reports Running, open its actual app URL and verify a live request.

```sh
curl "$SPACE_URL/api/health"
curl -N -H 'Content-Type: application/json' -d '{"prompt":"Write a Python function that doubles an integer.","temperature":0,"max_tokens":48}' "$SPACE_URL/api/compare"
```

For CUDA inference use an NVIDIA-enabled host with a compatible driver, install a CUDA PyTorch wheel plus requirements-gpu.txt, and launch the native backend. Set INFERENCE_NF4=1 to load both comparison variants in NF4. The build argument PROFILE=live installs a CPU wheel in the supplied Dockerfile.

## Public recorded results on GitHub Pages

The static deployment reads a snapshot of the measured artifacts, supports search and filtering locally, and serves report downloads. It explicitly labels its scope as recorded. The snapshot does not accept live or administrator requests. The backend has no dependency on GitHub Pages.

```sh
python -m scripts.export_recorded
cd frontend
npm ci
VITE_RECORDED=1 npm run build -- --base ./ --outDir dist-pages
```

On GitHub, set Pages to deploy the root of the gh-pages branch. Run the **Publish recorded workspace** workflow to rebuild and publish the snapshot. The verification workflow checks Python, the frontend, mobile navigation and the recorded Docker service.
