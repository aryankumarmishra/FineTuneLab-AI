# API reference

Start the public service, then visit `/docs` for the interactive OpenAPI console or `/openapi.json` for the schema. The separate local administrator service has its own `/docs`.

| Route | Purpose |
|---|---|
| GET /api/health | Service status and inference mode |
| GET /api/models | Selected model, supported IDs, adapter, precision and cold/loading/ready/error state |
| POST /api/generate | Stream one base or tuned response |
| POST /api/compare | Submit once and stream both variants from the single worker |
| GET /api/dataset/stats | Counts, source/license metadata, splits, lengths and cleaning audit |
| GET /api/dataset/samples | Search using q, category and split. Paginate with offset and limit. Both dataset routes accept corpus=smoke or expanded |
| GET /api/training/status | Latest persisted training run |
| GET /api/training/history | Saved run configs, losses, checkpoints, progress and actual measurements |
| POST /api/admin/train | Public service rejects training. Authenticated loopback admin service accepts a validated configuration |
| GET /api/evaluation/results | Reproducibility metadata, per-variant summary and per-question responses |
| GET /api/evaluation/compare | Summary metrics by model variant |
| GET /api/system/metrics | System CPU, RAM, available NVIDIA metrics, completed generations and uptime |
| GET /api/reports/download | Attachment from the offline benchmark, format=json or csv |

Generation takes a nonempty prompt, up to 6,000 characters and 2,048 input tokens, a temperature from 0 to 1.5 and a maximum of 1–512 new tokens. Use temperature zero for greedy generation. The single-model endpoint accepts variant=base or tuned. Events are JSON objects in SSE data frames with types status, delta, done or error. A done event includes actual tokens, generation seconds, tokens per second and timeout state. Closing the connection requests cancellation.

The API returns 422 for invalid input, 403 for a disallowed administrator call, 409 for a missing comparison adapter, 429 for a busy worker or rate limit, and 503 when live generation is disabled. Errors after SSE headers are sent use an error event. Inference is limited to eight requests per minute per observed client address. Proxied deployments can share a limit. Configure trusted proxies at the network boundary.

SQLite uses transactions to reserve rate-limit slots. One server process owns one resident model and switches adapter state exclusively. A multi-worker deployment would allocate a separate model per process.
