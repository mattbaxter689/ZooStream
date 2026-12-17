# zoo_serve

FastAPI service that serves the fine-tuned ZooKeeper log model. Give it a component and a state (normal or anomalous) and it returns a window of synthetic ZooKeeper log lines.

The model runs on CPU, is loaded once at startup, and generation requests are queued so they don't fight over cores.

## Example

A request to `POST /v1/logs/generate` returns generated log lines like the ones below:

![Example output from /v1/logs/generate](static/log_generate.png)

## Requirements

- Python 3.11
- [uv](https://docs.astral.sh/uv/)
- [just](https://github.com/casey/just) (optional, for shortcuts)
- A trained model available via MLflow or Azure ML (produced by [`zoo_stream`](../zoo_stream/))
- Enough RAM to load a 1.5B parameter model

## Setup

```bash
cd zoo_serve
uv sync
```

Set your model location. Settings are read from environment variables first, then `src/settings/app_settings.yaml`. If you use `just`, variables in a `.env` file in this directory are loaded automatically; otherwise export them in your shell.

```bash
# .env
MLFLOW_TRACKING_URI=<tracking-uri>
MLFLOW_MODEL_URI=runs:/<run_id>/<artifact_path>
API_KEY_PEPPER=<long-random-string>
```

Change `API_KEY_PEPPER` from the default. It is mixed into the API key hash, so changing it later invalidates existing keys.

### 1. Download the model

```bash
just download     # or: uv run download_model.py
```

This pulls the artifact, merges the LoRA adapter into the base model if needed, and saves the result to `model_cache/merged/`. Pass `--force` to rebuild an existing model.

### 2. Create an API key

```bash
uv run create_api_key.py <name>
```

The key is printed once and only a hash is stored, so copy it right away. Keys start with `zs_`.

### 3. Start the API

```bash
just serve        # or: uv run main.py
```

The server listens on `http://localhost:8000`. On startup it applies any pending database migrations and loads the model. Interactive docs are at `/docs`.

## API

### `POST /v1/logs/generate`

Requires the `X-API-Key` header.

| Field | Type | Default | Notes |
|---|---|---|---|
| `component` | string | required | ZooKeeper component group, e.g. `FastLeaderElection`, `QuorumCnxManager`, `NIOServerCnxn` |
| `state` | string | `NORMAL_OPERATIONAL` | `NORMAL_OPERATIONAL` or `ANOMALOUS_FAILURE` |
| `num_lines` | int | `6` | 1 to 15 |
| `temperature` | float | `0.3` | 0 to 1.5. Low values keep logs well-formed; `0` is greedy decoding |
| `top_p` | float | `0.9` | Greater than 0, up to 1 |

```bash
curl -X POST http://localhost:8000/v1/logs/generate \
  -H "Content-Type: application/json" \
  -H "X-API-Key: zs_your_key_here" \
  -d '{"component": "FastLeaderElection", "state": "ANOMALOUS_FAILURE", "num_lines": 6}'
```

Response:

| Field | Description |
|---|---|
| `lines` | The generated log lines |
| `requested_lines` / `generated_lines` | How many lines were asked for vs. returned |
| `truncated` | `true` if generation hit the token limit before finishing |
| `prompt_tokens` / `completion_tokens` | Token counts |
| `latency_seconds` | Time spent generating |

Errors: `401` for a missing, invalid, or expired key; `503` if the model isn't loaded.

### `GET /health`

No auth required. Returns `status`, `model_loaded`, and `database_ok`.

## Configuration

Defaults live in `src/settings/app_settings.yaml` and can be overridden with environment variables of the same name (uppercase). The most useful ones:

| Setting | Default | Description |
|---|---|---|
| `api_host` / `api_port` | `localhost` / `8000` | Where the server binds |
| `cors_allow_origins` | `*` | Comma-separated list of allowed origins |
| `torch_dtype` | `bfloat16` | `float32`, `bfloat16`, or `float16` |
| `torch_num_threads` | auto | CPU threads used for inference |
| `max_concurrent_generations` | `1` | Simultaneous generations allowed |
| `max_log_lines` | `15` | Upper limit for `num_lines` |
| `max_new_tokens_limit` | `512` | Hard cap on generated tokens |


API keys are stored in a local SQLite database at `data/zoo_serve.db` by default.
