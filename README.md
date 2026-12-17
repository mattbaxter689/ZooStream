# ZooStream
 
Fine-tune a small LLM on real Apache ZooKeeper logs, then serve it behind an API that generates realistic synthetic log windows on demand. Handy for testing log pipelines, alerting rules, or observability tooling without needing a real cluster to misbehave.
 
## How it fits together
 
```
Zookeeper_2k.log ──► zoo_stream ──► fine-tuned LoRA adapter ──► zoo_serve ──► /v1/logs/generate
 (raw logs)        (Azure ML + Optuna)   (MLflow / Azure ML)    (FastAPI, CPU)
```
 
| Project | What it does |
|---|---|
| [`zoo_stream/`](zoo_stream/) | Training side. Parses the raw ZooKeeper logs into labelled sliding windows (normal vs. anomalous), then fine-tunes a Qwen 2.5 1.5B model with LoRA as an Azure ML pipeline. |
| [`zoo_serve/`](zoo_serve/) | Serving side. A FastAPI app that loads the merged model on CPU and generates log lines, protected by API keys. |
 
The prompt format used at training time and serving time must stay in sync (`build_sft_dataset` in `zoo_stream` and `src/prompts.py` in `zoo_serve`).
 
## Quick start
 
Both projects use [uv](https://docs.astral.sh/uv/) and Python 3.11, and ship a `justfile` with shortcuts.
 
1. **Train** (needs an Azure ML workspace): see [`zoo_stream/README.md`](zoo_stream/README.md).
2. **Serve**: see [`zoo_serve/README.md`](zoo_serve/README.md).
 
```bash
cd zoo_serve
uv sync
just download                      # fetch + merge the trained model
uv run create_api_key.py my-app    # create an API key
just serve                         # start the API on http://localhost:8000
```

## Improvements
## Zoo API:
- Request logging with structlog
    - request storing to table?
- Rate limiting per API key
- Readme for API

## Zoo Model
- Update training data to both structured lines but time based
- Update training script if needed based on changes
- Add logging callback to store parameters alongside checkpoints
- Model promotion and register jobs
- Model tuning script? Not essential. Above are the important pieces
- Custom model loading pyfunc style function? Need to investigate. Could also merge model and adapter and log to mlflow

## Zoo API Again
- Adjust prompt to model based on new structure
- Update response schema
- Update model service
- Update stream and batch endpoints
