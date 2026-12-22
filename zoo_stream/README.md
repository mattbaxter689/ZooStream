# ZooStream
 
Fine-tuning a small LLM (Qwen 2.5 Coder 1.5B Instruct) on real Apache Zookeeper log data, orchestrated as an Azure ML pipeline, so it can generate/stream realistic example error logs on demand via an API.
 
> **Status:** This project has completed it's initial scoping that I have designed. As of now, I still need to run the updates to the pipeline (Azure ML having issues with capacity at the moment), but this pipeline is completed for v1. For any future updates to the application, they can be found in   [Future Updates](#fun-future-updates).
 
## Overview
 
The goal of this project is to take the [Zookeeper log dataset](dataset/Zookeeper_2k.log) (2k lines of real Zookeeper server logs), use it to fine-tune Qwen 2.5 Coder 1.5B Instruct, and expose the tuned model behind an API that can stream synthetic-but-realistic Zookeeper error logs — useful for testing log pipelines, alerting rules, or observability tooling without needing a live Zookeeper cluster misbehaving on demand.
 
Training and pipeline orchestration run on **Azure Machine Learning**, with hyperparameter search handled by **Optuna**.
 
## Prerequisites
 
- Python 3.11
- [uv](https://docs.astral.sh/uv/) for dependency management
- [just](https://github.com/casey/just) (optional, for the `justfile` shortcuts)
- An Azure subscription with an [Azure Machine Learning workspace](https://learn.microsoft.com/azure/machine-learning/) and a GPU compute cluster. This project utilizes a previous created instance. The proper terraform files for setup an IAM orchestration, as well as compute cluster setup can be found [in this repository](https://github.com/mattbaxter689/AzureGates)
- Azure CLI (`az`), logged in and with the `ml` extension installed, if you plan to run `environment_setup.sh`
- Local weights for `qwen-2.5-coder-1.5b-instruct` sitting two directories above the repo root (see `infra/qwen_asset.yaml`), or an adjusted path pointing at wherever you've downloaded them
## Setup
 
1. **Clone and install dependencies**
```bash
   git clone https://github.com/mattbaxter689/ZooStream.git
   cd ZooStream
   uv sync
```
 
2. **Configure environment variables**
   Create a `.env` file in the repo root with your Azure ML workspace details:
```bash
   AZURE_SUBSCRIPTION_ID=<your-subscription-id>
   AZURE_RESOURCE_GROUP=<your-resource-group>
   AZURE_WORKSPACE_NAME=<your-workspace-name>
```
 
   These are consumed by `settings/orchestrator_config.yaml` via `src/config/loader.py`'s `${VAR}` substitution.
 
3. **Register data assets and the training environment on Azure ML**
```bash
   ./environment_setup.sh
```
**BE AWARE** Trying to load a HuggingFace model downloaded locally will be uploading multiple *gigabytes* at a time and can throttle your internet. To get around this, you can access Azure Cloud Shell. It has the HuggingFace CLI already configured, you just need to download the model and register the asset to your workspace in Azure ML.
 
   This registers two AML data assets (the Zookeeper log dataset and the Qwen model weights) from `infra/zoo_data.yaml` and `infra/qwen_asset.yaml`, then builds and registers the training `Environment` from `infra/Dockerfile` via `infra/create_environment.py`.
 
4. **Run the pipeline**
```bash
   just run
   # equivalent to: uv run main.py
```
 
## Configuration
 
- **`settings/orchestrator_config.yaml`** — workspace, compute cluster, experiment name, and the registered data/model asset names used by the AML pipeline. Validated against `src/config/orchestrator_config.py`.
- **`src/config/training_config.yaml`** — Optuna search space (trial count, epochs, hyperparameter ranges) for the fine-tuning run. Validated against `src/config/training_config.py`.
## Project Status
 
This repo is under active early development. Not yet implemented (stubbed in `main.py`):

## Fun Future Updates
- [ ] Fine-tuning/training pipeline step
    - Due to the cost associated with training these models, and my small GPU in Azure, this Fine-tuning script would only be an example, not actually implemented into the pipeline.
- [ ] Evaluation gate for assessment of models before promotion
    - Due to not in the final scope but as a way to show off the assessment piece, this would be an example script, and not actually implemented into the pipeline
- [ ] Add in tests
- [ ] add in CI workflows at the minimum
