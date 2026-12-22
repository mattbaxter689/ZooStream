from typing import Any

MODEL_NAME = "Qwen-Zookeeper-Producer"
BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

CARDS: dict[str, Any] = {
    "license": "apache-2.0",
    "tags": [
        "text-generation",
        "qlora",
        "lora",
        "qwen2",
        "log-generation",
        "zookeeper",
        "azure-ml",
        "peft",
    ],
    "summary": (
        "A QLoRA adapter on top of Qwen2.5-Coder-1.5B-Instruct that generates "
        "realtistic Apache ZooKeeper server logs on request. For example: "
        "'Generate 40 ZooKeeper logs lines simluating leader election'. Or "
        "'Generate me 20 seconds of synthetic ZooKeeper logs, simulating an error spike'"
    ),
    "maintainer": "Matthew Baxter",
    "intended_use": [
        "Producing synthetic ZooKeeper logs to test log pipelines, parsers, and alerting rules",
        "Demos and load tests of observability tooling without a misbehaving live cluster",
    ],
    "out_of_scope": [
        "Incident forensics or anything that treats output as real telemetry",
        "Generating logs for software other than ZooKeeper",
    ],
    "limitations": [
        "Trained on a small sample of logs from one cluster; IPs, session ids and zxids are invented",
        "Output uses relative offsets (+HH:MM:SS.mmm) instead of wall-clock timestamps",
        "A runtime wrapper must add the real time",
        "Long generations can drift or repeat; check the distinct line ration on your own prompts",
        "Evaluated on a held-out, time-blocked split of the same cluster only",
    ],
    "output_format": "+HH:MM:SS.mmm - Level [thread@line] - message",
}

_HPARAM_KEYS = [
    "num_train_epochs",
    "learning_rate",
    "weight_decay",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "lr_scheduler_type",
    "warmup_ratio",
    "optim",
    "max_length",
    "bf16",
]


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items)


def _fmt(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def build_model_card(
    metadata: dict[str, Any],
    params: dict[str, Any],
    context: dict[str, Any],
) -> str:
    """Render the final README.md. 'context' is what train.py passes in"""
    args = params.get("training_args", {})
    lora = context.get("lora", {})
    data = context.get("data", {})
    best = metadata.get("best_metric", {})

    front_matter = "\n".join(
        [
            "---",
            f"base_model: {BASE_MODEL_ID}",
            "library_name: peft",
            "pipeline_tag: text-generation",
            f"license: {CARD['license']}",
            "tags:",
            *[f"- {t}" for t in CARD["tags"]],
            "---",
        ]
    )

    hparam_rows = "\n".join(
        f"| {k} | {_fmt(args[k])} |" for k in _HPARAM_KEYS if k in args
    )
    lora_rows = "\n".join(f"| lora_{k} | {_fmt(v)} |" for k, v in lora.items())
    data_rows = "\n".join(f"| {k} | {_fmt(v)} |" for k, v in data.items())

    return f"""{front_matter}

# {MODEL_NAME}

{CARD["summary"]}

- **Base model:** `{BASE_MODEL_ID}`
- **Method:** LoRA (QLoRA-style 4-bit base during training), adapter weights only
- **Maintainer:** {CARD["maintainer"]}
- **Azure ML run:** `{params.get("azureml_run_id") or "n/a"}`

## Intended use

{_bullets(CARD["intended_use"])}

**Out of scope**

{_bullets(CARD["out_of_scope"])}

## Output format

Each record looks like:

```
{CARD["output_format"]}
```

Stack-trace continuation lines follow the record they belong to.

## How to use

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("{BASE_MODEL_ID}")
base = AutoModelForCausalLM.from_pretrained("{BASE_MODEL_ID}", device_map="auto")
model = PeftModel.from_pretrained(base, "<path-to-this-adapter>")

messages = [{{"role": "user", "content": "Generate 30 ZooKeeper log lines simulating a leader election."}}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Training data

{data_rows or "n/a"}

Instruction/output pairs built from windows of ZooKeeper server logs. Splits are
time-blocked with an embargo gap, so neighbouring log lines never straddle
train/val/test.

## Training procedure

| Hyperparameter | Value |
|---|---|
{hparam_rows}
{lora_rows}

## Evaluation

| Item | Value |
|---|---|
| Selection metric | {best.get("metric_name")} |
| Best value (validation) | {_fmt(best.get("value"))} |
| Selected checkpoint | `{metadata.get("best_checkpoint")}` |
| Steps trained | {metadata.get("training_stats", {}).get("global_step")} |

Held-out test results and champion/challenger comparisons are produced by the
separate evaluation step and stored with the registered model version.

## Limitations

{_bullets(CARD["limitations"])}
"""
