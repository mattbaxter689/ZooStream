import asyncio
import time
import structlog
from torch import set_num_threads, get_num_threads
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import Settings
from src.prompts import build_instruction
from src.schemas import GenerationRequest, GenerationResponse

logger = structlog.get_logger("model_service")


class ModelNotReadyError(RuntimeError):
    pass


class ModelService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = None
        self.tokenizer = None
        self.stop_token_ids: list[int] = []

        # this limits simultaneous generation so requests don't fight for CPU
        self.semaphore = asyncio.Semaphore(settings.max_concurrent_generations)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def load(self) -> None:
        path = self.settings.merged_model_path
        if not path.exists():
            raise ModelNotReadyError(
                f"No model found at {path}. Run `uv run download_model.py` first"
            )

        if self.settings.torch_num_threads:
            set_num_threads(self.settings.torch_num_threads)

        logger.info(
            f"Loading model from {path} (dtype={self.settings.torch_dtype}, threads={get_num_threads()})"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Training taught the model to end it's answer with the eos token. The base model
        # geneartion_config may not have it as a stop token, so pass i explicitly
        end_id = self.tokenizer.convert_tokens_to_ids(self.settings.eos_token)
        if end_id is None or end_id == self.tokenizer.unk_token_id:
            raise ModelNotReadyError(
                f"EOS_TOEN {self.settings.eos_token!r} is not in the tokenizer vocabulary"
            )

        self.stop_token_ids = sorted(
            {i for i in (end_id, self.tokenizer.eos_token_id) if i is not None}
        )

        # Fail fast on a config mistake instead of first request
        if self.settings.use_chat_template and not getattr(
            self.tokenizer, "chat_template", None
        ):
            raise ModelNotReadyError(
                "USE_CHAT_TEMPLATE=true but this tokenizer has no chat template"
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=getattr(torch, self.settings.torch_dtype),
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        logger.info("Model loaded")

    def _format_prompt(self, instruction: str) -> tuple[bool, str]:
        """
        Wrap the instruction exactly as in training. Returns (text, add_special_tokens)
        """

        if self.settings.use_chat_template:
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": instruction}],
                tokenize=False,
                add_generation_prompt=True,
            )
            # Chat template already includes BOS, etc
            return text, False

        template = self.settings.prompt_template.replace("\\n", "\n")
        return template.replace("{instruction}", instruction), True

    def generate(self, req: GenerationRequest) -> GenerationResponse:
        """
        Blocking; call via run_in_threadpool from async
        """
        if not self.is_loaded:
            raise ModelNotReadyError("Model is not loaded")

        started = time.perf_counter()
        instruction = build_instruction(req.num_lines, req.state, req.component)
        text, add_special = self._format_prompt(instruction)
        inputs = self.tokenizer(
            text, return_tensors="pt", add_special_tokens=add_special
        )
        prompt_tokens = inputs["input_ids"].shape[1]

        # Size thebudget to number of lines requested
        max_new = min(
            self.settings.max_new_tokens_limit,
            req.num_lines * self.settings.tokens_per_log_line + 32,
        )

        # No repetition penalty: log lines are naturally repetitive
        # Penalty would push model away from correct input
        gen_kwargs = {
            "max_new_tokens": max_new,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.stop_token_ids,
        }
        if req.temperature > 0:
            gen_kwargs.update(
                do_sample=True, temperature=req.temperature, top_p=req.top_p
            )
        else:
            gen_kwargs.update(do_sample=False)

        with torch.inference_mode():
            output = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = output[0, prompt_tokens:]
        raw = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

        # One log record per line. If the model ran past the requested
        # count, keep only what was asked for
        lines = [ln for ln in (x.strip() for x in raw.splitlines()) if ln][
            : req.num_lines
        ]

        return GenerationResponse(
            lines=lines,
            requested_lines=req.num_lines,
            generated_lines=len(lines),
            truncated=int(new_tokens.shape[0]) >= max_new
            and int(new_tokens[-1]) not in self.stop_token_ids,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(new_tokens.shape[0]),
            latency_seconds=round(time.perf_counter() - started, 3),
        )
