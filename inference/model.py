"""One shared, lazily loaded model. Callers serialize adapter selection and generation."""

import contextlib
import hashlib
from functools import lru_cache
from pathlib import Path
import os
import threading
import time

MODELS = {
    "Qwen/Qwen2.5-Coder-1.5B-Instruct": "2e1fd397ee46e1388853d2af2c993145b0f1098a",
    "Qwen/Qwen2.5-Coder-0.5B-Instruct": "ea3f2471cf1b1f0db85067f1ef93848e38e88c25",
}
DEFAULT = next(iter(MODELS))
SYSTEM = "You are a helpful Python programming tutor. Follow the user's instructions precisely."


WEIGHT_SHA256 = {
    "Qwen/Qwen2.5-Coder-1.5B-Instruct": "c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8",
    "Qwen/Qwen2.5-Coder-0.5B-Instruct": "f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44",
}


@lru_cache(maxsize=2)
def verify_weights(model_id, path, mtime, size):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHT_SHA256[model_id]:
            raise ValueError(
                "Local checkpoint does not match the selected model revision."
            )


def location(model_id):
    revision = MODELS[model_id]
    source = os.environ.get("MODEL_PATH")
    if source:
        path = Path(source) / "model.safetensors"
        stat = path.stat()
        verify_weights(model_id, path, stat.st_mtime_ns, stat.st_size)
    return source or model_id, revision


def tokenizer_for(model_id):
    from transformers import AutoTokenizer

    source, revision = location(model_id)
    return AutoTokenizer.from_pretrained(
        source, revision=revision, padding_side="right"
    )


def load_base(model_id, nf4=False):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    cuda = torch.cuda.is_available()
    if nf4 and not cuda:
        raise ValueError("4-bit NF4 training requires a CUDA GPU.")
    torch.set_num_threads(int(os.getenv("TORCH_THREADS", "2")))
    dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if cuda
        else torch.float32
    )
    config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        if nf4
        else None
    )
    source, revision = location(model_id)
    return AutoModelForCausalLM.from_pretrained(
        source,
        revision=revision,
        torch_dtype=dtype,
        device_map={"": "cuda:0" if cuda else "cpu"},
        quantization_config=config,
    )


class Engine:
    def __init__(self, model_id, adapter=None, nf4=False):
        self.model_id = model_id
        self.tokenizer = tokenizer_for(model_id)
        self.model = load_base(model_id, nf4)
        self.adapter = adapter
        if adapter:
            from peft import PeftModel, PeftConfig

            config = PeftConfig.from_pretrained(adapter)
            if config.base_model_name_or_path != model_id:
                raise ValueError("Adapter and requested base model differ.")
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def generate(
        self, prompt, variant, temperature, max_tokens, stop=None, timeout=180
    ):
        import torch
        from transformers import (
            TextIteratorStreamer,
            StoppingCriteria,
            StoppingCriteriaList,
            set_seed,
        )

        if variant != "base" and not self.adapter:
            raise ValueError("Train or install a matching adapter first.")
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ]
        ids = self.tokenizer.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)
        if ids.shape[-1] > 2048:
            raise ValueError("Prompt exceeds 2,048 input tokens.")
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        started = time.perf_counter()
        deadline = started + timeout

        class Cancel(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return (
                    stop is not None and stop.is_set()
                ) or time.perf_counter() >= deadline

        result = {}

        def worker():
            try:
                set_seed(42)
                manager = (
                    self.model.disable_adapter()
                    if self.adapter and variant == "base"
                    else contextlib.nullcontext()
                )
                with manager, torch.inference_mode():
                    out = self.model.generate(
                        ids,
                        attention_mask=torch.ones_like(ids),
                        max_new_tokens=max_tokens,
                        do_sample=temperature > 0,
                        temperature=temperature if temperature else None,
                        top_p=1.0 if temperature else None,
                        top_k=0 if temperature else None,
                        streamer=streamer,
                        stopping_criteria=StoppingCriteriaList([Cancel()]),
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
                result["tokens"] = out.shape[-1] - ids.shape[-1]
            except Exception as exc:
                result["error"] = str(exc)
                streamer.end()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        try:
            for chunk in streamer:
                if chunk:
                    yield {"type": "delta", "variant": variant, "text": chunk}
        finally:
            thread.join()
        if "error" in result:
            raise RuntimeError(result["error"])
        seconds = time.perf_counter() - started
        yield {
            "type": "done",
            "variant": variant,
            "seconds": seconds,
            "tokens": result["tokens"],
            "tokens_per_second": result["tokens"] / seconds,
            "timed_out": time.perf_counter() >= deadline,
        }
