import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from filelock import FileLock
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal
from training.data import DATA, ROOT
from inference.model import MODELS, SYSTEM, tokenizer_for, load_base

RUNS = ROOT / "artifacts/runs"


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    model: Literal[
        "Qwen/Qwen2.5-Coder-0.5B-Instruct", "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    ]
    method: Literal["lora", "qlora"]
    rank: int = Field(16, ge=1, le=128)
    alpha: int = Field(32, ge=1, le=256)
    dropout: float = Field(0.05, ge=0, lt=1)
    learning_rate: float = Field(0.0002, gt=0, le=0.1)
    epochs: int = Field(2, ge=1, le=10)
    batch_size: int = Field(1, ge=1, le=8)
    accumulation: int = Field(8, ge=1, le=128)
    max_length: int = Field(512, ge=64, le=4096)
    seed: int = 42
    max_steps: int = Field(-1, ge=-1, le=50000)
    gradient_checkpointing: bool = True
    save_steps: int = Field(10, gt=0)
    eval_steps: int = Field(5, gt=0)
    target_modules: list[
        Literal[
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ]
    ] = ["q_proj", "k_proj", "v_proj", "o_proj"]


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def encoded(row, tok, limit):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": row["prompt"]},
    ]
    prefix = tok.apply_chat_template(messages, add_generation_prompt=True)
    ids = tok.apply_chat_template(
        messages + [{"role": "assistant", "content": row["answer"]}]
    )
    if ids[: len(prefix)] != prefix or len(ids) > limit:
        return None
    return {
        "input_ids": ids,
        "completion_mask": [0] * len(prefix) + [1] * (len(ids) - len(prefix)),
    }


def train(cfg, run, resume=None, data_path=DATA):
    import torch
    from transformers import TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import Dataset

    set_seed(cfg.seed)
    start = time.perf_counter()
    run.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(data_path.read_bytes()).hexdigest()
    state = {
        "id": run.name,
        "config": cfg.model_dump(),
        "status": "loading",
        "started": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": fingerprint,
        "revision": MODELS[cfg.model],
        "logs": [],
    }
    if resume:
        previous = json.loads((run / "run.json").read_text())
        if (
            previous["dataset_sha256"] != fingerprint
            or previous["config"] != cfg.model_dump()
        ):
            raise ValueError("Resume requires the original dataset and configuration.")

    def save():
        state["seconds"] = time.perf_counter() - start
        atomic(run / "run.json", state)

    save()
    try:
        tok = tokenizer_for(cfg.model)
        model = load_base(cfg.model, cfg.method == "qlora")
        if cfg.method == "qlora":
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=cfg.gradient_checkpointing
            )
        model.config.use_cache = False
        model = get_peft_model(
            model,
            LoraConfig(
                r=cfg.rank,
                lora_alpha=cfg.alpha,
                lora_dropout=cfg.dropout,
                target_modules=cfg.target_modules,
                task_type="CAUSAL_LM",
            ),
        )
        initial = {
            k: v.detach().cpu().clone()
            for k, v in model.named_parameters()
            if v.requires_grad
        }
        samples = json.loads(data_path.read_text())["samples"]

        def subset(split):
            rows = [
                x
                for r in samples
                if r["split"] == split and (x := encoded(r, tok, cfg.max_length))
            ]
            if not rows:
                raise ValueError(f"No usable {split} examples")
            return Dataset.from_list(rows)

        cuda = torch.cuda.is_available()
        state.update(
            status="training",
            device=torch.cuda.get_device_name(0) if cuda else "CPU",
            trainable_parameters=model.get_nb_trainable_parameters()[0],
            parameters=model.get_nb_trainable_parameters()[1],
        )
        save()

        class Record(TrainerCallback):
            def on_log(self, args, trainer_state, control, logs=None, **kwargs):
                record = {
                    k: v for k, v in (logs or {}).items() if isinstance(v, (float, int))
                }
                record.update(
                    step=trainer_state.global_step,
                    tokens=trainer_state.num_input_tokens_seen,
                    gpu_memory_mb=torch.cuda.max_memory_allocated() / 1048576
                    if cuda
                    else None,
                )
                state.update(
                    logs=[*state["logs"], record],
                    step=trainer_state.global_step,
                    total_steps=trainer_state.max_steps,
                )
                save()

        args = SFTConfig(
            output_dir=str(run),
            learning_rate=cfg.learning_rate,
            num_train_epochs=cfg.epochs,
            per_device_train_batch_size=cfg.batch_size,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=cfg.accumulation,
            max_length=cfg.max_length,
            max_steps=cfg.max_steps,
            logging_steps=1,
            save_strategy="steps",
            save_steps=cfg.save_steps,
            save_total_limit=2,
            eval_strategy="steps",
            eval_steps=cfg.eval_steps,
            report_to="none",
            seed=cfg.seed,
            bf16=cuda and torch.cuda.is_bf16_supported(),
            fp16=cuda and not torch.cuda.is_bf16_supported(),
            gradient_checkpointing=cfg.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            use_cpu=not cuda,
            dataloader_pin_memory=cuda,
            include_num_input_tokens_seen=True,
            completion_only_loss=True,
            remove_unused_columns=False,
            optim="adamw_torch",
            save_safetensors=True,
        )
        trainer = SFTTrainer(
            model=model,
            args=args,
            train_dataset=subset("train"),
            eval_dataset=subset("validation"),
            processing_class=tok,
            callbacks=[Record()],
        )
        trainer.train(resume_from_checkpoint=resume)
        val = trainer.evaluate()
        delta = (
            sum(
                (v.detach().cpu() - initial[k]).float().square().sum().item()
                for k, v in model.named_parameters()
                if k in initial
            )
            ** 0.5
        )
        if not delta > 0:
            raise RuntimeError("Adapter did not change during training")
        model.peft_config["default"].base_model_name_or_path = cfg.model
        model.peft_config["default"].revision = MODELS[cfg.model]
        adapter = run / "adapter"
        model.save_pretrained(adapter, save_embedding_layers=False)
        tok.save_pretrained(adapter)
        state.update(
            status="completed",
            validation_loss=val["eval_loss"],
            delta_l2=delta,
            adapter_bytes=(adapter / "adapter_model.safetensors").stat().st_size,
            checkpoints=sorted(p.name for p in run.glob("checkpoint-*")),
        )
        save()
    except BaseException as exc:
        state.update(
            status="failed",
            error=(
                "GPU memory exhausted. Reduce sequence length or use the 0.5B profile."
                if isinstance(exc, torch.OutOfMemoryError)
                else str(exc)
            ),
        )
        save()
        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/default.json")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--resume", type=Path)
    p.add_argument("--id", default=None)
    args = p.parse_args()
    cfg = Config.model_validate_json(args.config.read_text())
    RUNS.mkdir(exist_ok=True, parents=True)
    run = (
        args.resume.resolve().parent
        if args.resume
        else RUNS / (args.id or uuid4().hex[:10])
    )
    if not args.resume and run.exists():
        raise ValueError("Choose a new run ID")
    with FileLock(ROOT / "artifacts/.training.lock", timeout=0):
        train(cfg, run, str(args.resume) if args.resume else None, args.data)


if __name__ == "__main__":
    main()
