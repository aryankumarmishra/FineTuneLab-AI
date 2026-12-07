---
base_model: Qwen/Qwen2.5-Coder-0.5B-Instruct
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
tags: [lora, python, educational, text-generation]
---

# FineTuneLab Python smoke adapter

Aryan Kumar Mishra's FineTuneLab AI workspace specializes Qwen2.5-Coder-0.5B-Instruct with a small supervised LoRA experiment. Use the adapter for pipeline demonstrations and reproducible comparisons.

| Property | Recorded run |
|---|---|
| Base revision | ea3f2471cf1b1f0db85067f1ef93848e38e88c25 |
| Dataset | 40 original MIT-licensed instruction pairs, 32 training, 4 validation, 4 test |
| Update | Query and value projection adapters, rank 8, alpha 16 |
| Optimization | AdamW, 0.0002 initial learning rate, linear decay, seed 42 |
| Hardware and precision | CPU, float32 |
| Steps | 6 optimizer updates, 430 formatted input tokens |
| Trainable parameters | 540,672 |
| Weight change | L2 distance 0.244921 from adapter initialization |
| Adapter tensor file | 2,175,168 bytes |
| Scope | Integration smoke test, partial epoch |

Load the pinned base, attach the adapter with PEFT, and use the original Qwen chat template. The repository's training command also saves the tokenizer alongside new adapters. The GitHub source omits redundant tokenizer vocabulary files. The Hub publication script restores them from the pinned base.

A small coding model can produce incorrect code, misleading explanations and incomplete responses. Review its output. The four-task benchmark has wide uncertainty. The larger CPython corpus was prepared separately. There is no measured QLoRA or 1.5B training result in this release.

The base model is distributed under Apache-2.0. FineTuneLab application code and original training examples use the project's MIT license. The versioned evaluation report records exact generated outputs, settings, hashes, device and measured metrics.
