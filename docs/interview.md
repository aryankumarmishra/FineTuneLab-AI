# Technical interview questions

**Why use LoRA on a laptop GPU?** Freezing the base removes the need to store optimizer moments and gradients for every model weight. Our smoke adapter trained 540,672 parameters and occupies about 2.07 MiB on disk.

**Where does QLoRA save memory?** NF4 compresses the frozen weights. Double quantization compresses quantization constants. Intermediate activations and the adapter still require working memory. Sequence length, batch size and checkpointing influence the peak.

**Why mask the prompt?** The training target is the assistant answer conditioned on the instruction. Computing loss only on completion tokens matches that objective and avoids rewarding the model for repeating user instructions.

**How do you prevent leakage?** Normalize and deduplicate prompts and targets, detect shingle overlap, and assign entire task families to one split. Benchmark prompts live outside the training corpus. Semantic overlap and pretraining contamination are harder to eliminate.

**How do you demonstrate learning actually occurred?** Compare the trainable matrices before and after optimization, save their safetensors, reload the adapter, and generate outputs from the same base with and without it. Nonzero weight change confirms updates. Generalization requires held-out evidence.

**How do you make the comparison fair?** Use the same pinned model, prompt, chat template, precision, token cap and sampling settings. Reuse a single model for the live comparison, disabling its adapter for the original response. Serialize requests to protect memory.

**What is pass@1?** Generate one answer for each problem and count the fraction of problems passing all of their tests. The individual unit-test pass rate gives partial credit. A four-problem score changes by 25 percentage points for one problem.

**Why can lower validation loss coexist with equal or worse correctness?** Loss measures reference-token probabilities. Functional correctness depends on complete executable behavior and edge cases. Few-shot benchmarks can change noticeably with formatting and length limits.

**How is generated code isolated?** The offline evaluator starts a fresh restricted container per case. The container has no network, a read-only filesystem, a non-root UID, CPU and memory limits, and a deadline. The web process has no Docker socket.

**What happens after an interrupted training job?** The trainer restores model, optimizer, scheduler, RNG and step state from a checkpoint. The launcher verifies that the dataset digest and configuration match before resuming.

**What would you measure next?** Repeat runs across seeds on verified hardware, increase the independent test set, use stratified error analysis, and compare QLoRA and LoRA at matched inference precision.
