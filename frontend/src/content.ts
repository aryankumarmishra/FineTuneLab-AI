import {
  Database,
  SlidersHorizontal,
  Cpu,
  ChartNoAxesColumn,
  Terminal,
  Brush,
  Braces,
  Radio,
} from "lucide-react";
export const stages = [
  {
    name: "Dataset",
    icon: Database,
    color: "teal",
    desc: "Collect Python instruction pairs.",
    detail:
      "Collect original Python tutoring examples and optional licensed CPython documentation. Keep each answer, source and task family together.",
    tech: "Python · JSON",
    path: "/dataset",
  },
  {
    name: "Cleaning",
    icon: Brush,
    color: "teal",
    desc: "Remove invalid or repeated samples.",
    detail:
      "Normalize text, parse fenced Python, remove exact and near duplicates, and keep related task families within one split.",
    tech: "Python AST · Shingles",
    path: "/dataset",
  },
  {
    name: "Tokenization",
    icon: Braces,
    color: "blue",
    desc: "Format prompts for the model.",
    detail:
      "Use the pinned Qwen tokenizer and chat template. Mask the system and user tokens so only the assistant answer contributes to training loss.",
    tech: "Transformers · Datasets",
    path: "/dataset",
  },
  {
    name: "Base model",
    icon: Cpu,
    color: "blue",
    desc: "Load the original Qwen checkpoint.",
    detail:
      "The default checkpoint is Qwen2.5-Coder-1.5B-Instruct. An explicit 0.5B profile makes CPU experiments practical.",
    tech: "Qwen · PyTorch",
    path: "/documentation",
  },
  {
    name: "Fine-tuning",
    icon: SlidersHorizontal,
    color: "purple",
    desc: "Specialize with LoRA or QLoRA.",
    detail:
      "Train adapter matrices while the base weights stay frozen. The QLoRA profile stores base weights in 4-bit NF4 on a compatible GPU.",
    tech: "PEFT · TRL · BitsAndBytes",
    path: "/training",
  },
  {
    name: "Evaluation",
    icon: ChartNoAxesColumn,
    color: "amber",
    desc: "Test on held-out coding tasks.",
    detail:
      "Generate one answer per task and run the tests in resource-limited containers with networking disabled. Record failures alongside successes.",
    tech: "Docker · Python",
    path: "/evaluation",
  },
  {
    name: "Inference API",
    icon: Radio,
    color: "purple",
    desc: "Stream model output to the client.",
    detail:
      "A single model worker processes the original and adapted variants with identical decoding settings. Server-sent events carry pieces of each response.",
    tech: "FastAPI · SSE · SQLite",
    path: "/playground",
  },
  {
    name: "Playground",
    icon: Terminal,
    color: "pink",
    desc: "Compare generated responses.",
    detail:
      "Enter a Python prompt once, inspect both responses, and compare measured latency, token counts and generation speed.",
    tech: "React · TypeScript · Monaco",
    path: "/playground",
  },
];
export const docs = [
  [
    "Language models",
    "A language model predicts the next token, a small piece of text, given the tokens before it. A Python assistant uses this ability to generate code and explanations. A fluent answer can still contain an error.",
  ],
  [
    "Supervised fine-tuning",
    "Training examples pair an instruction with a desired answer. The training loop increases the probability of the answer tokens. For example, a prompt about a mutable default argument pairs with a corrected function and an explanation.",
  ],
  [
    "LoRA adapters",
    "LoRA freezes the original weights W and learns two smaller matrices A and B. During generation the layer uses W + (alpha / rank) × BA. The saved adapter contains the learned update and can be loaded alongside the original model.",
  ],
  [
    "QLoRA & quantization",
    "Quantization represents weights using fewer bits. QLoRA stores the frozen base weights in 4-bit NF4 and trains a higher-precision LoRA adapter. Activations, gradients and optimizer state still use memory.",
  ],
  [
    "Parameter efficiency",
    "An adapter updates a fraction of the parameters. This reduces optimizer memory and makes it practical to save several specializations for one base checkpoint. Rank controls the capacity of the update.",
  ],
  [
    "Limitations",
    "Six training steps on a small original dataset check that the pipeline works. Four coding tasks cannot establish broad coding ability. Base training data may already contain similar tasks. Review generated code before use.",
  ],
];
