import { isSnapshot } from "./navigation";
export type Sample = {
  id: string;
  prompt: string;
  answer: string;
  category: string;
  family: string;
  tokens: number;
  split: string;
  source: string;
  license: string;
};
export type Stats = {
  total: number;
  categories: Record<string, number>;
  splits: Record<string, number>;
  lengths: Record<string, number>;
  tokens: number;
  sources: string[];
  licenses: string[];
  audit: Record<string, number>;
};
export type Run = {
  id: string;
  status: string;
  started: string;
  step?: number;
  total_steps?: number;
  seconds: number;
  device?: string;
  validation_loss?: number;
  adapter_bytes?: number;
  trainable_parameters?: number;
  parameters?: number;
  delta_l2?: number;
  error?: string;
  config: Record<string, any>;
  logs: Record<string, number>[];
  checkpoints?: string[];
};
export type Summary = {
  variant: string;
  pass_at_1: number;
  test_pass_rate: number;
  syntax_validity: number;
  instruction_score: number;
  latency_s: number;
  tokens_per_second: number;
  validation_loss: number;
  model_bytes: number;
  adapter_bytes: number;
  gpu_peak_mb: number | null;
  device: string;
  precision: string;
};
export type Question = {
  id: string;
  variant: string;
  prompt: string;
  response: string;
  passed: number;
  tests: number;
  tokens: number;
  seconds: number;
  tokens_per_second: number;
};
export type Report = {
  model: string;
  created: string;
  summary: Summary[];
  questions: Question[];
  tasks: number;
  max_tokens: number;
};
export type Workspace = {
  models: {
    model: string;
    mode: string;
    adapter: string | null;
    state: string;
    error: string | null;
  };
  stats: Stats;
  runs: Run[];
  report: Report;
  metrics: {
    gpu: { name: string; utilization: number } | null;
    generations: number;
  };
};
type Snapshot = { workspace: Workspace; samples: Sample[] };
let snapshotPromise: Promise<Snapshot> | undefined;
function snapshot() {
  if (!snapshotPromise)
    snapshotPromise = fetch(import.meta.env.BASE_URL + "recorded.json")
      .then((r) => {
        if (!r.ok)
          throw Error("Unable to load the recorded research snapshot.");
        return r.json();
      })
      .catch((e) => {
        snapshotPromise = undefined;
        throw e;
      });
  return snapshotPromise!;
}
let expandedPromise: Promise<{ stats: Stats; samples: Sample[] }> | undefined;
function expanded() {
  if (!expandedPromise)
    expandedPromise = fetch(import.meta.env.BASE_URL + "expanded.json")
      .then((r) => {
        if (!r.ok) throw Error("Expanded corpus unavailable.");
        return r.json();
      })
      .catch((e) => {
        expandedPromise = undefined;
        throw e;
      });
  return expandedPromise!;
}
export async function api<T>(url: string, signal?: AbortSignal): Promise<T> {
  if (isSnapshot && url.startsWith("dataset/stats?"))
    return (
      url.includes("expanded")
        ? (await expanded()).stats
        : (await snapshot()).workspace.stats
    ) as T;
  if (isSnapshot && url.startsWith("dataset/samples?")) {
    const p = new URLSearchParams(url.split("?")[1]),
      { samples } =
        p.get("corpus") === "expanded" ? await expanded() : await snapshot(),
      offset = Number(p.get("offset") || 0),
      limit = Number(p.get("limit") || 20);
    const rows = samples.filter(
      (r) =>
        (!p.get("category") || r.category === p.get("category")) &&
        (!p.get("split") || r.split === p.get("split")) &&
        (r.prompt + " " + r.answer)
          .toLowerCase()
          .includes((p.get("q") || "").toLowerCase()),
    );
    return {
      total: rows.length,
      samples: rows.slice(offset, offset + limit),
    } as T;
  }
  const res = await fetch("/api/" + url, { signal });
  if (!res.ok) throw Error("Workspace request failed (" + res.status + ").");
  return res.json();
}
export async function workspace(): Promise<Workspace> {
  if (isSnapshot) return (await snapshot()).workspace;
  const [models, stats, history, report, metrics] = await Promise.all([
    api<Workspace["models"]>("models"),
    api<Stats>("dataset/stats"),
    api<{ runs: Run[] }>("training/history"),
    api<Report>("evaluation/results"),
    api<Workspace["metrics"]>("system/metrics"),
  ]);
  return { models, stats, runs: history.runs, report, metrics };
}
export const paths = [
  "/",
  "/playground",
  "/dataset",
  "/training",
  "/evaluation",
  "/architecture",
  "/documentation",
  "/about",
];
export const repo = "https://github.com/aryankumarmishra/FineTuneLab-AI";
export const short = (n: number) =>
  n >= 1e6
    ? (n / 1e6).toFixed(1) + "M"
    : n >= 1e3
      ? (n / 1e3).toFixed(1) + "K"
      : String(n);
