import { motion, useReducedMotion } from "framer-motion";
import { route, reportUrl, isSnapshot } from "./navigation";
import { useEffect, useState } from "react";
import {
  Activity,
  ArrowDownToLine,
  ArrowUpRight,
  BookOpen,
  Boxes,
  Braces,
  Check,
  ChevronDown,
  ChevronRight,
  Clock,
  Cpu,
  Database,
  FileCode2,
  FlaskConical,
  Gauge,
  Github,
  Layers3,
  Search,
  ShieldCheck,
  Timer,
} from "lucide-react";
import {
  AreaChart,
  Area,
  BarChart,
  Bar,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  Legend,
} from "recharts";
import Markdown from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import { Workspace, Sample, Summary, api, repo, short } from "./data";
import { stages, docs } from "./content";
import { Stat, Heading, Link } from "./main";
export function Answer({ text }: { text: string }) {
  return (
    <div className="markdown">
      <Markdown rehypePlugins={[rehypeHighlight]}>{text}</Markdown>
    </div>
  );
}
const tip = {
  background: "#151c30",
  color: "#f6f7ff",
  border: "1px solid #394158",
  borderRadius: 7,
  fontSize: 12,
};
function Distribution({
  title,
  values,
  color = "purple",
}: {
  title: string;
  values: Record<string, number>;
  color?: string;
}) {
  const max = Math.max(...Object.values(values), 1);
  return (
    <section className="panel pad">
      <h2>{title}</h2>
      <div className="distribution">
        {Object.entries(values).map(([k, n]) => (
          <div key={k}>
            <span>{k}</span>
            <div>
              <i className={color} style={{ width: (100 * n) / max + "%" }} />
            </div>
            <code>{n}</code>
          </div>
        ))}
      </div>
    </section>
  );
}
export function Dataset({ d }: { d: Workspace }) {
  const [corpus, setCorpus] = useState("smoke"),
    [stats, setStats] = useState(d.stats);
  useEffect(() => {
    const c = new AbortController();
    api<typeof stats>("dataset/stats?corpus=" + corpus, c.signal)
      .then((s) => {
        if (!c.signal.aborted) setStats(s);
      })
      .catch((e) => {
        if (!c.signal.aborted) setErr(e.message);
      });
    return () => c.abort();
  }, [corpus]);
  const [q, setQ] = useState(""),
    [cat, setCat] = useState(""),
    [split, setSplit] = useState(""),
    [offset, setOffset] = useState(0),
    [rows, setRows] = useState<Sample[]>([]),
    [total, setTotal] = useState(0),
    [open, setOpen] = useState(""),
    [err, setErr] = useState(""),
    [busy, setBusy] = useState(true);
  useEffect(() => {
    const ctrl = new AbortController();
    setBusy(true);
    const timer = setTimeout(
      () =>
        api<{ total: number; samples: Sample[] }>(
          "dataset/samples?" +
            new URLSearchParams({
              corpus,
              q,
              category: cat,
              split,
              offset: String(offset),
              limit: "8",
            }),
          ctrl.signal,
        )
          .then((x) => {
            setRows(x.samples);
            setTotal(x.total);
            setErr("");
            setBusy(false);
          })
          .catch((e) => {
            if (!ctrl.signal.aborted) {
              setErr(e.message);
              setBusy(false);
            }
          }),
      120,
    );
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [corpus, q, cat, split, offset]);
  return (
    <>
      <div className="toolbar">
        <label>
          Dataset{" "}
          <select
            aria-label="Dataset collection"
            value={corpus}
            onChange={(e) => {
              setCorpus(e.target.value);
              setOffset(0);
              setQ("");
              setCat("");
              setSplit("");
              setOpen("");
            }}
          >
            <option value="smoke">Original smoke dataset</option>
            <option value="expanded">Expanded CPython corpus</option>
          </select>
        </label>
        <span className="soft">
          {corpus === "smoke"
            ? "Used in the recorded training run"
            : "Prepared for larger training runs"}
        </span>
      </div>
      <div className="stats3">
        <Stat
          icon={Database}
          label="Dataset size"
          value={stats.total}
          note="Clean instruction pairs"
          color="teal"
        />
        <Stat
          icon={Braces}
          label="Token count"
          value={short(stats.tokens)}
          note="Including chat formatting"
          color="blue"
        />
        <Stat
          icon={Boxes}
          label="Task categories"
          value={Object.keys(stats.categories).length}
          note={stats.licenses.join(" · ")}
        />
      </div>
      <section className="panel pad">
        <Heading label="Sample explorer" />
        <div className="filters">
          <label className="search">
            <Search size={16} />
            <input
              placeholder="Search instructions or answers…"
              aria-label="Search samples"
              value={q}
              onChange={(e) => {
                setQ(e.target.value);
                setOffset(0);
              }}
            />
          </label>
          <select
            aria-label="Category"
            value={cat}
            onChange={(e) => {
              setCat(e.target.value);
              setOffset(0);
            }}
          >
            <option value="">All categories</option>
            {Object.keys(stats.categories).map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
          <select
            aria-label="Split"
            value={split}
            onChange={(e) => {
              setSplit(e.target.value);
              setOffset(0);
            }}
          >
            <option value="">All splits</option>
            {Object.keys(stats.splits).map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        </div>
        {err && <p role="alert">{err}</p>}
        {busy ? (
          <div className="skeleton">Loading samples…</div>
        ) : rows.length ? (
          rows.map((r) => (
            <div className="sample" key={r.id}>
              <button
                onClick={() => setOpen(open === r.id ? "" : r.id)}
                aria-expanded={open === r.id}
              >
                <span>
                  <span className="mini-tag">{r.category}</span>
                  <b>{r.prompt}</b>
                </span>
                <ChevronDown size={16} />
              </button>
              {open === r.id && (
                <div className="sample-answer">
                  <Answer text={r.answer} />
                  <small>
                    {r.tokens} tokens · {r.split} · {r.source} · {r.license}
                  </small>
                </div>
              )}
            </div>
          ))
        ) : (
          <p className="empty">No samples match these filters.</p>
        )}
        <div className="pagination">
          <span>
            {total ? offset + 1 : 0}–{Math.min(offset + 8, total)} of {total}
          </span>
          <button disabled={!offset} onClick={() => setOffset(offset - 8)}>
            Previous
          </button>
          <button
            disabled={offset + 8 >= total}
            onClick={() => setOffset(offset + 8)}
          >
            Next
          </button>
        </div>
      </section>
      <div className="cols2">
        <Distribution title="Category distribution" values={stats.categories} />
        <Distribution
          title="Token lengths"
          values={stats.lengths}
          color="teal"
        />
      </div>
      <div className="panel pad">
        <h2>Dataset splits</h2>
        <div className="split-bar">
          {Object.entries(stats.splits).map(([k, n]) => (
            <i
              key={k}
              className={k}
              style={{ width: (100 * n) / stats.total + "%" }}
            />
          ))}
        </div>
        <div className="stack">
          {Object.entries(stats.splits).map(([k, n]) => (
            <code key={k}>
              {k} · {n}
            </code>
          ))}
        </div>
        <p>
          Task families stay in one split. The preparation step removes
          normalized duplicates and overlapping three-word sequences.
        </p>
        <details>
          <summary>Sources and licenses</summary>
          {stats.sources.map((s) => (
            <p key={s}>{s}</p>
          ))}
          <p>Licenses in this dataset: {stats.licenses.join(", ")}.</p>
        </details>
      </div>
    </>
  );
}
export function Training({ d }: { d: Workspace }) {
  const [id, setId] = useState(d.runs[0]?.id),
    r = d.runs.find((x) => x.id === id) || d.runs[0];
  if (!r)
    return (
      <div className="empty panel">
        No training runs recorded. Use the local training command in the README
        to start one.
      </div>
    );
  const chart = Array.from(new Set(r.logs.map((l) => l.step))).map((step) =>
    Object.assign({ step }, ...r.logs.filter((l) => l.step === step)),
  );
  return (
    <>
      <div className="toolbar">
        <label>
          Training run{" "}
          <select value={r.id} onChange={(e) => setId(e.target.value)}>
            {d.runs.map((x) => (
              <option key={x.id}>{x.id}</option>
            ))}
          </select>
        </label>
        <span className="mini-tag">{r.status}</span>
      </div>
      <div className="stats3">
        <Stat
          icon={Activity}
          label="Training steps"
          value={(r.step || 0) + " / " + (r.total_steps || "—")}
          note={r.config.method.toUpperCase() + " · " + (r.device || "Loading")}
        />
        <Stat
          icon={Clock}
          label="Duration"
          value={r.seconds.toFixed(1) + " s"}
          note="Recorded wall time"
          color="blue"
        />
        <Stat
          icon={Layers3}
          label="Trainable parameters"
          value={short(r.trainable_parameters || 0)}
          note={
            r.adapter_bytes
              ? (r.adapter_bytes / 1048576).toFixed(2) + " MiB adapter"
              : "Adapter pending"
          }
          color="teal"
        />
      </div>
      {r.error && <p className="notice">{r.error}</p>}
      <section className="panel pad">
        <Heading label="Loss over training steps" />
        <div className="chart">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={chart}>
              <CartesianGrid
                vertical={false}
                stroke="#33394d"
                strokeDasharray="3 5"
              />
              <XAxis dataKey="step" stroke="#9198ae" />
              <YAxis stroke="#9198ae" width={42} />
              <Tooltip contentStyle={tip} />
              <Legend />
              <Area
                name="Training loss"
                dataKey="loss"
                type="linear"
                stroke="#9a83ff"
                fill="#8b5cf633"
                connectNulls
              />
              <Area
                name="Validation loss"
                dataKey="eval_loss"
                stroke="#22d3ee"
                fill="transparent"
                connectNulls
                dot
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
        <p>
          Lower loss means the model assigned higher probability to the
          reference answer tokens.
        </p>
      </section>
      <div className="cols2">
        <section className="panel pad">
          <h2>Hyperparameters</h2>
          <dl>
            {Object.entries(r.config).map(([k, v]) => (
              <div key={k}>
                <dt>{k.replaceAll("_", " ")}</dt>
                <dd>{String(v)}</dd>
              </div>
            ))}
          </dl>
        </section>
        <section className="panel pad">
          <h2>Run details</h2>
          <dl>
            {Object.entries({
              Checkpoints: r.checkpoints?.join(", ") || "Pending",
              "Tokens processed": r.logs.at(-1)?.tokens ?? "—",
              "Adapter update L2": r.delta_l2?.toFixed(6) ?? "—",
              Device: r.device || "—",
              "GPU utilization": d.metrics.gpu
                ? d.metrics.gpu.utilization + "%"
                : isSnapshot
                  ? "CPU training run"
                  : "No GPU detected",
              "Peak GPU memory":
                r.logs.at(-1)?.gpu_memory_mb == null
                  ? "Not applicable"
                  : r.logs.at(-1)?.gpu_memory_mb.toFixed(1) + " MiB",
            }).map(([k, v]) => (
              <div key={k}>
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
          <p>
            LoRA learns a compact update. QLoRA also stores the frozen base in
            four bits.
          </p>
          <Link to="/documentation" className="text-link">
            Read model documentation <ChevronRight size={14} />
          </Link>
        </section>
      </div>
      <section className="panel pad">
        <h2>Training log</h2>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Step</th>
                <th>Loss</th>
                <th>Validation</th>
                <th>Learning rate</th>
                <th>Tokens</th>
              </tr>
            </thead>
            <tbody>
              {chart.map((l) => (
                <tr key={l.step}>
                  <td>{l.step}</td>
                  <td>{l.loss?.toFixed(4) || "—"}</td>
                  <td>{l.eval_loss?.toFixed(4) || "—"}</td>
                  <td>{l.learning_rate?.toExponential(2) || "—"}</td>
                  <td>{l.tokens}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <details>
          <summary>Local administrator controls</summary>
          <p>
            Start the loopback administrator service and open its local API
            console to submit a validated configuration using a bearer token.
            See the repository README for the commands.
          </p>
        </details>
      </section>
    </>
  );
}
const metricDefs = [
  [
    "pass_at_1",
    "Pass@1",
    "Fraction of tasks where the first generated answer passes every test.",
  ],
  [
    "test_pass_rate",
    "Unit test pass rate",
    "Fraction of individual test cases passed.",
  ],
  [
    "syntax_validity",
    "Syntax validity",
    "Fraction of answers that parse as Python.",
  ],
  [
    "instruction_score",
    "Instruction following",
    "Half a point for the requested function name and half for a single fenced code block.",
  ],
  [
    "latency_s",
    "Latency (s)",
    "Average generation time per response, excluding model load.",
  ],
  [
    "tokens_per_second",
    "Tokens / second",
    "Total generated tokens divided by total generation time.",
  ],
  [
    "validation_loss",
    "Validation loss",
    "Average negative log probability per held-out assistant token.",
  ],
  [
    "model_bytes",
    "Model footprint (MiB)",
    "Memory occupied by model parameters and buffers, including a loaded adapter.",
  ],
  [
    "adapter_bytes",
    "Adapter size (MiB)",
    "Size of the saved safetensors adapter file.",
  ],
  [
    "gpu_peak_mb",
    "Peak GPU memory (MiB)",
    "Peak allocated CUDA memory during the measured run. CPU runs have no CUDA measurement.",
  ],
] as const;
export function Evaluation({ d }: { d: Workspace }) {
  const [m, setM] = useState(0),
    r = d.report,
    [key, title, meaning] = metricDefs[m];
  if (!r.summary.length)
    return (
      <div className="panel empty">
        No evaluation report available. Run the offline benchmark to populate
        this dashboard.
      </div>
    );
  const val = (x: Summary) =>
    x[key] === null
      ? null
      : (x[key] as number) *
        (m <= 3 ? 100 : m === 7 || m === 8 ? 1 / 1048576 : 1);
  const vals = r.summary.map((x) => ({ name: x.variant, value: val(x) }));
  return (
    <>
      <div className="toolbar">
        <span className="subtle">
          <FlaskConical size={16} />
          {r.tasks} held-out tasks · {r.summary.length} variants
        </span>
        <div className="btn-row">
          {["json", "csv"].map((t) => (
            <a className="btn compact" key={t} href={reportUrl(t)}>
              <ArrowDownToLine size={14} />
              {t.toUpperCase()}
            </a>
          ))}
        </div>
      </div>
      <section className="panel pad">
        <div className="section-head">
          <h2>Model comparison</h2>
          <select
            aria-label="Comparison metric"
            value={m}
            onChange={(e) => setM(+e.target.value)}
          >
            {metricDefs.map((x, i) => (
              <option key={x[0]} value={i}>
                {x[1]}
              </option>
            ))}
          </select>
        </div>
        <p>{meaning}</p>
        {vals.every((v) => v.value === null) ? (
          <p className="empty">No GPU measurement for these CPU runs.</p>
        ) : (
          <div className="chart">
            <ResponsiveContainer>
              <BarChart
                data={vals}
                layout="vertical"
                margin={{ left: 14, right: 35 }}
              >
                <CartesianGrid
                  stroke="#34394c"
                  horizontal={false}
                  strokeDasharray="3 5"
                />
                <XAxis
                  type="number"
                  stroke="#9299ab"
                  unit={m <= 3 ? "%" : ""}
                />
                <YAxis
                  dataKey="name"
                  type="category"
                  stroke="#9299ab"
                  width={105}
                />
                <Tooltip contentStyle={tip} cursor={{ fill: "#8875ff18" }} />
                <Bar
                  name={title}
                  dataKey="value"
                  fill="#9072f6"
                  radius={[0, 5, 5, 0]}
                  barSize={28}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </section>
      <div className="panel pad">
        <h2>Benchmark table</h2>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Metric</th>
                {r.summary.map((s) => (
                  <th key={s.variant}>{s.variant}</th>
                ))}
                {r.summary.length === 2 && <th>Change</th>}
              </tr>
            </thead>
            <tbody>
              {metricDefs.map(([k, t, h], i) => {
                const mult = i < 4 ? 100 : i === 7 || i === 8 ? 1 / 1048576 : 1;
                const a = r.summary[0][k],
                  b = r.summary[1]?.[k];
                return (
                  <tr key={k}>
                    <td title={h}>{t}</td>
                    {r.summary.map((s) => (
                      <td key={s.variant}>
                        {s[k] === null
                          ? "N/A"
                          : ((s[k] as number) * mult).toFixed(2) +
                            (i < 4 ? "%" : "")}
                      </td>
                    ))}
                    {r.summary.length === 2 && (
                      <td>
                        {a == null || b == null
                          ? "—"
                          : ((b - a) * mult > 0 ? "+" : "") +
                            ((b - a) * mult).toFixed(2) +
                            (i < 4 ? " pp" : "")}
                      </td>
                    )}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p>
          {r.model} · Greedy decoding · {r.max_tokens} maximum new tokens.
          Results describe this small test set.
        </p>
      </div>
      <div className="panel pad">
        <h2>Per-question results</h2>
        {r.questions.map((q) => (
          <details key={q.id + q.variant}>
            <summary>
              {q.id}{" "}
              <span className="soft">
                {q.variant} · {q.passed}/{q.tests} tests
              </span>
            </summary>
            <p>{q.prompt}</p>
            <Answer text={q.response} />
          </details>
        ))}
      </div>
    </>
  );
}
export function Architecture() {
  const reduce = useReducedMotion();
  const initial = Number(new URLSearchParams(route().search).get("stage") || 0),
    [n, setN] = useState(initial >= 0 && initial < 8 ? initial : 0),
    s = stages[n];
  return (
    <>
      <section className="panel pad">
        <h2>Model specialization pipeline</h2>
        <div className="arch-grid">
          {stages.map((x, i) => (
            <button
              className={"arch-node " + (i === n ? "chosen" : "")}
              key={x.name}
              onClick={() => setN(i)}
            >
              <span className={"iconbox " + x.color}>
                <x.icon size={21} />
              </span>
              <b>{x.name}</b>
              <ChevronRight size={13} />
              {i === n && !reduce && (
                <motion.i
                  className="node-particle"
                  aria-hidden="true"
                  animate={{ left: ["5%", "95%"], opacity: [0, 1, 0] }}
                  transition={{ duration: 3, repeat: Infinity }}
                />
              )}
            </button>
          ))}
        </div>
      </section>
      <section className="panel pad arch-detail">
        <span className={"iconbox " + s.color}>
          <s.icon size={23} />
        </span>
        <h2>{s.name}</h2>
        <p>{s.detail}</p>
        <div className="stack">
          {s.tech.split(" · ").map((t) => (
            <code key={t}>{t}</code>
          ))}
        </div>
        <Link className="text-link" to={s.path}>
          Explore {s.name.toLowerCase()} <ChevronRight size={14} />
        </Link>
      </section>
    </>
  );
}
export function Documentation() {
  const [method, setMethod] = useState(1);
  return (
    <>
      <section className="panel pad">
        <h2>How the weights change</h2>
        <div className="tabs">
          {["Original", "LoRA", "QLoRA"].map((m, i) => (
            <button
              className={method === i ? "selected" : ""}
              key={m}
              onClick={() => setMethod(i)}
            >
              {m}
            </button>
          ))}
        </div>
        <div className="formula">
          <span>{method === 2 ? "NF4(W)" : "W"}</span>
          {method > 0 && (
            <>
              {" "}
              + <em>(α / r) × BA</em>
            </>
          )}
        </div>
        <p>
          {
            [
              "The original checkpoint supplies every weight used for generation.",
              "The base matrix stays frozen. Two small trainable matrices provide the update.",
              "The frozen base uses a 4-bit representation. The adapter still learns in higher precision.",
            ][method]
          }
        </p>
      </section>
      <section className="panel pad">
        <h2>Model guide</h2>
        {docs.map(([k, v], i) => (
          <details key={k} open={i === 0 ? true : undefined}>
            <summary>{k}</summary>
            <p>{v}</p>
          </details>
        ))}
      </section>
      <a
        href={repo + "/tree/main/docs"}
        target="_blank"
        rel="noreferrer"
        className="btn"
      >
        <BookOpen size={16} />
        Technical documentation
        <ArrowUpRight size={14} />
      </a>
    </>
  );
}
export function About() {
  return (
    <>
      <section className="panel pad">
        <span className="iconbox purple">
          <FlaskConical />
        </span>
        <h2>FineTuneLab AI</h2>
        <p>
          This research workspace asks how a general coding model changes when
          it trains on Python-specific instructions. Every displayed benchmark
          traces back to a saved run or an isolated test.
        </p>
        {[
          [
            "Objective",
            "Make the path from a raw instruction pair to a measured model comparison reproducible on modest hardware.",
          ],
          [
            "Engineering decisions",
            "Use a single inference worker, interchangeable adapters, deterministic held-out evaluation and a separate local training service.",
          ],
          [
            "Challenges and limitations",
            "Memory limits constrain sequence length and batch size. Similar task families can leak across splits. A small benchmark produces noisy estimates of model quality.",
          ],
          [
            "Future work",
            "Curate more task families, run repeated seeds, and compare LoRA and QLoRA on the same verified GPU.",
          ],
        ].map(([k, v]) => (
          <div key={k}>
            <h3>{k}</h3>
            <p>{v}</p>
          </div>
        ))}
      </section>
      <section className="panel pad">
        <h2>Aryan Kumar Mishra</h2>
        <p>Developer of FineTuneLab AI.</p>
        <div className="btn-row">
          <a className="btn" href={repo} target="_blank" rel="noreferrer">
            <Github size={16} />
            GitHub repository
          </a>
          <a
            className="btn"
            href="https://github.com/aryankumarmishra"
            target="_blank"
            rel="noreferrer"
          >
            Developer profile
            <ArrowUpRight size={14} />
          </a>
        </div>
      </section>
    </>
  );
}
