import MeasuredCount from "./MeasuredCount";
import { isSnapshot, href, route } from "./navigation";
import React, { useState, useEffect, useCallback, Suspense, lazy } from "react";
import { createRoot } from "react-dom/client";
import { MotionConfig, motion, AnimatePresence } from "framer-motion";
import {
  Layers3,
  LayoutDashboard,
  TerminalSquare,
  Database,
  Activity,
  ChartNoAxesColumn,
  Workflow,
  BookOpen,
  Info,
  PanelLeft,
  ChevronRight,
  Sun,
  Moon,
  Github,
  ArrowUpRight,
  ArrowRight,
  Cpu,
  GitFork,
  Box,
  FlaskConical,
  Command,
  Menu,
  X,
  Play,
  Braces,
  Check,
  Radio,
} from "lucide-react";
import { workspace, Workspace, paths, repo, short } from "./data";
import NeuralField from "./NeuralField";
import { stages } from "./content";
import {
  Dataset,
  Training,
  Evaluation,
  Architecture,
  Documentation,
  About,
} from "./pages";
import "@fontsource/inter/latin-400.css";
import "@fontsource/inter/latin-500.css";
import "@fontsource/inter/latin-600.css";
import "@fontsource/inter/latin-700.css";
import "@fontsource/jetbrains-mono/latin-400.css";
import "./style.css";
const Playground = lazy(() => import("./Playground"));
const nav = [
  ["Overview", LayoutDashboard],
  ["AI Playground", TerminalSquare],
  ["Dataset Explorer", Database],
  ["Training Dashboard", Activity],
  ["Evaluation", ChartNoAxesColumn],
  ["Architecture", Workflow],
  ["Model Documentation", BookOpen],
  ["About Project", Info],
] as const;
const subtitles = [
  "Explore the models, data, and experiments behind Python specialization.",
  "Run one prompt through the original and adapted models.",
  "Inspect the instructions and answers used to specialize the model.",
  "Inspect supervised fine-tuning runs, checkpoints, and training loss.",
  "Compare measured outcomes on held-out Python tasks.",
  "Follow an instruction from the dataset to the playground.",
  "Understand the models and methods behind the workspace.",
  "The engineering decisions behind FineTuneLab AI.",
];
export function Link({
  to,
  children,
  className = "",
  ...props
}: {
  to: string;
  children: React.ReactNode;
  className?: string;
  [key: string]: any;
}) {
  return (
    <a
      {...props}
      href={href(to)}
      className={className}
      onClick={(e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
        e.preventDefault();
        history.pushState({}, "", href(to));
        window.dispatchEvent(new PopStateEvent("popstate"));
      }}
    >
      {children}
    </a>
  );
}
export function Heading({ label, to }: { label: string; to?: string }) {
  return (
    <div className="section-head">
      <h2>{label}</h2>
      {to && (
        <Link to={to} className="text-link">
          View architecture <ArrowRight size={14} />
        </Link>
      )}
    </div>
  );
}
export function Stat({
  icon: Icon,
  label,
  value,
  note,
  color = "purple",
}: any) {
  return (
    <div className="stat panel">
      <div className="stat-label">
        <span className={"iconbox small " + color}>
          <Icon size={16} />
        </span>
        {label}
      </div>
      <strong>{value}</strong>
      <span className="muted stat-note">{note}</span>
    </div>
  );
}
export function ChevronLink({
  to,
  children,
}: {
  to: string;
  children: React.ReactNode;
}) {
  return (
    <Link to={to} className="text-link">
      {children}
      <ArrowRight size={14} />
    </Link>
  );
}
function Spark({ values, color }: { values: number[]; color: string }) {
  if (!values.length) return null;
  const min = Math.min(...values),
    max = Math.max(...values),
    pts = values.map((v, i) => [
      (i / (values.length - 1 || 1)) * 100,
      29 - ((v - min) / (max - min || 1)) * 20,
    ]);
  return (
    <svg className={"spark " + color} viewBox="0 0 104 35" aria-hidden="true">
      <path
        d={"M" + pts.map((p) => p.join(",")).join(" L") + " L100,35 L0,35Z"}
        fill="currentColor"
        opacity=".09"
      />
      <polyline
        points={pts.map((p) => p.join(",")).join(" ")}
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinejoin="round"
      />
    </svg>
  );
}
function Home({ d }: { d: Workspace }) {
  const run = d.runs[0],
    model = d.models.model.split("/").pop() || "",
    loss = run?.logs.filter((l) => l.loss).map((l) => l.loss) || [];
  return (
    <>
      <section className="hero">
        <div className="field-grid" />
        <NeuralField />
        <div className="hero-copy">
          <span className="eyebrow">
            <span className="purple-dot" /> MODEL SPECIALIZATION LAB
          </span>
          <h2>
            Transforming General AI
            <br />
            into{" "}
            <em>
              Specialized
              <br />
              Intelligence.
            </em>
          </h2>
          <p>
            Explore how fine-tuning, LoRA, QLoRA and quantization transform
            language models into domain-specific AI assistants.
          </p>
          <div className="hero-buttons">
            <Link to="/playground" className="btn primary">
              <Play size={14} fill="currentColor" />
              {d.models.mode === "live"
                ? "Try Live Demo"
                : "Explore recorded demo"}
            </Link>
            <Link to="/documentation" className="btn">
              <BookOpen size={15} />
              Model documentation
            </Link>
          </div>
        </div>
      </section>
      <div className="home-metrics">
        <div className="metric panel">
          <div className="metric-title">
            <Cpu />
            Base model
          </div>
          <b>
            Qwen2.5 <span>Coder</span>
          </b>
          <small>
            {model.includes("0.5B") ? "0.5B" : "1.5B"} Instruct checkpoint
          </small>
          <Cpu className="metric-watermark" />
        </div>
        <div className="metric panel">
          <div className="metric-title teal">
            <Database />
            Dataset samples
          </div>
          <b>
            <MeasuredCount value={d.stats.total} />
          </b>
          <small>
            {Object.keys(d.stats.categories).length} Python categories
          </small>
          <div className="tinybars teal">
            {Object.values(d.stats.categories).map((v, i) => (
              <i
                key={i}
                style={{
                  height: Math.max(
                    4,
                    (v / Math.max(...Object.values(d.stats.categories))) * 25,
                  ),
                }}
              />
            ))}
          </div>
        </div>
        <div className="metric panel">
          <div className="metric-title blue">
            <Activity />
            Training runs
          </div>
          <b>
            <MeasuredCount value={d.runs.length} pad />
          </b>
          <small>
            {d.runs.filter((r) => r.status === "completed").length} completed
          </small>
          <Spark values={loss} color="blue" />
        </div>
        <div className="metric panel">
          <div className="metric-title amber">
            <FlaskConical />
            Benchmark tasks
          </div>
          <b>
            <MeasuredCount value={d.report.tasks || 0} pad />
          </b>
          <small>Held-out coding problems</small>
          <Braces className="metric-watermark amber" />
        </div>
      </div>
      <section className="pipeline panel">
        <Heading label="Experiment pipeline" to="/architecture" />
        <div className="pipeline-track">
          {[0, 2, 4, 5, 7].map((n, i) => {
            const s = stages[n];
            return (
              <Link
                key={n}
                to={"/architecture?stage=" + n}
                className="pipe-step"
              >
                <div className="pipe-top">
                  <span className={"iconbox " + s.color}>
                    <s.icon size={20} />
                  </span>
                  <span className="pipe-line" />
                  {i < 4 && <ChevronRight size={12} />}
                </div>
                <h3>{s.name}</h3>
                <p>
                  {
                    [
                      "Prepare examples",
                      "Encode instructions",
                      "Train adapters",
                      "Test performance",
                      "Compare outputs",
                    ][i]
                  }
                </p>
              </Link>
            );
          })}
        </div>
      </section>
      <Heading label="Explore the workspace" />
      <motion.div
        className="explore-grid"
        initial={{ opacity: 0.7, y: 6 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true }}
      >
        {[
          [
            TerminalSquare,
            "purple",
            "AI Playground",
            "Compare original and fine-tuned responses side by side.",
            "/playground",
          ],
          [
            Activity,
            "blue",
            "Training dashboard",
            "Inspect loss curves, configurations, and saved checkpoints.",
            "/training",
          ],
          [
            ChartNoAxesColumn,
            "teal",
            "Evaluation results",
            "Review measured correctness, latency, and instruction following.",
            "/evaluation",
          ],
        ].map(([I, c, n, t, p]: any) => (
          <Link to={p} key={p} className="explore panel">
            <div>
              <span className={"iconbox " + c}>
                <I size={21} />
              </span>
              <ArrowUpRight size={17} />
            </div>
            <h3>{n}</h3>
            <p>{t}</p>
          </Link>
        ))}
      </motion.div>
      <div className="panel bench-home">
        <Heading label="Benchmark highlights" />
        {d.report.summary.length ? (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Pass@1</th>
                  <th>Unit tests passed</th>
                  <th>Tokens / second</th>
                </tr>
              </thead>
              <tbody>
                {d.report.summary.map((r) => (
                  <tr key={r.variant}>
                    <td>{r.variant}</td>
                    <td>{Math.round(r.pass_at_1 * 100)}%</td>
                    <td>{(r.test_pass_rate * 100).toFixed(1)}%</td>
                    <td>{r.tokens_per_second.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p>Run the benchmark to populate this table.</p>
        )}
        <ChevronLink to="/evaluation">Open evaluation report</ChevronLink>
      </div>
      <div className="stack">
        <span>Built with</span>
        {["PyTorch", "Transformers", "PEFT", "FastAPI", "React"].map((n) => (
          <code key={n}>{n}</code>
        ))}
      </div>
    </>
  );
}
function App() {
  const [path, setPath] = useState(route().pathname),
    [search, setSearch] = useState(route().search);
  const [light, setLight] = useState(
      localStorage.getItem("ftl-theme") === "light",
    ),
    [drawer, setDrawer] = useState(false),
    [collapsed, setCollapsed] = useState(false);
  const [d, setData] = useState<Workspace>(),
    [error, setError] = useState(""),
    [retry, setRetry] = useState(0);
  useEffect(() => {
    const pop = () => {
      setPath(route().pathname);
      setSearch(route().search);
      setDrawer(false);
      window.scrollTo(0, 0);
    };
    window.addEventListener("popstate", pop);
    return () => window.removeEventListener("popstate", pop);
  }, []);
  useEffect(() => {
    document.documentElement.dataset.theme = light ? "light" : "dark";
    localStorage.setItem("ftl-theme", light ? "light" : "dark");
  }, [light]);
  const reload = useCallback(
    () =>
      workspace()
        .then((x) => {
          setData(x);
          setError("");
        })
        .catch((e) => setError(e.message)),
    [],
  );
  useEffect(() => {
    reload();
    const id = setInterval(reload, 15000);
    return () => clearInterval(id);
  }, [retry, reload]);
  const index = paths.indexOf(path),
    name = index >= 0 ? nav[index][0] : "Page not found";
  useEffect(() => {
    document.title = name + " · FineTuneLab AI";
  }, [name]);
  const menu = () =>
    window.innerWidth <= 900 ? setDrawer(!drawer) : setCollapsed(!collapsed);
  return (
    <MotionConfig reducedMotion="user">
      <div
        className={
          "app " + (collapsed ? "collapsed " : "") + (drawer ? "drawer" : "")
        }
      >
        {drawer && (
          <button
            aria-label="Close navigation"
            className="scrim"
            onClick={() => setDrawer(false)}
          />
        )}
        <aside>
          <Link to="/" className="brand">
            <div className="brand-mark">
              <Layers3 size={26} />
            </div>
            <strong>
              FineTuneLab <small>AI</small>
            </strong>
          </Link>
          <div className="sidebody">
            {[0, 5].map((start, g) => (
              <div className="nav-group" key={g}>
                <div className="nav-label">{g ? "RESOURCES" : "WORKSPACE"}</div>
                {nav.slice(start, g ? 8 : 5).map(([n, I], j) => (
                  <Link
                    key={n}
                    title={n}
                    to={paths[start + j]}
                    aria-current={index === start + j ? "page" : undefined}
                    className={
                      "nav-item " + (index === start + j ? "active" : "")
                    }
                  >
                    <I size={18} />
                    <span>{n}</span>
                    {index === start + j && <i />}
                  </Link>
                ))}
              </div>
            ))}
          </div>
          <div className="side-foot">
            <div className="env">
              <div>
                <i className={"status-dot " + (!d ? "offline" : "")} />
                <b>
                  {d
                    ? isSnapshot
                      ? "Reports available"
                      : "System online"
                    : "Connecting"}
                </b>
              </div>
              <small>
                {d?.models.mode === "live"
                  ? "Live inference enabled"
                  : "Recorded research workspace"}
              </small>
            </div>
            <Link to="/about" className="profile">
              <span>AM</span>
              <div>
                <b>Aryan Kumar Mishra</b>
                <small>Workspace developer</small>
              </div>
              <ChevronRight size={14} />
            </Link>
          </div>
        </aside>
        <div className="main">
          <header>
            <div className="crumb">
              <button
                className="icon-btn"
                onClick={menu}
                aria-label="Toggle navigation"
              >
                <PanelLeft size={17} />
              </button>
              <i />
              Workspace <ChevronRight size={13} />
              <b>{name}</b>
            </div>
            <div className="header-actions">
              <span className="mode">
                <i className="status-dot" />
                {d?.models.mode === "live"
                  ? "Live inference"
                  : d
                    ? "Recorded mode"
                    : "Connecting"}
              </span>
              <a
                className="repo-link"
                href={repo}
                target="_blank"
                rel="noreferrer"
              >
                <Github size={16} />
                <span>GitHub</span>
                <ArrowUpRight size={12} />
              </a>
              <button
                className="icon-btn theme"
                aria-label={"Switch to " + (light ? "dark" : "light") + " mode"}
                onClick={() => setLight(!light)}
              >
                {light ? <Moon size={17} /> : <Sun size={17} />}
              </button>
            </div>
          </header>
          <main>
            <div className="page-title">
              <div className="page-kicker">
                <span className="kicker-line" />
                RESEARCH WORKSPACE
              </div>
              <h1>{index === 0 ? "Workspace overview" : name}</h1>
              <p>{subtitles[index]}</p>
            </div>
            {error && (
              <div className="notice" role="alert">
                {error}{" "}
                <button onClick={() => setRetry(retry + 1)}>Retry</button>
              </div>
            )}
            {!d && !error ? (
              <div className="skeleton">Loading workspace…</div>
            ) : (
              d && (
                <AnimatePresence mode="wait">
                  <motion.div
                    key={path + search}
                    initial={{ opacity: 0, y: 5 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0 }}
                    transition={{ duration: 0.14 }}
                  >
                    {index === 0 ? (
                      <Home d={d} />
                    ) : index === 1 ? (
                      <Suspense
                        fallback={
                          <div className="skeleton">Loading playground…</div>
                        }
                      >
                        <Playground d={d} />
                      </Suspense>
                    ) : index === 2 ? (
                      <Dataset d={d} />
                    ) : index === 3 ? (
                      <Training d={d} />
                    ) : index === 4 ? (
                      <Evaluation d={d} />
                    ) : index === 5 ? (
                      <Architecture />
                    ) : index === 6 ? (
                      <Documentation />
                    ) : index === 7 ? (
                      <About />
                    ) : (
                      <Link to="/">Return to overview</Link>
                    )}
                  </motion.div>
                </AnimatePresence>
              )
            )}
          </main>
        </div>
      </div>
    </MotionConfig>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
