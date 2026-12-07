import { useState, useEffect, useRef, lazy, Suspense } from "react";
import {
  ArrowDownToLine,
  Braces,
  Check,
  Copy,
  Cpu,
  Expand,
  History,
  Layers3,
  Play,
  RotateCcw,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { Workspace } from "./data";
import { Answer } from "./pages";
const Editor = lazy(() => import("./CodeEditor"));
const examples = [
  "Explain binary search using Python.",
  "Find and fix the error in this code:\n\ndef add_item(item, items=[]):\n    items.append(item)\n    return items",
  "Write a Python function to detect a palindrome.",
  "Explain object-oriented programming.",
  "Optimize this sorting algorithm:\n\ndef sort(values):\n    for i in range(len(values)):\n        for j in range(len(values)-1):\n            if values[j]>values[j+1]:\n                values[j],values[j+1]=values[j+1],values[j]\n    return values",
];
type Result = {
  text: string;
  seconds?: number;
  tokens?: number;
  tokens_per_second?: number;
};
type Pair = { base: Result; tuned: Result };
const blank = (): Pair => ({ base: { text: "" }, tuned: { text: "" } });
export default function Playground({ d }: { d: Workspace }) {
  const live = d.models.mode === "live",
    [mode, setMode] = useState(live ? "live" : "recorded"),
    [prompt, setPrompt] = useState(""),
    [temperature, setTemp] = useState(0),
    [max, setMax] = useState(128),
    [code, setCode] = useState(false);
  const [pair, setPair] = useState<Pair>(blank),
    [busy, setBusy] = useState(false),
    [status, setStatus] = useState(""),
    [err, setErr] = useState(""),
    [full, setFull] = useState(""),
    [copied, setCopied] = useState("");
  const [history, setHistory] = useState<string[]>(() => {
    try {
      return JSON.parse(localStorage.getItem("ftl-history") || "[]");
    } catch {
      return [];
    }
  });
  const [sample, setSample] = useState(d.report.questions[0]?.id || ""),
    ctrl = useRef<AbortController | null>(null);
  useEffect(() => () => ctrl.current?.abort(), []);
  useEffect(() => {
    const handle = (e: KeyboardEvent) => {
      if (e.key === "Escape") setFull("");
    };
    window.addEventListener("keydown", handle);
    return () => window.removeEventListener("keydown", handle);
  }, []);
  async function run() {
    if (!prompt.trim() || busy) return;
    const ac = new AbortController();
    ctrl.current = ac;
    setBusy(true);
    setErr("");
    setPair(blank());
    setStatus("Connecting to inference worker…");
    const next = [prompt, ...history.filter((x) => x !== prompt)].slice(0, 15);
    setHistory(next);
    localStorage.setItem("ftl-history", JSON.stringify(next));
    try {
      const response = await fetch(
        "/api/" + (d.models.adapter ? "compare" : "generate"),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt, temperature, max_tokens: max }),
          signal: ac.signal,
        },
      );
      if (!response.ok) {
        const info = await response.json();
        throw Error(
          typeof info.detail === "string" ? info.detail : "Invalid request",
        );
      }
      const reader = response.body!.getReader(),
        decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const packet = await reader.read();
        if (packet.done) break;
        buffer += decoder.decode(packet.value, { stream: true });
        let at;
        while ((at = buffer.indexOf("\n\n")) >= 0) {
          const line = buffer.slice(0, at);
          buffer = buffer.slice(at + 2);
          if (!line.startsWith("data: ")) continue;
          const e = JSON.parse(line.slice(6)),
            k = e.variant as keyof Pair;
          if (e.type === "status") {
            setStatus(
              e.text +
                (k
                  ? " · " +
                    (k === "base" ? "original model" : "fine-tuned model")
                  : "") +
                "…",
            );
          } else if (e.type === "error") throw Error(e.text);
          else if (e.type === "delta")
            setPair((p) => ({
              ...p,
              [k]: { ...p[k], text: p[k].text + e.text },
            }));
          else if (e.type === "done") {
            setPair((p) => ({
              ...p,
              [k]: {
                ...p[k],
                seconds: e.seconds,
                tokens: e.tokens,
                tokens_per_second: e.tokens_per_second,
              },
            }));
            if (e.timed_out) setErr("Generation reached the time limit.");
          }
        }
      }
      setStatus("Generation finished");
    } catch (e: any) {
      if (e.name === "AbortError") setStatus("Generation stopped");
      else {
        setStatus("");
        setErr(e.message);
      }
    } finally {
      setBusy(false);
    }
  }
  const records = d.report.questions.filter((q) => q.id === sample),
    shown =
      mode === "recorded"
        ? records.reduce((p, q) => {
            p[q.variant === "base" ? "base" : "tuned"] = {
              ...q,
              text: q.response,
            };
            return p;
          }, blank())
        : pair;
  const response = (k: "base" | "tuned", modal = false) => {
    const r = shown[k] || { text: "" },
      I = k === "base" ? Cpu : Layers3;
    return (
      <section key={k} className="panel response">
        <div className="response-head">
          <span
            className={"iconbox small " + (k === "base" ? "blue" : "purple")}
          >
            <I size={16} />
          </span>
          <h3>{k === "base" ? "Original model" : "Fine-tuned model"}</h3>
          <button
            className="icon-btn"
            aria-label={
              modal ? "Close fullscreen" : "Expand " + k + " response"
            }
            onClick={() => setFull(modal ? "" : k)}
          >
            {modal ? <X size={15} /> : <Expand size={15} />}
          </button>
        </div>
        <p className="mono soft">
          {mode === "recorded" ? d.report.model : d.models.model}
        </p>
        <div className="response-body">
          {r.text ? (
            <Answer text={r.text} />
          ) : (
            <div className="response-empty">
              <I size={25} />
              <span>
                {busy
                  ? "Waiting for output…"
                  : k === "tuned" && mode === "live" && !d.models.adapter
                    ? "No adapter configured"
                    : "Response appears here"}
              </span>
            </div>
          )}
        </div>
        <div className="response-foot">
          <small>
            {r.tokens == null
              ? "— tokens"
              : r.tokens +
                " tokens · " +
                r.seconds?.toFixed(1) +
                " s · " +
                r.tokens_per_second?.toFixed(1) +
                " tok/s"}
          </small>
          <button
            disabled={!r.text}
            aria-label={"Copy " + k + " response"}
            className="icon-btn"
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(r.text);
                setCopied(k);
                setTimeout(() => setCopied(""), 1500);
              } catch {
                setErr("Clipboard unavailable. Use the download button.");
              }
            }}
          >
            {copied === k ? <Check size={15} /> : <Copy size={15} />}
          </button>
          <button
            disabled={!r.text}
            aria-label={"Download " + k + " response"}
            className="icon-btn"
            onClick={() => {
              const url = URL.createObjectURL(
                  new Blob([r.text], { type: "text/markdown" }),
                ),
                a = document.createElement("a");
              a.href = url;
              a.download = k + "-response.md";
              a.click();
              setTimeout(() => URL.revokeObjectURL(url), 1000);
            }}
          >
            <ArrowDownToLine size={15} />
          </button>
        </div>
      </section>
    );
  };
  return (
    <>
      <div className="tabs">
        <button
          disabled={!live || busy}
          className={mode === "live" ? "selected" : ""}
          onClick={() => setMode("live")}
        >
          Live comparison
        </button>
        <button
          disabled={busy}
          className={mode === "recorded" ? "selected" : ""}
          onClick={() => setMode("recorded")}
        >
          Recorded results
        </button>
      </div>
      {mode === "live" ? (
        <section className="panel pad">
          <div className="section-head">
            <h2>Prompt</h2>
            <button
              className="btn compact"
              disabled={busy}
              onClick={() => setCode(!code)}
            >
              <Braces size={14} />
              {code ? "Text editor" : "Code editor"}
            </button>
          </div>
          {code ? (
            <Suspense fallback={<p>Loading editor…</p>}>
              <Editor key={String(code)} value={prompt} onChange={setPrompt} />
            </Suspense>
          ) : (
            <textarea
              aria-label="Prompt"
              maxLength={6000}
              placeholder="Ask both models a Python question…"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              disabled={busy}
            />
          )}
          <div className="filters">
            <select
              aria-label="Example prompts"
              value=""
              disabled={busy || code}
              onChange={(e) => setPrompt(e.target.value)}
            >
              <option value="">Example prompts</option>
              {examples.map((s) => (
                <option key={s} value={s}>
                  {s.split("\n")[0]}
                </option>
              ))}
            </select>
            <select
              disabled={!history.length || busy || code}
              aria-label="Prompt history"
              value=""
              onChange={(e) => setPrompt(e.target.value)}
            >
              <option value="">Prompt history ({history.length})</option>
              {history.map((s) => (
                <option key={s} value={s}>
                  {s.substring(0, 55)}
                </option>
              ))}
            </select>
          </div>
          <div className="controls">
            <label>
              Temperature{" "}
              <input
                disabled={busy}
                aria-label="Temperature"
                type="range"
                min="0"
                max="1.5"
                step=".1"
                value={temperature}
                onChange={(e) => setTemp(+e.target.value)}
              />
              <code>{temperature.toFixed(1)}</code>
            </label>
            <label>
              Max tokens{" "}
              <input
                disabled={busy}
                aria-label="Max tokens"
                type="number"
                min="1"
                max="512"
                value={max}
                onChange={(e) =>
                  setMax(Math.max(1, Math.min(512, +e.target.value)))
                }
              />
            </label>
          </div>
          <div className="btn-row">
            {busy ? (
              <button className="btn" onClick={() => ctrl.current?.abort()}>
                <Square size={14} />
                Stop
              </button>
            ) : (
              <button
                className="btn primary"
                disabled={!prompt.trim()}
                onClick={run}
              >
                {pair.base.text ? <RotateCcw size={14} /> : <Play size={14} />}{" "}
                {pair.base.text
                  ? "Regenerate"
                  : d.models.adapter
                    ? "Compare models"
                    : "Generate"}
              </button>
            )}
            <button
              className="btn"
              disabled={busy || (!prompt && !pair.base.text)}
              onClick={() => {
                setPrompt("");
                setCode(false);
                setPair(blank());
                setErr("");
                setStatus("");
              }}
            >
              <Trash2 size={14} />
              Clear
            </button>
          </div>
          <p className="helper">
            Both variants use the same precision and decoding settings. One
            worker generates each response in turn.
          </p>
        </section>
      ) : (
        <section className="panel pad">
          <h2>Recorded benchmark responses</h2>
          <p>
            These outputs were saved during the offline evaluation. Choose a
            task to inspect its original responses.
          </p>
          {records.length > 0 ? (
            <>
              <select
                aria-label="Recorded task"
                value={sample}
                onChange={(e) => setSample(e.target.value)}
              >
                {[...new Set(d.report.questions.map((q) => q.id))].map((id) => (
                  <option key={id}>{id}</option>
                ))}
              </select>
              <p>{records[0].prompt}</p>
            </>
          ) : (
            <p>No recorded responses available.</p>
          )}
        </section>
      )}
      {err && (
        <div role="alert" className="notice">
          {err}
        </div>
      )}
      {mode === "live" && status && (
        <p role="status" className="subtle">
          {status}
        </p>
      )}
      <div className="cols2 responses">
        {response("base")}
        {response("tuned")}
      </div>
      {full && (
        <div
          className="modal"
          role="dialog"
          aria-modal="true"
          aria-label="Full response"
          onClick={() => setFull("")}
        >
          <div onClick={(e) => e.stopPropagation()}>
            {response(full as "base" | "tuned", true)}
          </div>
        </div>
      )}
    </>
  );
}
