import { useEffect, useMemo, useState } from "react";
import { Swatch } from "../components/families";
import Markdown from "../components/Markdown";
import { memory } from "../api";
import { ErrorNote, Head, safeUrl, WithCode } from "../components/ui";
import type { Task } from "../types";

// The model guide: every family the search can use, what it is, its strengths and weaknesses and when to use
// it. The content is automl_studio/model_guide.json, generated from automl_studio/model_guide.py and the live
// search spaces, so the hyperparameters and limits shown are the ones the search really uses.

interface Param { name: string; kind: "float" | "int" | "choice"; low?: number; high?: number; log?: boolean; choices?: (string | number | boolean | null)[] }
interface Search { default: boolean; automatic: boolean; params: Param[]; limits: string | null }
interface Family {
  id: string; name: string; group: string; summary: string; how: string; pros: string[]; cons: string[];
  use_when: string[]; avoid_when: string[]; refs: { title: string; url: string | null }[]; tasks: Task[];
  search: Partial<Record<Task, Search>>;
}
interface Metric { id: string; name: string; task: Task; better: "higher" | "lower"; range: string; what: string; use: string }
interface Guide { groups: { id: string; name: string; about: string }[]; families: Family[]; metrics: Metric[] }

const TASK_LABEL: Record<Task, string> = { classification: "Classification", regression: "Regression" };

function range(p: Param): string {
  if (p.kind === "choice") return (p.choices ?? []).map((c) => (c === null ? "none" : String(c))).join(", ");
  const f = (v?: number) => (v === undefined ? "" : Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-2 && v !== 0) ? v.toExponential(0) : String(v));
  return `${f(p.low)} to ${f(p.high)}${p.log ? ", log scale" : ""}`;
}

const same = (a: Search, b: Search) => JSON.stringify([a.params, a.limits]) === JSON.stringify([b.params, b.limits]);

function status(s: Search): string {
  return s.automatic ? "built automatically" : s.default ? "default" : "opt-in";
}

function Card({ f, open, toggle, task }: { f: Family; open: boolean; toggle: () => void; task: Task | "all" }) {
  const tasks = f.tasks.filter((t) => task === "all" || t === task);
  return (
    <article className={`guide-card${open ? " open" : ""}`} id={`model-${f.id}`}>
      <button className="guide-head" aria-expanded={open} onClick={toggle}>
        <span className="families"><span><Swatch model={f.id} /></span></span>
        <span className="stack" style={{ gap: 2, textAlign: "left" }}>
          <strong>{f.name}</strong>
          <span className="small muted">{f.summary}</span>
        </span>
        <span className="guide-badges">
          {tasks.map((t) => (
            <span key={t} className={`badge${f.search[t]?.default && !f.search[t]?.automatic ? " strong" : ""}`}>
              {TASK_LABEL[t]}: {status(f.search[t]!)}</span>
          ))}
        </span>
      </button>
      {open && (
        <div className="guide-body stack">
          <p><WithCode text={f.how} /></p>
          <div className="grid2">
            <div><h4>Strengths</h4><ul className="pros">{f.pros.map((x) => <li key={x}><WithCode text={x} /></li>)}</ul></div>
            <div><h4>Weaknesses</h4><ul className="cons">{f.cons.map((x) => <li key={x}><WithCode text={x} /></li>)}</ul></div>
          </div>
          <div className="grid2">
            {f.use_when.length > 0 && <div><h4>Use it when</h4><ul>{f.use_when.map((x) => <li key={x}><WithCode text={x} /></li>)}</ul></div>}
            {f.avoid_when.length > 0 && <div><h4>Avoid it when</h4><ul>{f.avoid_when.map((x) => <li key={x}><WithCode text={x} /></li>)}</ul></div>}
          </div>
          {tasks.filter((t, i) => !f.search[t]!.automatic && tasks.findIndex((u) => same(f.search[u]!, f.search[t]!)) === i).map((t) => {
            const s = f.search[t]!;
            const alike = tasks.filter((u) => same(f.search[u]!, s));
            return (
              <div key={t} className="stack" style={{ gap: 6 }}>
                <h4>What the search tunes{f.tasks.length > 1 ? ` (${alike.map((u) => TASK_LABEL[u].toLowerCase()).join(" and ")})` : ""}</h4>
                {s.limits && <p className="small muted">Used only for tables {s.limits}.</p>}
                {s.params.length ? (
                  <div className="tablewrap"><table className="data">
                    <thead><tr><th scope="col">Setting</th><th scope="col">Range searched</th></tr></thead>
                    <tbody>{s.params.map((p) => <tr key={p.name}><td><code>{p.name}</code></td><td>{range(p)}</td></tr>)}</tbody>
                  </table></div>
                ) : <p className="small muted">Nothing: it has no settings worth tuning.</p>}
              </div>
            );
          })}
          <div>
            <h4>Read more</h4>
            <ul className="small refs">
              {f.refs.map((r) => <li key={r.title}>{safeUrl(r.url) ? <a href={safeUrl(r.url)} target="_blank" rel="noreferrer">{r.title}</a> : r.title}</li>)}
            </ul>
          </div>
        </div>
      )}
    </article>
  );
}

// The wiki: the model guide (generated from the search spaces) and articles from docs/wiki (built from cited sources).
const ARTICLES = [
  { id: "models", title: "Model families" },
  { id: "meta-learning", title: "Meta-learning", load: () => import("../../../../docs/wiki/meta-learning.md?raw") },
  { id: "foundation-models", title: "Foundation models", load: () => import("../../../../docs/wiki/foundation-models.md?raw") },
  { id: "rashomon-sets", title: "Rashomon sets", load: () => import("../../../../docs/wiki/rashomon-sets.md?raw") },
] as const;

function Article({ id }: { id: string }) {
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    const a = ARTICLES.find((x) => x.id === id);
    if (a && "load" in a) a.load().then((m) => setText(m.default)).catch((e) => setError(String(e)));
  }, [id]);
  if (error) return <ErrorNote message={error} />;
  return text ? <Markdown source={text} /> : <p className="muted">Loading…</p>;
}

export default function GuideView({ task, article: open }: { task: Task | null; article?: string | null }) {
  // ``open``: an article another view links to (the results page to "rashomon-sets"); else the last one read
  const [article, setArticle] = useState<string>(() => (open && ARTICLES.some((a) => a.id === open) ? open : memory.get("guide-article") ?? "models"));
  useEffect(() => { memory.set("guide-article", article); }, [article]);
  return (
    <>
      <div className="chips wiki-tabs" role="tablist" aria-label="Guide articles">
        {ARTICLES.map((a) => (
          <button key={a.id} role="tab" className="chip" aria-selected={article === a.id} aria-pressed={article === a.id}
            onClick={() => setArticle(a.id)}>{a.title}</button>
        ))}
      </div>
      {article === "models" ? <ModelGuide task={task} /> : <Article id={article} />}
    </>
  );
}

function ModelGuide({ task: current }: { task: Task | null }) {
  const [guide, setGuide] = useState<Guide | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [task, setTask] = useState<Task | "all">(current ?? "all");
  const [defaultsOnly, setDefaultsOnly] = useState(false);
  const [q, setQ] = useState("");
  const [open, setOpen] = useState<Set<string>>(new Set());
  useEffect(() => {
    import("../../../model_guide.json").then((m) => setGuide(m.default as unknown as Guide)).catch((e) => setError(String(e)));
  }, []);

  const shown = useMemo(() => {
    if (!guide) return [];
    const words = q.trim().toLowerCase();
    return guide.families.filter((f) => {
      const tasks = f.tasks.filter((t) => task === "all" || t === task);
      if (!tasks.length) return false;
      if (defaultsOnly && !tasks.some((t) => f.search[t]?.default && !f.search[t]?.automatic)) return false;
      return !words || [f.name, f.summary, f.how, ...f.pros, ...f.cons, ...f.use_when].join(" ").toLowerCase().includes(words);
    });
  }, [guide, task, defaultsOnly, q]);

  const toggle = (id: string) => setOpen((s) => { const n = new Set(s); n.has(id) ? n.delete(id) : n.add(id); return n; });

  return (
    <>
      <Head title="Model guide">
        Every model family the search can use: how it works, what it is good and bad at, and when to use it.
        The search tries the <strong>default</strong> families for you and combines the best; add <strong>opt-in</strong> ones on the Plan step.
      </Head>
      <ErrorNote message={error} />
      <div className="row guide-filters">
        <div className="chips" role="group" aria-label="Task">
          {(["all", "classification", "regression"] as const).map((t) => (
            <button key={t} className="chip" aria-pressed={task === t} onClick={() => setTask(t)}>
              {t === "all" ? "All" : t === "classification" ? "Classification (categories)" : "Regression (numbers)"}</button>
          ))}
        </div>
        <label className="toggle small"><input type="checkbox" checked={defaultsOnly} onChange={(e) => setDefaultsOnly(e.target.checked)} />
          <span>Only the default families</span></label>
        <input className="input" type="search" placeholder="Search, e.g. outliers or small data" value={q}
          onChange={(e) => setQ(e.target.value)} aria-label="Search the guide" style={{ maxWidth: 340 }} />
        {shown.length > 0 && (
          <button className="btn quiet" onClick={() => setOpen(open.size ? new Set() : new Set(shown.map((f) => f.id)))}>
            {open.size ? "Collapse all" : "Expand all"}</button>
        )}
      </div>

      {guide && shown.length === 0 && <p className="muted">No family matches.</p>}
      {guide?.groups.map((g) => {
        const fams = shown.filter((f) => f.group === g.id);
        if (!fams.length) return null;
        return (
          <section key={g.id} className="stack" aria-label={g.name}>
            <div><h2>{g.name}</h2><p className="muted small"><WithCode text={g.about} /></p></div>
            {fams.map((f) => <Card key={f.id} f={f} open={open.has(f.id)} toggle={() => toggle(f.id)} task={task} />)}
          </section>
        );
      })}

      {guide && (
        <section className="panel stack" aria-label="Choosing a metric">
          <h2>Choosing a metric</h2>
          <p className="muted small">The metric is what the search optimises and what the test score reports. Pick the one that matches what a mistake costs you.</p>
          <div className="tablewrap whole"><table className="data guide-metrics">
            <thead><tr><th scope="col">Metric</th><th scope="col">Better</th><th scope="col">Range</th><th scope="col">What it measures</th><th scope="col">Use it when</th></tr></thead>
            <tbody>
              {guide.metrics.filter((m) => task === "all" || m.task === task).map((m) => (
                <tr key={m.id}><td><strong>{m.name}</strong><span className="small muted" style={{ display: "block" }}>{TASK_LABEL[m.task]}</span></td>
                  <td>{m.better}</td><td>{m.range}</td><td><WithCode text={m.what} /></td><td><WithCode text={m.use} /></td></tr>
              ))}
            </tbody>
          </table></div>
        </section>
      )}
      <p className="small muted">The same guide is on GitHub: <a href="https://github.com/MainTechAI/AutoML/blob/master/docs/models.md" target="_blank" rel="noreferrer">docs/models.md</a>.</p>
    </>
  );
}
