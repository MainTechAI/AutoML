import { useState } from "react";
import type { Flow } from "../App";
import { api } from "../api";
import { Button, ErrorNote, Head, METRIC_NAMES } from "../components/ui";
import type { Paper, Research, Settings } from "../types";

const STRENGTH: Record<string, string> = { strong: "Strong evidence", moderate: "Moderate evidence", weak: "Weak evidence" };

export default function ResearchView({ flow, settings, goSettings, setUp }: {
  flow: Flow; settings: Settings | null; goSettings: () => void;
  setUp: (p: { repeats: number; folds: number; metric?: string }) => void;
}) {
  const [question, setQuestion] = useState(() =>
    flow.target ? `Best methods for predicting “${flow.target}” from tabular data${flow.goal ? `: ${flow.goal}` : ""}` : "");
  const [res, setRes] = useState<Research | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const hasKey = settings && (settings.keys[settings.provider] || settings.provider === "ollama");

  async function run() {
    setBusy(true);
    setError(null);
    try {
      setRes(await api.post<Research>("/api/research", { question, dataset_id: flow.dataset?.id ?? null, target: flow.target }));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const byId = new Map<string, Paper>((res?.papers ?? []).map((p) => [p.id, p]));
  const cite = (ids: string[]) => ids.map((id) => {
    const p = byId.get(id);
    return p ? <a key={id} className="cite" href={p.url} target="_blank" rel="noreferrer" title={p.title}>[{(p.authors[0] ?? "").split(" ").pop()} {p.year}]</a> : null;
  });

  return (
    <>
      <Head title="What does the research say?">
        Searches OpenAlex and arXiv for papers on your problem, summarises the evidence with citations, and drafts an
        experiment plan you can test here. Only papers that were actually found can be cited.
      </Head>
      <section className="panel stack">
        <label className="field">
          Your question
          <textarea className="input" value={question} onChange={(e) => setQuestion(e.target.value)}
            placeholder="e.g. Which methods work best for predicting customer churn with strong class imbalance?" />
        </label>
        <div className="row">
          {hasKey ? <Button kind="primary" onClick={run} busy={busy} disabled={question.trim().length < 8}>Search and summarise</Button>
            : <Button onClick={goSettings}>Connect an AI model</Button>}
          {busy && <span className="muted small">Searching papers and reading abstracts, usually under a minute.</span>}
        </div>
      </section>
      <ErrorNote message={error} />

      {res && (
        <>
          {res.sources_failed.length > 0 && <div className="notice info small"><span>Some sources did not respond: {res.sources_failed.join(", ")}. The summary uses the rest.</span></div>}
          <section className="stack">
            <h2>Findings</h2>
            <ul className="checks">
              {res.report.findings.map((f, i) => (
                <li key={i} className="check" style={{ gridTemplateColumns: "1fr auto" }}>
                  <p>{f.claim} {cite(f.papers)}</p>
                  <span className="badge">{STRENGTH[f.strength]}</span>
                </li>
              ))}
            </ul>
          </section>
          <section className="stack">
            <h2>Methods worth testing</h2>
            <ul className="checks">
              {res.report.methods.map((mth, i) => (
                <li key={i} className="check" style={{ gridTemplateColumns: "1fr auto" }}>
                  <div className="stack" style={{ gap: 4 }}>
                    <h3>{mth.name} {cite(mth.papers)}</h3>
                    <p>{mth.why}</p>
                    <p className="small muted">How to test: {mth.how_to_test}</p>
                  </div>
                  <span className="badge">{mth.available_here ? "Testable here" : "Not in this app yet"}</span>
                </li>
              ))}
            </ul>
          </section>
          <section className="panel stack">
            <h2>Experiment plan</h2>
            <p className="muted small">Written before seeing any results, so the outcome can't steer the analysis.</p>
            <dl className="kv">
              <dt>Hypotheses</dt><dd><ul style={{ margin: 0, paddingLeft: 18 }}>{res.report.protocol.hypotheses.map((h, i) => <li key={i}>{h}</li>)}</ul></dd>
              <dt>Baselines</dt><dd>{res.report.protocol.baselines.join("; ")}</dd>
              <dt>Validation</dt><dd>{res.report.protocol.validation}</dd>
              <dt>Main metric</dt><dd>{METRIC_NAMES[res.report.protocol.primary_metric] ?? res.report.protocol.primary_metric}</dd>
              <dt>Statistics</dt><dd>{res.report.protocol.statistical_test}</dd>
              <dt>Matters if</dt><dd>{res.report.protocol.minimum_effect}</dd>
              <dt>Could mislead</dt><dd>{res.report.protocol.threats_to_validity.join("; ")}</dd>
            </dl>
            <div className="row">
              <Button kind="primary" onClick={() => setUp({ repeats: 3, folds: 5, metric: res.report.protocol.primary_metric })}>
                Set up this experiment
              </Button>
              <span className="small muted">Opens the plan step with a repeated cross-validation comparison and this metric. Choose the plans that test each hypothesis.</span>
            </div>
          </section>
          {res.report.gaps.length > 0 && (
            <section className="stack"><h3>What the papers don't answer</h3><ul>{res.report.gaps.map((g, i) => <li key={i}>{g}</li>)}</ul></section>
          )}
          <section className="stack">
            <h2>Papers found</h2>
            {res.citations_removed > 0 && <p className="small muted">{res.citations_removed} citation(s) to papers that were not retrieved were removed.</p>}
            <ul className="papers">
              {res.papers.map((p) => (
                <li key={p.id}>
                  <span className="muted small num">{p.year ?? ""}</span>
                  <span><a href={p.url} target="_blank" rel="noreferrer">{p.title}</a>
                    <span className="small muted"> {p.authors.slice(0, 3).join(", ")}{p.venue ? `, ${p.venue}` : ""}{p.citations !== null ? `, cited ${p.citations}×` : ""}</span></span>
                </li>
              ))}
            </ul>
          </section>
        </>
      )}
    </>
  );
}
