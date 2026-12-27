import { Fragment, useEffect, useState } from "react";
import { api, mode, withToken } from "../api";
import { systemName } from "../components/CatalogPicker";
import { ArmCompare, BarList, Confusion, PredictedActual } from "../components/charts";
import Composition, { COMPOSITION_ID } from "../components/Composition";
import { family, Swatch } from "../components/families";
import Rashomon from "../components/Rashomon";
import { Button, ErrorNote, fmtBytes, fmtMetric, fmtNumber, Head, LOWER_IS_BETTER, METRIC_NAMES } from "../components/ui";
import type { ArmResult, Baseline, CatalogEntry, DatasetMeta, ExperimentResult, Plan, RunInfo, RunResult } from "../types";
import ExperimentView from "./ExperimentView";

/** One sentence per plan compared with the first one. All plans are compared on the first plan's metric (runner.py). */
function verdict(r: RunResult): string {
  return r.comparisons.map((c) => compareSentence(r, c, r.arms[0].metric)).join(" ");
}

function compareSentence(r: RunResult, c: RunResult["comparisons"][number], metric: string): string {
  const a = r.arms[c.arm].title, b = r.arms[c.versus].title;
  if (c.difference === null) return `“${a}” and “${b}” cannot be compared: ${METRIC_NAMES[metric]} is undefined on this test set.`;
  const d = fmtMetric(metric, Math.abs(c.difference));
  if (!c.significant)
    return `“${a}” and “${b}” differ by ${d} ${METRIC_NAMES[metric]}, which is within what chance alone produces on this test set (p = ${c.p_holm.toFixed(2)}). Treat them as equally good.`;
  return `“${c.better ? a : b}” is better by ${d} ${METRIC_NAMES[metric]} (p = ${c.p_holm.toFixed(3)} after correction), a difference unlikely to be chance.`;
}

const GUESSES = new Set(["random", "majority", "mean", "median"]);

/** One sentence on what the baselines say: is the model better than guessing, and than a simple model? */
function baselineVerdict(rows: Baseline[], metric: string): { tone: "good" | "warn" | "info"; text: string } {
  const name = METRIC_NAMES[metric] ?? metric;
  const guesses = rows.filter((r) => GUESSES.has(r.id));
  const simple = rows.filter((r) => !GUESSES.has(r.id));
  const notBeaten = guesses.find((r) => !r.better);
  if (notBeaten)
    return { tone: "warn", text: `The model is not clearly better than “${notBeaten.name.toLowerCase()}” on ${name}. It may have learned little from these columns: check the target, the data checks and whether the useful columns are there.` };
  const beats = simple.find((r) => r.worse);
  if (beats)
    return { tone: "warn", text: `A ${beats.name.toLowerCase()} does better than the searched model on ${name}. Consider it: it is smaller, faster and easier to explain. More search time or the Experiment comparison can tell whether the gap is real.` };
  const tie = simple.find((r) => !r.better);
  if (tie)
    return { tone: "info", text: `Clearly better than guessing, but about as good as a ${tie.name.toLowerCase()} on ${name}. A simple model may be enough here, and it is easier to explain.` };
  return { tone: "good", text: `Clearly better than guessing and than the simple models on ${name}: the search found structure they miss.` };
}

function Baselines({ a, m }: { a: ArmResult; m: string }) {
  const rows = a.baselines ?? [];
  if (!rows.length) return null;
  const v = baselineVerdict(rows, m);
  const lower = LOWER_IS_BETTER.has(m);
  return (
    <section className="panel stack" aria-label="Compared with simple baselines">
      <h2>Better than guessing?</h2>
      <div className={`notice ${v.tone === "warn" ? "" : "info"} small`}><span>{v.text}</span></div>
      <div className="tablewrap whole"><table className="data">
        <thead><tr><th scope="col">Compared with</th><th scope="col" className="n">Test {METRIC_NAMES[m] ?? m}</th>
          <th scope="col" className="n">The model is better by</th><th scope="col">95% interval</th></tr></thead>
        <tbody>
          <tr><td><strong>This model</strong></td><td className="n"><strong>{fmtMetric(m, a.metrics[m])}</strong></td><td /><td /></tr>
          {rows.map((r) => (
            <tr key={r.id}>
              <td className="wrap">{r.name}<span className="small muted" style={{ display: "block" }}>{r.about}</span></td>
              <td className="n">{fmtMetric(m, r.score)}</td>
              <td className="n">{r.gain >= 0 ? "" : "−"}{fmtMetric(m, Math.abs(r.gain))}</td>
              <td className="small">{r.ci ? `${fmtMetric(m, r.ci[0])} to ${fmtMetric(m, r.ci[1])}` : "—"}
                {" "}<span className={r.better ? "" : "muted"}>{r.better ? "· clearly better" : r.worse ? "· clearly worse" : "· not clearly different"}</span></td>
            </tr>
          ))}
        </tbody>
      </table></div>
      <p className="muted small">All scored on the same test rows; the simple models were fitted on the same training rows. “Better by” is positive when the model wins{lower ? " (a smaller error)" : ""}; the interval comes from 1,000 paired bootstrap resamples of the test rows.</p>
    </section>
  );
}

function Ensemble({ a }: { a: ArmResult }) {
  const by = new Map<string, { w: number; n: number }>();
  for (const e of a.ensemble) {
    const cur = by.get(e.model) ?? { w: 0, n: 0 };
    by.set(e.model, { w: cur.w + e.weight, n: cur.n + 1 });
  }
  return (
    <span className="families">
      {[...by.entries()].sort((x, y) => y[1].w - x[1].w).map(([model, { w, n }]) => (
        <span key={model}><Swatch model={model} />{family(model).label} {(100 * w).toFixed(0)}%{n > 1 ? ` (${n} settings)` : ""}</span>
      ))}
    </span>
  );
}

export default function ResultsView({ runId, again, trainWinner, openRun, openGuide }: {
  runId: string; again: () => void; trainWinner: (p: Plan) => void; openRun: (runId: string) => void;
  /** Open a Guide article, e.g. "rashomon-sets". */
  openGuide: (article: string) => void;
}) {
  const [info, setInfo] = useState<RunInfo | null>(null);
  const [arm, setArm] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [script, setScript] = useState<string | null>(null);
  const [demoNote, setDemoNote] = useState(false);
  const [published, setPublished] = useState<CatalogEntry | null>(null);
  const [focus, setFocus] = useState<{ trial: number; n: number } | null>(null);  // a model to mark in the diagram
  useEffect(() => {  // a table from the scientific catalogue: show the benchmark's scores for it
    if (!info) return;
    api.get<DatasetMeta>(`/api/datasets/${info.spec.dataset_id}`).then((m) => {
      const id = Number(m.source?.openml_id);
      if (m.source?.connector !== "openml" || !id) return;
      api.get<{ datasets: CatalogEntry[] }>("/api/catalog").then((c) => {
        const e = c.datasets.find((d) => d.id === id && d.benchmark && d.target === info.spec.target);
        if (e) setPublished(e);
      });
    }).catch(() => undefined);
  }, [info]);

  useEffect(() => {
    setScript(null);  // the script of the run shown before
    api.get<RunInfo>(`/api/runs/${runId}`).then((r) => { setInfo(r); setArm(r.result?.best_arm ?? 0); }).catch((e) => setError(e.message));
  }, [runId]);

  if (error) return <ErrorNote message={error} />;
  if (!info) return <p className="muted">Loading results…</p>;
  const group = info.spec.group && info.spec.group_targets ? (
    <div className="chips" role="group" aria-label="Results for">
      {info.spec.group.map((id, i) => <button key={id} className="chip" aria-pressed={id === runId} onClick={() => id !== runId && openRun(id)}>
        {info.spec.group_targets![i]}</button>)}
    </div>
  ) : null;
  if (!info.result) return <>{group}<Head title="No results yet" /><p className="muted">The run for “{info.spec.target}” is {info.status.state}.</p><ErrorNote message={info.status.error ?? null} /></>;
  if ((info.result as ExperimentResult).kind === "experiment")
    return <ExperimentView res={info.result as ExperimentResult} trainWinner={trainWinner} />;
  const res = info.result as RunResult;
  const a: ArmResult = res.arms[arm];
  const m = a.metric;
  const plan = a.plan;
  const lower = LOWER_IS_BETTER.has(m);

  return (
    <>
      {group}
      {/* The headline number: a small metric label over the number. The heading's text stays "Test ROC AUC: 0.785". */}
      <header className="head head-stat">
        <h1><span className="stat-label">{`${group ? `“${info.spec.target}”: t` : "T"}est ${METRIC_NAMES[m] ?? m}`}<span className="sr-only">:</span></span>
          {" "}<span className="stat-value">{fmtMetric(m, a.metrics[m])}</span></h1>
        <p>
          Measured once on {res.n_test.toLocaleString()} rows the model never saw.{" "}
          {a.ci[0] != null && a.ci[1] != null
            ? <>The true value lies between {fmtMetric(m, a.ci[0])} and {fmtMetric(m, a.ci[1])} with 95% confidence{lower ? " (lower is better)" : ""}.</>
            : <>{a.fit ? "Too few test rows" : "The test rows have too few examples of some class"} for a confidence interval{lower ? "; lower is better" : ""}.</>}
        </p>
      </header>

      {published?.benchmark && (() => {
        const b = published.benchmark;
        const yours = a.metrics[b.metric] as number | undefined;
        return (
          <section className="notice info small" aria-label="Published benchmark"><p style={{ margin: 0 }}>
            <strong>Published benchmark for {published.name}</strong> (test {METRIC_NAMES[b.metric] ?? b.metric}{b.metric === "log_loss" ? ", lower is better" : ""}):
            {" "}automl_v2 {fmtMetric(b.metric, b.automl_v2)}, best of {b.systems} systems {fmtMetric(b.metric, b.best)} ({systemName(b.best_system)})
            {b.autogluon !== null && b.best_system !== "autogluon" ? `, AutoGluon ${fmtMetric(b.metric, b.autogluon)}` : ""}.
            {" "}This run: {fmtMetric(b.metric, yours)}. The benchmark averaged the AutoML Benchmark's cross-validation folds with {b.budget_s / 60} minutes and 8 cores per run;
            this run used one held-out split, so expect some difference. <a href={`https://www.openml.org/t/${b.task}`} target="_blank" rel="noreferrer">OpenML task {b.task}</a>
          </p></section>
        );
      })()}

      {res.failed?.map((f, i) => <p key={i} className="notice info small">“{f.title}” produced no model: {f.error}</p>)}

      {res.arms.length > 1 && (
        <section className="panel stack">
          <h2>Plans compared on the same test rows</h2>
          {/* one metric for all plans, whichever is shown below; an interval is of a plan's own metric */}
          <ArmCompare metric={res.arms[0].metric} arms={res.arms.filter((x) => x.metrics[res.arms[0].metric] != null).map((x) => ({
            title: x.title, value: x.metrics[res.arms[0].metric] as number, ci: x.metric === res.arms[0].metric ? x.ci : [null, null] }))} />
          <p>{verdict(res)}</p>
          <div className="chips" role="group" aria-label="Show plan">
            {res.arms.map((x, i) => <button key={i} className="chip" aria-pressed={i === arm} onClick={() => { setArm(i); setScript(null); }}>{x.title}</button>)}
          </div>
        </section>
      )}

      <div className="grid2">
        <section className="panel stack">
          <h2>All test scores</h2>
          <dl className="kv nums">
            {Object.entries(a.metrics).filter(([, v]) => v !== null).map(([k, v]) => (
              <Fragment key={k}><dt>{METRIC_NAMES[k] ?? k}</dt><dd>{fmtMetric(k, v)}</dd></Fragment>
            ))}
            <dt>Score during search</dt><dd>{fmtMetric(m, a.cv_score)} (cross-validated)</dd>
          </dl>
        </section>
        <section className="panel stack">
          <h2>The model you get</h2>
          <dl className="kv nums">
            <dt>Made of</dt><dd><Ensemble a={a} />
              {a.composition && a.composition.kind !== "single" && <span className="small" style={{ display: "block" }}>
                <a href={`#${COMPOSITION_ID}`} onClick={(e) => { e.preventDefault(); setFocus({ trial: NaN, n: (focus?.n ?? 0) + 1 }); }}>How it is built</a></span>}</dd>
            <dt>File size</dt><dd>{fmtBytes(a.size_bytes)}{plan.max_model_bytes ? ` (limit ${fmtBytes(plan.max_model_bytes)})` : ""}</dd>
            <dt>One prediction</dt><dd>{a.latency_ms.toFixed(1)} ms{plan.max_predict_ms ? ` (limit ${plan.max_predict_ms} ms)` : ""}</dd>
            {a.threshold !== null && a.threshold !== undefined && <><dt>Says “{a.classes[1]}” when</dt>
              <dd>probability ≥ {a.threshold.toFixed(2)}{a.threshold_note ? <span className="small muted" style={{ display: "block" }}>{a.threshold_note}</span> : null}</dd></>}
            <dt>Models tried</dt><dd>{a.n_trials} in {Math.round(a.fit_seconds)} s</dd>
          </dl>
          <div className="row">
            {__HOSTED__ && mode() === "demo"
              ? <Button kind="primary" onClick={() => setDemoNote(true)}>Download the model</Button>  // a recording has no model file
              : <a className="btn primary" href={withToken(`/api/runs/${runId}/model/${arm}`)} download>Download the model</a>}
            <Button onClick={() => api.get<string>(`/api/runs/${runId}/script/${arm}`).then(setScript)}>Show how to use it</Button>
          </div>
          {demoNote && <p className="small muted" role="status">The demo is a recording, so it has no model file to download. Install AutoML Studio to train on your own data and download the model.</p>}
        </section>
      </div>
      <Composition key={`c${arm}`} c={a.composition} focus={focus} />
      <Baselines a={a} m={m} />

      {script && (
        <section className="panel stack">
          <h3>Predict new rows with Python</h3>
          <pre className="small" style={{ overflow: "auto", margin: 0 }}><code>{script}</code></pre>
        </section>
      )}

      {a.importance && a.importance.length > 0 && (
        <section className="panel stack">
          <h2>Which columns matter</h2>
          <p className="muted small">How much the test score drops when a column's values are shuffled. Near zero means the model barely uses it.</p>
          <BarList label="Column importance" format={(v) => fmtMetric(m, v)}
            items={a.importance.slice(0, 12).map((x) => ({ name: x.feature, value: x.importance, note: x.std == null ? undefined : `± ${fmtMetric(m, x.std)}` }))} />
        </section>
      )}

      {a.fit ? (
        <section className="panel stack">
          <h2>How close the predictions are</h2>
          <p className="small">Half of the test predictions are within {fmtNumber(a.fit.errors.median)} of the true value, and 90% within {fmtNumber(a.fit.errors.p90)}.
            {" "}The largest error is {fmtNumber(a.fit.errors.max)}.
            {Math.abs(a.fit.errors.bias) > 0.1 * a.fit.errors.median
              ? ` On average the model predicts ${fmtNumber(Math.abs(a.fit.errors.bias))} too ${a.fit.errors.bias > 0 ? "high" : "low"}.`
              : " It is not systematically too high or too low."}</p>
          <PredictedActual actual={a.fit.actual} predicted={a.fit.predicted} target={info.spec.target} />
          <p className="muted small">Each point is a test row{a.fit.actual.length < res.n_test ? ` (a random ${a.fit.actual.length} of ${res.n_test.toLocaleString()})` : ""}. Points on the dashed line are exact; points above it are predicted too high.</p>
        </section>
      ) : a.confusion && (
        <section className="panel stack">
          <h2>Where it is right and wrong</h2>
          <Confusion matrix={a.confusion} classes={a.classes} />
        </section>
      )}

      <Rashomon key={arm} report={a.rashomon} target={info.spec.target} openGuide={() => openGuide("rashomon-sets")}
        inFinal={new Set((a.composition?.kind === "ensemble" ? a.composition.models : []).map((x) => x.trial))}
        showInFinal={(trial) => setFocus({ trial, n: (focus?.n ?? 0) + 1 })} />

      <section className="panel stack">
        <h2>Best models found</h2>
        <div className="tablewrap">
          <table className="data">
            <thead><tr><th scope="col" className="n">Trial</th><th scope="col">Model</th><th scope="col" className="n">{METRIC_NAMES[m]} (search)</th><th scope="col" className="n">Size</th><th scope="col" className="n">Prediction</th><th scope="col">In final model</th></tr></thead>
            <tbody>
              {a.leaderboard.slice(0, 15).map((r) => (
                <tr key={r.trial}>
                  <td className="n">{r.trial >= 0 ? r.trial : "–"}</td><td><span className="families"><span><Swatch model={r.model} />{family(r.model).label}</span></span></td><td className="n">{fmtMetric(m, r.score)}</td>
                  <td className="n">{fmtBytes(r.size_kb * 1024)}</td><td className="n">{r.latency_ms.toFixed(1)} ms</td>
                  <td>{r.ensemble_weight > 0 ? `${(100 * r.ensemble_weight).toFixed(0)}%` : r.feasible ? "" : "breaks a limit"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {res.prep_log.length > 0 && <p className="small muted">Before training: {res.prep_log.join("; ")}.</p>}
      <div className="row"><Button onClick={again}>Try another plan</Button></div>
    </>
  );
}
