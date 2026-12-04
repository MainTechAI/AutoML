import { Fragment, useState } from "react";
import { level2Of, ReadsList, stackReads } from "./Composition";
import { family, Swatch } from "./families";
import { fmtMetric, fmtNumber, LOWER_IS_BETTER, METRIC_NAMES } from "./ui";
import type {
  RashomonClassDisagreement, RashomonMember, RashomonRegressionDisagreement, RashomonReport, RashomonTolerance,
} from "../types";

// "Models about as good as the best": the Rashomon set of a finished search (automl_v2 rashomon_report), stored
// with the run's results. Every tolerance is in the report, so switching between them needs no server.

const SHOWN = 10;      // members listed before "Show all"
const ROWS = 8;        // rows listed where the models disagree most

// "learning_rate=0.0388, max_depth=3": a narrow column may break after "=", so a value is not split in the middle
const breakable = (config: string) =>
  config.split("=").map((part, i) => <Fragment key={i}>{i > 0 && <>=<wbr /></>}{part}</Fragment>);

const pct = (eps: number) => `${+(eps * 100).toFixed(1)}%`;

/** A share of rows as a percentage; a share that is not zero never reads as "0%". */
function share(v: number): string {
  if (v === 0) return "0%";
  if (v < 0.001) return "under 0.1%";
  return `${+(v * 100).toFixed(v < 0.1 ? 1 : 0)}%`;
}

/** Decimals (3 to 5) that tell every value that differs from ``ref`` apart from it. */
function decimals(values: number[], ref: number): number {
  for (let d = 3; d < 5; d++) if (values.every((v) => v === ref || v.toFixed(d) !== ref.toFixed(d))) return d;
  return 5;
}

/** A score in the metric's terms: errors in the target's units, other scores with ``d`` decimals. */
function fmtScore(metric: string, v: number, d: number): string {
  return metric === "rmse" || metric === "mae" ? fmtNumber(v) : v.toFixed(d);
}

/** A difference of scores; one too small for ``d`` decimals reads "<0.0001", not "0.0000". */
function fmtGap(metric: string, v: number, d: number): string {
  if (metric === "rmse" || metric === "mae" || v === 0 || v >= 0.5 * 10 ** -d) return fmtScore(metric, v, d);
  return `<${(10 ** -d).toFixed(d)}`;
}

/** A score, with as many decimals as it takes to tell it from ``ref`` (up to five). */
function fmtApart(metric: string, v: number, ref: number): string {
  return fmtScore(metric, v, decimals([v], ref));
}

function fmtFit(s: number): string {
  if (s < 1) return `${+s.toPrecision(2)} s`;
  if (s < 10) return `${s.toFixed(1)} s`;
  if (s < 90) return `${Math.round(s)} s`;
  return `${Math.round(s / 60)} min`;
}

const prob = (p: number) => p.toFixed(2);

function Marks({ m, t }: { m: RashomonMember; t: RashomonTolerance }) {
  const marks: string[] = [];
  if (m.is_best) marks.push("Best");
  if (t.fastest?.trial === m.trial) marks.push("Fastest");
  if (t.simplest?.trial === m.trial) marks.push("Simplest");
  if (!marks.length) return null;
  return <>{marks.map((x) => <span key={x} className={`badge rash-mark${x === "Best" ? " strong" : ""}`}>{x}</span>)}</>;
}

/** Links from a stacked model's row to the diagram of the final model. */
interface FinalLinks { inFinal: Set<number>; showInFinal: (trial: number) => void }

/** What a member is: its settings, or for a stacked model the models it reads (by family and trial). */
function Config({ m, links }: { m: RashomonMember; links: FinalLinks }) {
  if (m.source !== "stack" || !m.reads?.length)
    return <span className="small muted rash-config">{breakable(m.config)}{m.trial >= 0 ? ` · trial ${m.trial}` : ""}</span>;
  const what = stackReads(level2Of(m.family), m.reads.length, m.family === "stack_lgbm");
  return (
    <span className="small muted rash-reads">{what[0].toUpperCase() + what.slice(1)}: <ReadsList reads={m.reads} />.
      {" "}{links.inFinal.has(m.trial)
        ? <button className="linkish" onClick={() => links.showInFinal(m.trial)}>See it in the final model</button>
        : "It is not part of the final model."}</span>
  );
}

function Members({ t, metric, links }: { t: RashomonTolerance; metric: string; links: FinalLinks }) {
  const [all, setAll] = useState(false);
  const best = t.members[0];
  const rows = all ? t.members : t.members.slice(0, SHOWN);
  const name = METRIC_NAMES[metric] ?? metric;
  const d = decimals(rows.map((m) => m.score), best.score);  // one precision for the whole column
  return (
    <>
      <div className="tablewrap whole"><table className="data rash-members">
        <thead><tr><th scope="col">Model and settings</th><th scope="col" className="n">{name} (search)</th>
          <th scope="col" className="n">Gap to the best</th><th scope="col" className="n">Fit time</th><th scope="col" className="n">In final model</th></tr></thead>
        <tbody>
          {rows.map((m) => (
            <tr key={m.trial}>
              <td className="wrap"><span className="rash-model"><span className="families"><span><Swatch model={m.family} />{family(m.family).label}</span></span>
                <Marks m={m} t={t} /></span>
                <Config m={m} links={links} /></td>
              <td className="n">{fmtScore(metric, m.score, d)}</td>
              <td className="n">{m.is_best ? "—" : <>{fmtGap(metric, Math.abs(m.score - best.score), d)} <span className="muted small">({m.gap_pct < 0.05 ? "<0.1" : m.gap_pct.toFixed(1)}%)</span></>}</td>
              <td className="n">{fmtFit(m.fit_seconds)}{m.source === "stack" ? <span className="muted small"> + its models</span> : null}</td>
              <td className="n">{m.ensemble_weight > 0 ? `${(100 * m.ensemble_weight).toFixed(0)}%` : ""}</td>
            </tr>
          ))}
        </tbody>
      </table></div>
      {t.members.length > SHOWN && (
        <div><button className="btn quiet" aria-expanded={all} onClick={() => setAll(!all)}>
          {all ? "Show fewer" : `Show all ${t.members.length}`}</button></div>
      )}
    </>
  );
}

function ClassDisagreement({ d, t, classes }: { d: RashomonClassDisagreement; t: RashomonTolerance; classes: string[] }) {
  const atLeast = t.members_with_predictions < t.set_size ? "at least " : "";
  const binary = classes.length === 2;
  const rows = d.rows.slice(0, ROWS);
  const P = (c: string) => `P(“${c}”)`;
  return (
    <>
      <p className="small">
        On {atLeast}<strong>{share(d.ambiguity)}</strong> of the training rows, at least one of these models predicts another class than the best one.
        {" "}The most different one alone ({family(d.most_different.family).label}{d.most_different.trial >= 0 ? `, trial ${d.most_different.trial}` : ""}) does on {atLeast}<strong>{share(d.discrepancy)}</strong>.
        {" "}The predicted probability of the same row differs between them by {atLeast}{prob(d.spread_median)} for a typical row (the median), and by {prob(d.spread_p90)} or more for one row in ten.
      </p>
      {rows.length > 0 && (
        <>
          <div className="tablewrap whole"><table className="data rash-rows">
            <thead><tr><th scope="col" className="n">Row</th><th scope="col">Actual</th>
              {!binary && <th scope="col">Class</th>}
              <th scope="col">Best model</th><th scope="col">Range over these models</th><th scope="col">Most different here</th></tr></thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.row}>
                  <td className="n">{r.table_row ?? r.row + 1}</td>
                  <td>{r.actual ?? "—"}</td>
                  {!binary && <td>{r.class}</td>}
                  <td>{prob(r.best_probability)} <span className="muted small">→ {r.best_class}</span></td>
                  <td><RangeBar low={r.low} high={r.high} mark={r.best_probability} /> {prob(r.low)}–{prob(r.high)}</td>
                  <td>{prob(r.other_probability)} <span className="muted small">→ {r.other_class} · {family(r.other_family).label}</span></td>
                </tr>
              ))}
            </tbody>
          </table></div>
          <p className="muted small">The rows where the predicted probability{binary ? ` ${P(classes[1])}` : " of a class"} varies most between these models.
            {" "}Row numbers are those of your table; the probabilities come from cross-validation, so no model saw the row it predicts.
            {" "}The arrow shows the class each model predicts{binary ? " at a threshold of 0.5" : " (its most probable class)"}.</p>
        </>
      )}
    </>
  );
}

function RegressionDisagreement({ d, t, target }: { d: RashomonRegressionDisagreement; t: RashomonTolerance; target: string }) {
  const atLeast = t.members_with_predictions < t.set_size ? "at least " : "";
  const sd = (v: number | null) => (v === null ? "" : ` (${fmtNumber(v)} standard deviations of “${target}”)`);
  const rows = d.rows.slice(0, ROWS);
  return (
    <>
      <p className="small">
        For a typical row (the median), the predictions of these models span {atLeast}<strong>{fmtNumber(d.range_median)}</strong>{sd(d.range_median_sd)};
        {" "}for one row in ten, {fmtNumber(d.range_p90)} or more{sd(d.range_p90_sd)}.
      </p>
      {rows.length > 0 && (
        <>
          <div className="tablewrap whole"><table className="data rash-rows">
            <thead><tr><th scope="col" className="n">Row</th><th scope="col" className="n">Actual</th><th scope="col" className="n">Best model</th>
              <th scope="col">Range over these models</th><th scope="col">Most different here</th></tr></thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.row}>
                  <td className="n">{r.table_row ?? r.row + 1}</td>
                  <td className="n">{r.actual === undefined ? "—" : fmtNumber(r.actual)}</td>
                  <td className="n">{fmtNumber(r.best_prediction)}</td>
                  <td>{fmtNumber(r.low)} to {fmtNumber(r.high)}</td>
                  <td>{fmtNumber(r.other_prediction)} <span className="muted small">· {family(r.other_family).label}</span></td>
                </tr>
              ))}
            </tbody>
          </table></div>
          <p className="muted small">The rows where the predictions of these models differ most. Row numbers are those of your table; the predictions come from cross-validation, so no model saw the row it predicts.</p>
        </>
      )}
    </>
  );
}

/** Where a probability range lies between 0 and 1, with the best model's value marked. */
function RangeBar({ low, high, mark }: { low: number; high: number; mark: number }) {
  return (
    <span className="rash-bar" aria-hidden="true">
      <span className="rash-bar-range" style={{ left: `${low * 100}%`, width: `${Math.max(1, (high - low) * 100)}%` }} />
      <span className="rash-bar-mark" style={{ left: `${mark * 100}%` }} />
    </span>
  );
}

function Advice({ t }: { t: RashomonTolerance }) {
  const best = t.members[0];
  const label = (m: RashomonMember) => family(m.family).label;
  const fit = (m: RashomonMember) => `fits in ${fmtFit(m.fit_seconds)} instead of ${fmtFit(best.fit_seconds)}${best.source === "stack" ? " plus its models" : ""}`;
  const behind = (m: RashomonMember) => `${m.gap_pct < 0.05 ? "less than 0.1" : m.gap_pct.toFixed(1)}% behind`;
  const alt: string[] = [];
  const { simplest: s, fastest: f } = t;
  if (s && f && s.trial === f.trial) alt.push(`${label(s)} is a simpler model, ${behind(s)}, and ${fit(f)}`);
  else {
    if (s) alt.push(`${label(s)} is a simpler model, ${behind(s)}`);
    if (f) alt.push(`${label(f)} ${fit(f)}`);
  }
  return (
    <div className="notice info small rash-advice"><div className="stack" style={{ gap: 6 }}>
      <strong>What to do with this</strong>
      <span>When several models are about as good, the score alone does not decide between them: a simpler or faster one may serve you just as well{alt.length ? `. Here, ${alt.join("; ")}.` : "."}</span>
      <span>For rows like those listed, the prediction depends on which of these models you use: check such rows before relying on one answer.</span>
      <span className="muted">This view is for reading: the model you download is still the one under “The model you get”.</span>
    </div></div>
  );
}

export default function Rashomon({ report, target, openGuide, inFinal, showInFinal }: {
  report: RashomonReport | null | undefined; target: string; openGuide: () => void;
  /** The models the final model uses (its diagram), and how to show one there. */
  inFinal?: Set<number>; showInFinal?: (trial: number) => void;
}) {
  const links: FinalLinks = { inFinal: inFinal ?? new Set(), showInFinal: showInFinal ?? (() => undefined) };
  const [eps, setEps] = useState(0.05);
  const guide = <button className="linkish" onClick={openGuide}>read about Rashomon sets in the Guide</button>;
  const intro = (
    <p className="muted small">A search often finds several models with nearly the same score that still give different answers for some rows.
      {" "}Such a group is called a Rashomon set; {guide}.</p>
  );
  if (!report || !report.tolerances?.length)
    return (
      <section className="panel stack" aria-label="Models about as good as the best">
        <h2>Models about as good as the best</h2>
        {intro}
        <p className="small">Not available for this result: it was made before AutoML Studio showed this. Run the plan again to see it.</p>
      </section>
    );
  const t = report.tolerances.find((x) => Math.abs(x.eps - eps) < 1e-9) ?? report.tolerances[0];
  const metric = report.metric;
  const name = METRIC_NAMES[metric] ?? metric;
  const lower = LOWER_IS_BETTER.has(metric);
  const th = t.threshold;
  const others = t.set_size - 1;
  const d = t.disagreement;
  return (
    <section className="panel stack" aria-label="Models about as good as the best">
      <h2>Models about as good as the best</h2>
      {intro}
      <div className="rash-head">
        <p className="rash-headline" aria-live="polite">{others > 0
          ? <><strong>{t.set_size} of {t.candidates}</strong> models are within {pct(t.eps)} of the best</>
          : <>No other model is within {pct(t.eps)} of the best <span className="muted">(of {t.candidates})</span></>}</p>
        <div className="chips" role="group" aria-label="Within how much of the best">
          {report.tolerances.map((x) => <button key={x.eps} className="chip" aria-pressed={x.eps === t.eps} onClick={() => setEps(x.eps)}>{pct(x.eps)}</button>)}
        </div>
      </div>
      <p className="small">
        Best {name} during the search: <strong>{fmtMetric(metric, th.best_score)}</strong>. Within {pct(t.eps)} means
        {" "}{name} {th.direction} <strong>{fmtApart(metric, th.score, th.best_score)}</strong>
        {lower ? ` (at most ${pct(t.eps)} above the best).` : ` (its distance from a perfect score of 1 is at most ${pct(t.eps)} larger than the best one's).`}
        {" "}Scores come from the search's cross-validation on the training rows.
        {t.set_size > 1 && <> These models come from {t.families} {t.families === 1 ? "family" : "families"}.</>}
      </p>
      <Members key={t.eps} t={t} metric={metric} links={links} />
      {others > 0 && (
        <div className="stack" style={{ gap: 10 }}>
          <h3 style={{ margin: 0 }}>Where they disagree</h3>
          {d === null
            ? <p className="small muted">The search kept the validation predictions of only the best of these models, so it cannot tell where they disagree.</p>
            : report.task === "regression"
              ? <RegressionDisagreement d={d as RashomonRegressionDisagreement} t={t} target={target} />
              : <ClassDisagreement d={d as RashomonClassDisagreement} t={t} classes={report.classes ?? []} />}
          {d !== null && t.members_with_predictions < t.set_size && (
            <p className="muted small">The search keeps the validation predictions only of its best trials (25 at most) and its stacked models, so this covers {t.members_with_predictions} of these {t.set_size}; with all of them the models could only disagree more.</p>
          )}
          {d !== null && metric === "roc_auc" && (report.classes ?? []).length === 2 && (
            <p className="muted small">ROC AUC only measures how well a model ranks the rows, so two models can tie on it while one gives a higher probability to every row. Part of this disagreement can be such a shift, not a different ranking.</p>
          )}
        </div>
      )}
      {others > 0 && <Advice t={t} />}
    </section>
  );
}
