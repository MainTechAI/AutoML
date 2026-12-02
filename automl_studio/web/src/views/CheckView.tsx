import { useEffect, useRef, useState } from "react";
import type { Flow } from "../App";
import { api } from "../api";
import { BarList, Histogram } from "../components/charts";
import ClusterExplorer from "../components/Clusters";
import TextCategories from "../components/TextCategories";
import { aiReady, Button, ErrorNote, fmtNumber, Head, METRIC_NAMES, SeverityBadge } from "../components/ui";
import type { Check, Fix, Profile, Review, Settings } from "../types";

const FIX_LABEL: Record<string, string> = {
  drop_column: "Leave this column out",
  convert_datetime: "Split into date parts",
  drop_rare_classes: "Remove rows of rare outcomes",
  text_categories: "Add AI categories",
};

const sameFix = (a: Fix, b: Fix) => a.action === b.action && a.column === b.column;

export default function CheckView({ flow, update, settings, goSettings, next }: {
  flow: Flow; update: (p: Partial<Flow>) => void; settings: Settings | null; goSettings: () => void; next: () => void;
}) {
  const [error, setError] = useState<string | null>(null);
  const [review, setReview] = useState<Review | null>(null);
  const [reviewing, setReviewing] = useState(false);
  const [categorise, setCategorise] = useState<string | null>(null);
  // Checks for the other columns to predict, kept per dataset and column: a column of another table may share the name.
  const [extra, setExtra] = useState<Record<string, Profile>>({});
  const asked = useRef(new Set<string>());  // requested already: each one is fetched once
  const extraKey = (t: string) => `${flow.dataset?.id}/${t}`;
  useEffect(() => {
    if (!flow.dataset) return;
    for (const t of flow.also) {
      const key = extraKey(t);
      if (asked.current.has(key)) continue;
      asked.current.add(key);
      api.get<Profile>(`/api/datasets/${flow.dataset.id}/profile?target=${encodeURIComponent(t)}`)
        .then((p) => setExtra((old) => ({ ...old, [key]: p })))
        .catch((e) => { asked.current.delete(key); setError((e as Error).message); });
    }
  }, [flow.dataset, flow.also]);
  const prof = flow.profile;
  const catFix = (column: string) => flow.fixes.find((f) => f.action === "text_categories" && f.column === column);
  const useCategories = (column: string, model_id: string) => {
    update({ fixes: [...flow.fixes.filter((f) => !(f.action === "text_categories" && f.column === column)),
      { action: "text_categories", column, model_id }], arms: [] });
    setCategorise(null);
  };

  useEffect(() => {
    if (prof || !flow.dataset || !flow.target) return;
    api.get<Profile>(`/api/datasets/${flow.dataset.id}/profile?target=${encodeURIComponent(flow.target)}${flow.task ? `&task=${flow.task}` : ""}`)
      .then((p) => {
        // critical issues are fixed by default; everything else is the user's call
        const fixes = p.checks.filter((c) => c.fix && c.severity === "critical").map((c) => c.fix!) as Fix[];
        update({ profile: p, fixes });
      })
      .catch((e) => setError((e as Error).message));
  }, [flow.dataset, flow.target, flow.task, prof, update]);

  const toggle = (fix: Fix) => {
    const on = flow.fixes.some((f) => sameFix(f, fix));
    update({ fixes: on ? flow.fixes.filter((f) => !sameFix(f, fix)) : [...flow.fixes, fix], arms: [] });
  };

  async function askReview() {
    setReviewing(true);
    setError(null);
    try {
      const r = await api.post<{ review: Review }>("/api/assistant/review",
        { dataset_id: flow.dataset!.id, target: flow.target, goal: flow.goal, task: flow.task });
      setReview(r.review);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setReviewing(false);
    }
  }

  if (!prof) return <><Head title="Checking your data" /><ErrorNote message={error} />{!error && <p className="muted">Looking for problems that would make a model look better than it is…</p>}</>;
  const tgt = prof.target!;
  const blocking = prof.checks.some((c) => c.severity === "critical" && !c.fix);
  const hasKey = aiReady(settings);
  const counts = { critical: 0, warning: 0, info: 0 };
  prof.checks.forEach((c) => counts[c.severity]++);

  return (
    <>
      <Head title={`Predicting “${tgt.name}”`}>
        {tgt.task === "binary" ? "Two possible outcomes." : tgt.task === "multiclass" ? `${tgt.n_classes} possible outcomes.`
          : "A number: the model will predict a value (regression)."}{" "}
        {counts.critical ? `${counts.critical} issue${counts.critical > 1 ? "s" : ""} to fix first, ` : "Nothing blocking, "}
        {counts.warning} to check and {counts.info} note{counts.info === 1 ? "" : "s"}.
      </Head>

      {tgt.numeric && (
        <div className="row" role="group" aria-label="Predict the target as">
          <span className="small muted">Predict “{tgt.name}” as</span>
          <div className="chips">
            {([["regression", "A number (regression)"], ["classification", "Categories (classification)"]] as const).map(([k, label]) => (
              <button key={k} className="chip" aria-pressed={(tgt.task === "regression") === (k === "regression")}
                onClick={() => (tgt.task === "regression") !== (k === "regression") && update({ task: k, profile: null, fixes: [], arms: [], draft: null })}>
                {label}{tgt.suggested_task === k ? " · suggested" : ""}</button>
            ))}
          </div>
        </div>
      )}

      {tgt.task === "regression" && tgt.stats && (
        <section className="panel stack">
          <h2>How the values are spread</h2>
          <Histogram counts={tgt.stats.histogram.counts} edges={tgt.stats.histogram.edges} label={`Distribution of “${tgt.name}”`} />
          <p className="small">Median {fmtNumber(tgt.stats.median)}; the middle half of rows lies between {fmtNumber(tgt.stats.q1)} and {fmtNumber(tgt.stats.q3)};
            {" "}from {fmtNumber(tgt.stats.min)} to {fmtNumber(tgt.stats.max)}. A model that always predicted the mean would be off by {fmtNumber(tgt.stats.std)} (RMSE), the yardstick for the scores you'll see.</p>
        </section>
      )}

      {tgt.task !== "regression" && (
        <section className="panel stack">
          <h2>How often each outcome occurs</h2>
          <BarList label="Rows per outcome" format={(v) => v.toLocaleString()}
            items={tgt.classes.slice(0, 12).map((c) => ({ name: c.value, value: c.count, note: `(${((100 * c.count) / prof.n_rows).toFixed(1)}%)` }))} />
        </section>
      )}

      <section className="stack">
        <h2>What we found</h2>
        {prof.checks.length === 0 && <p className="muted">No problems found in {prof.n_rows.toLocaleString()} rows.</p>}
        <ul className="checks">
          {prof.checks.map((c: Check, i) => (
            <li key={i} className="check">
              <SeverityBadge severity={c.severity} />
              <div className="stack" style={{ gap: 4 }}>
                <h3>{c.title}</h3>
                <p>{c.detail}</p>
              </div>
              {c.fix ? (
                <label className="toggle">
                  <input type="checkbox" checked={flow.fixes.some((f) => sameFix(f, c.fix!))} onChange={() => toggle(c.fix!)} />
                  <span className="small">{FIX_LABEL[c.fix.action]}</span>
                </label>
              ) : c.id === "text" && c.column ? (
                <div className="stack" style={{ gap: 4, alignItems: "flex-end" }}>
                  <Button onClick={() => setCategorise(c.column)}>{catFix(c.column) ? "Edit AI categories" : "Sort into categories with AI"}</Button>
                  {catFix(c.column) && (
                    <label className="toggle small">
                      <input type="checkbox" checked onChange={() => update({ fixes: flow.fixes.filter((f) => f !== catFix(c.column!)), arms: [] })} />
                      <span>AI categories added</span>
                    </label>
                  )}
                </div>
              ) : <span />}
            </li>
          ))}
        </ul>
      </section>

      {flow.also.length > 0 && (
        <section className="stack" aria-label="The other columns to predict">
          <h2>Also predicting {flow.also.map((t) => `“${t}”`).join(", ")}</h2>
          <p className="muted small">Each gets its own model; while one is predicted, the other columns to predict are left out of its inputs.
            The fixes you choose apply to every model.</p>
          {flow.also.map((t) => {
            const p = extra[extraKey(t)];
            if (!p) return <p key={t} className="muted small">Checking “{t}”…</p>;
            const shown = p.checks.filter((c) => c.severity !== "info" && !(c.fix?.action === "drop_column" && (c.fix.column === flow.target || flow.also.includes(c.fix.column))));
            return (
              <div key={t} className="stack" style={{ gap: 6 }}>
                <h3>“{t}”: {p.target?.task === "regression" ? "a number (regression)" : `${p.target?.n_classes} possible outcomes`},
                  {" "}{shown.length ? `${shown.length} thing${shown.length > 1 ? "s" : ""} to check` : "nothing else to check"}</h3>
                {shown.length > 0 && (
                  <ul className="checks">
                    {shown.map((c: Check, i) => (
                      <li key={i} className="check">
                        <SeverityBadge severity={c.severity} />
                        <div className="stack" style={{ gap: 4 }}><h3>{c.title}</h3><p>{c.detail}</p></div>
                        {c.fix ? (
                          <label className="toggle">
                            <input type="checkbox" checked={flow.fixes.some((f) => sameFix(f, c.fix!))} onChange={() => toggle(c.fix!)} />
                            <span className="small">{FIX_LABEL[c.fix.action]}</span>
                          </label>
                        ) : <span />}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            );
          })}
        </section>
      )}

      {flow.dataset && (
        <ClusterExplorer key={tgt.task} datasetId={flow.dataset.id} target={tgt.name} task={tgt.task === "regression" ? "regression" : "classification"}
          exclude={[...flow.also, ...flow.fixes.filter((f) => f.action === "drop_column" && f.column).map((f) => f.column!)]} />
      )}

      {categorise && flow.dataset && (
        <TextCategories datasetId={flow.dataset.id} column={categorise} settings={settings}
          onUse={(id) => useCategories(categorise, id)} onClose={() => setCategorise(null)} />
      )}

      <section className="panel stack">
        <div className="spread">
          <div>
            <h2>Second opinion</h2>
            <p className="muted">An AI model reads a summary of your table (column names, types and statistics; never rows unless you allow it in Settings) and points out risks the checks can't see, like columns recorded after the outcome.</p>
          </div>
          {hasKey ? <Button onClick={askReview} busy={reviewing}>{review ? "Ask again" : "Review my problem"}</Button>
            : <Button onClick={goSettings}>Connect an AI model</Button>}
        </div>
        {review && (
          <div className="stack">
            <p>{review.summary}</p>
            <p className="small"><strong>Suggested metric: {METRIC_NAMES[review.metric] ?? review.metric}.</strong> {review.metric_reason}</p>
            <ul className="checks">
              {review.risks.map((r, i) => {
                const fix = r.fix.action !== "none" && r.fix.column ? ({ action: r.fix.action, column: r.fix.column } as Fix) : null;
                return (
                  <li key={i} className="check">
                    <SeverityBadge severity={r.severity} />
                    <div className="stack" style={{ gap: 4 }}>
                      <h3>{r.title}</h3>
                      <p>{r.explanation}</p>
                      <p className="small muted">Evidence: {r.evidence}</p>
                    </div>
                    {fix ? (
                      <label className="toggle">
                        <input type="checkbox" checked={flow.fixes.some((f) => sameFix(f, fix))} onChange={() => toggle(fix)} />
                        <span className="small">{FIX_LABEL[fix.action]}</span>
                      </label>
                    ) : <span />}
                  </li>
                );
              })}
            </ul>
            {review.questions.length > 0 && (
              <div className="stack" style={{ gap: 6 }}>
                <h3>Worth answering before you trust the model</h3>
                <ul>{review.questions.map((q, i) => <li key={i}>{q}</li>)}</ul>
              </div>
            )}
          </div>
        )}
      </section>

      <ErrorNote message={error} />
      <div className="row">
        <Button kind="primary" onClick={next} disabled={blocking}>Choose a plan</Button>
        {flow.fixes.length > 0 && <span className="muted small">{flow.fixes.length} fix{flow.fixes.length > 1 ? "es" : ""} will be applied before training.</span>}
      </div>
    </>
  );
}
