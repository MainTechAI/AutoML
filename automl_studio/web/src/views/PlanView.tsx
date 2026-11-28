import { useEffect, useState } from "react";
import type { Flow } from "../App";
import { api } from "../api";
import { Button, ErrorNote, fmtSeconds, Head, METRIC_NAMES } from "../components/ui";
import type { Fix, Plan, Settings } from "../types";

interface AiPlan {
  plan: Plan;
  rationale: string;
  risks: string[];
  fixes: Fix[];
  notes: string[];
}

const IMBALANCE: Record<string, string> = {
  "": "No adjustment",
  class_weight: "Weight rare outcomes higher",
  threshold: "Tune the decision threshold",
  oversample: "Repeat rare rows in training",
  undersample: "Drop common rows in training",
  smote: "Synthesise rare rows (SMOTE)",
};
const BUDGETS = [30, 60, 120, 300, 600, 900, 1800, 3600];

export default function PlanView({ flow, update, settings, goSettings, started }: {
  flow: Flow; update: (p: Partial<Flow>) => void; settings: Settings | null; goSettings: () => void;
  started: (runId: string) => void;
}) {
  const [presets, setPresets] = useState<Plan[]>([]);
  const [models, setModels] = useState<{ name: string; title: string }[]>([]);
  const [plan, setPlan] = useState<Plan | null>(flow.arms[0] ?? null);
  const [ai, setAi] = useState<AiPlan | null>(null);
  const [compare, setCompare] = useState(false);
  const [busy, setBusy] = useState<"ai" | "run" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const hasKey = settings && (settings.keys[settings.provider] || settings.provider === "ollama");

  useEffect(() => {
    if (!flow.dataset || !flow.target) return;
    api.get<Plan[]>(`/api/presets?dataset_id=${flow.dataset.id}&target=${encodeURIComponent(flow.target)}`)
      .then((ps) => { setPresets(ps); setPlan((p) => p ?? ps.find((x) => x.recommended) ?? ps[0]); })
      .catch((e) => setError((e as Error).message));
    api.get<{ models: { name: string; title: string }[] }>("/api/health").then((h) => setModels(h.models)).catch(() => undefined);
  }, [flow.dataset, flow.target]);

  async function askPlan() {
    setBusy("ai");
    setError(null);
    try {
      const r = await api.post<AiPlan>("/api/assistant/plan", { dataset_id: flow.dataset!.id, target: flow.target, goal: flow.goal });
      setAi(r);
      setPlan({ ...r.plan, id: "ai" });
      setCompare(true);
      const extra = r.fixes.filter((f) => !flow.fixes.some((g) => g.action === f.action && g.column === f.column));
      if (extra.length) update({ fixes: [...flow.fixes, ...extra] });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }

  async function start() {
    if (!plan) return;
    setBusy("run");
    setError(null);
    const baseline = presets.find((p) => p.recommended) ?? presets[0];
    const arms = compare && baseline && plan.id !== baseline.id
      ? [{ ...plan }, { ...baseline, time_budget: plan.time_budget, title: `${baseline.title} (preset)` }]
      : [plan];
    try {
      const r = await api.post<{ id: string; notes: string[] }>("/api/runs",
        { dataset_id: flow.dataset!.id, target: flow.target, fixes: flow.fixes, arms });
      update({ arms, runId: r.id });
      started(r.id);
    } catch (e) {
      setError((e as Error).message);
      setBusy(null);
    }
  }

  const set = (patch: Partial<Plan>) => setPlan((p) => (p ? { ...p, ...patch, id: p.id === "ai" ? "ai" : "custom" } : p));
  const selectedModels = plan?.models ?? models.map((m) => m.name);
  const total = plan ? plan.time_budget * (compare ? 2 : 1) : 0;

  return (
    <>
      <Head title="How should the search run?">
        The studio tries many models and settings, checks each one on data it hasn't trained on, and combines the best.
        Pick how long it may search and any limits the final model must meet.
      </Head>

      <div className="plans" role="group" aria-label="Plans">
        {presets.map((p) => (
          <button key={p.id} className="plan" aria-pressed={plan?.id === p.id} onClick={() => setPlan({ ...p })}>
            <span className="dot" aria-hidden="true" />
            <span className="stack" style={{ gap: 2 }}>
              <strong>{p.title}{p.recommended && <span className="badge" style={{ marginLeft: 8 }}>Suggested for this table</span>}</strong>
              <span className="muted small">{p.summary}</span>
            </span>
            <span className="when">{fmtSeconds(p.time_budget)}</span>
          </button>
        ))}
        {ai && (
          <button className="plan" aria-pressed={plan?.id === "ai"} onClick={() => setPlan({ ...ai.plan, id: "ai" })}>
            <span className="dot" aria-hidden="true" />
            <span className="stack" style={{ gap: 2 }}>
              <strong>{ai.plan.title}<span className="badge" style={{ marginLeft: 8 }}>AI proposal</span></strong>
              <span className="muted small">{ai.rationale}</span>
            </span>
            <span className="when">{fmtSeconds(ai.plan.time_budget)}</span>
          </button>
        )}
      </div>

      <section className="panel stack">
        <div className="spread">
          <div>
            <h2>Let the AI propose a plan</h2>
            <p className="muted">It picks model families, a search time, the metric and a few starting settings for this data. Its plan is checked before use, and you can run it side by side with the suggested preset to see whether it really helps.</p>
          </div>
          {hasKey ? <Button onClick={askPlan} busy={busy === "ai"}>Propose a plan</Button> : <Button onClick={goSettings}>Connect an AI model</Button>}
        </div>
        {ai && ai.notes.length > 0 && (
          <div className="notice info small"><span>Adjusted from the AI's answer: {ai.notes.join("; ")}.</span></div>
        )}
        {ai && ai.risks.length > 0 && <p className="small muted">Risks it flagged: {ai.risks.join(" ")}</p>}
      </section>

      {plan && (
        <section className="panel stack">
          <h2>Settings for “{plan.title}”</h2>
          <div className="grid2">
            <label className="field">
              Search time: <strong className="num">{fmtSeconds(plan.time_budget)}</strong>
              <input type="range" min={0} max={BUDGETS.length - 1} step={1}
                value={Math.max(0, BUDGETS.findIndex((b) => b >= plan.time_budget))}
                onChange={(e) => set({ time_budget: BUDGETS[+e.target.value] })} />
            </label>
            <label className="field">
              Judge models by
              <select className="input" value={plan.metric} onChange={(e) => set({ metric: e.target.value })}>
                {Object.entries(METRIC_NAMES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
            </label>
            <label className="field">
              Rare outcomes
              <select className="input" value={plan.imbalance ?? ""} onChange={(e) => set({ imbalance: e.target.value || null })}>
                {Object.entries(IMBALANCE).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
            </label>
            <label className="field">
                Max model size (MB)
                <input className="input" type="number" min={0} step={0.5} placeholder="No limit"
                  value={plan.max_model_bytes ? plan.max_model_bytes / 1e6 : ""}
                  onChange={(e) => set({ max_model_bytes: e.target.value ? Math.round(+e.target.value * 1e6) : null })} />
              </label>
              <label className="field">
                Max time per prediction (ms)
                <input className="input" type="number" min={0} step={1} placeholder="No limit"
                  value={plan.max_predict_ms ?? ""} onChange={(e) => set({ max_predict_ms: e.target.value ? +e.target.value : null })} />
              </label>
          </div>
          <div className="stack" style={{ gap: 8 }}>
            <span className="small muted">Model families to try</span>
            <div className="chips">
              {models.map((m) => {
                const on = selectedModels.includes(m.name);
                return (
                  <button key={m.name} className="chip" aria-pressed={on}
                    onClick={() => {
                      const next = on ? selectedModels.filter((x) => x !== m.name) : [...selectedModels, m.name];
                      set({ models: next.length === models.length ? null : next.length ? next : selectedModels });
                    }}>{m.title}</button>
                );
              })}
            </div>
          </div>
          {plan.warm_start.length > 0 && (
            <p className="small muted">Starts with {plan.warm_start.length} suggested setting{plan.warm_start.length > 1 ? "s" : ""}: {plan.warm_start.map((w) => `${w.model} ${JSON.stringify(w.params)}`).join(", ")}</p>
          )}
          <label className="toggle">
            <input type="checkbox" checked={compare} onChange={(e) => setCompare(e.target.checked)}
              disabled={!presets.length || plan.id === (presets.find((p) => p.recommended) ?? presets[0])?.id} />
            <span>
              Also run the suggested preset with the same time and compare the two on the same test rows
              <span className="small muted" style={{ display: "block" }}>Shows whether a change helps beyond chance (paired test, 95% level).</span>
            </span>
          </label>
        </section>
      )}

      <ErrorNote message={error} />
      <div className="row">
        <Button kind="primary" onClick={start} busy={busy === "run"} disabled={!plan}>Start the search</Button>
        {plan && <span className="muted small">Takes about {fmtSeconds(total * 1.1 + 15)}. 20% of rows are kept aside to test the final model.</span>}
      </div>
    </>
  );
}
