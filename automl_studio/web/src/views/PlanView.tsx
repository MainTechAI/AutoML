import { useEffect, useRef, useState } from "react";
import type { Flow } from "../App";
import { api } from "../api";
import { aiReady, Button, CLASSIFICATION_METRICS, Command, ErrorNote, fmtSeconds, Head, METRIC_NAMES, REGRESSION_METRICS } from "../components/ui";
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
const TEXT_METHODS: Record<string, string> = {
  tfidf: "Word and spelling patterns (fast)",
  embedding: "Meaning, with a local language model",
  none: "Leave the text out",
};
const EMBEDDERS: Record<string, string> = {
  fast: "Fast: static multilingual vectors (0.5 GB download)",
  balanced: "Balanced: multilingual MiniLM (0.2 GB)",
  best: "Best: Qwen3 embedding, multilingual (1.1 GB)",
};

export default function PlanView({ flow, update, settings, goSettings, goRuntime, goGuide, started }: {
  flow: Flow; update: (p: Partial<Flow>) => void; settings: Settings | null; goSettings: () => void; goGuide: () => void;
  /** Open Settings at the Runtime section, where PyTorch is downloaded. */
  goRuntime: () => void;
  started: (runId: string) => void;
}) {
  const [presets, setPresets] = useState<Plan[]>([]);
  const [catalog, setCatalog] = useState<Record<"classification" | "regression", { name: string; title: string; default?: boolean; available?: boolean; needs?: string }[]>>({ classification: [], regression: [] });
  const [plan, setPlan] = useState<Plan | null>(flow.arms[0] ?? flow.draft ?? null);
  useEffect(() => { if (plan) update({ draft: plan }); }, [plan, update]);  // survives a visit to the guide or settings
  const [ai, setAi] = useState<AiPlan | null>(null);
  const [compare, setCompare] = useState(!!flow.protocol);
  const [against, setAgainst] = useState<string | null>(null);
  const [rigorous, setRigorous] = useState(!!flow.protocol);
  const [repeats, setRepeats] = useState(flow.protocol?.repeats ?? 3);
  const [folds, setFolds] = useState(flow.protocol?.folds ?? 5);
  const [busy, setBusy] = useState<"ai" | "run" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [desktopApp, setDesktopApp] = useState(false);  // the packaged app has no pip: PyTorch comes from Settings
  const hasKey = aiReady(settings);

  useEffect(() => {
    if (!flow.dataset || !flow.target) return;
    api.get<Plan[]>(`/api/presets?dataset_id=${flow.dataset.id}&target=${encodeURIComponent(flow.target)}${flow.task ? `&task=${flow.task}` : ""}`)
      .then((ps) => {
        setPresets(ps);
        setPlan((p) => {
          const chosen = p ?? ps.find((x) => x.recommended) ?? ps[0];
          return flow.protocol?.metric ? { ...chosen, metric: flow.protocol.metric } : chosen;
        });
      })
      .catch((e) => setError((e as Error).message));
    api.get<{ models: { name: string; title: string }[]; regression_models?: { name: string; title: string }[]; desktop_app?: boolean }>("/api/health")
      .then((h) => { setCatalog({ classification: h.models, regression: h.regression_models ?? [] }); setDesktopApp(!!h.desktop_app); }).catch(() => undefined);
  }, [flow.dataset, flow.target, flow.task]);

  async function askPlan() {
    setBusy("ai");
    setError(null);
    try {
      const r = await api.post<AiPlan>("/api/assistant/plan", { dataset_id: flow.dataset!.id, target: flow.target, goal: flow.goal, task: flow.task });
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
    const comparing = compare && !flow.also.length;  // comparisons and experiments are for one target
    const arms = comparing && baseline
      ? [{ ...plan }, { ...baseline, time_budget: plan.time_budget, metric: plan.metric, title: `${baseline.title} (preset)` }]
      : [plan];
    const protocol = comparing && rigorous ? { scheme: "repeated_cv", repeats, folds } : null;
    try {
      const r = await api.post<{ id: string; notes: string[] }>("/api/runs",
        { dataset_id: flow.dataset!.id, target: flow.target, also: flow.also, fixes: flow.fixes, arms, protocol, task: flow.task });
      update({ arms, runId: r.id });
      started(r.id);
    } catch (e) {
      setError((e as Error).message);
      setBusy(null);
    }
  }

  const regression = (plan?.task ?? presets[0]?.task) === "regression";
  const models = catalog[regression ? "regression" : "classification"];
  const set = (patch: Partial<Plan>) => setPlan((p) => (p ? { ...p, ...patch, id: p.id === "ai" ? "ai" : "custom" } : p));
  const defaults = models.filter((m) => m.default !== false && m.available !== false).map((m) => m.name);
  const selectedModels = plan?.models ?? defaults;  // null: the default (benchmarked) families
  const textColumns = (flow.profile?.columns ?? []).filter((c) => c.kind === "text" && c.name !== flow.target).map((c) => c.name);
  const hasCategories = flow.fixes.some((f) => f.action === "text_categories");
  const text = plan?.text ?? { method: "tfidf", embedder: "balanced", categories: true };
  const setText = (patch: Partial<typeof text>) => set({ text: { ...text, ...patch } });
  const others = presets.filter((p) => p.id !== plan?.id);
  const baseline = others.find((p) => p.id === against) ?? others.find((p) => p.recommended) ?? others[0];
  // A plan may come with a longer search than the slider's last stop (the server allows up to a day): it gets a stop
  // of its own, which stays while the slider is moved, so the long search is kept and can be chosen again.
  const longest = useRef(0);
  if (plan && plan.time_budget > BUDGETS[BUDGETS.length - 1]) longest.current = plan.time_budget;
  const budgets = longest.current ? [...BUDGETS, longest.current] : BUDGETS;
  const fits = compare ? 2 * (rigorous ? repeats * folds : 1) : 1;
  const total = plan ? plan.time_budget * fits : 0;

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
              <input type="range" min={0} max={budgets.length - 1} step={1}
                value={Math.max(0, budgets.findIndex((b) => b >= plan.time_budget))}
                style={{ "--pct": `${(100 * Math.max(0, budgets.findIndex((b) => b >= plan.time_budget))) / (budgets.length - 1)}%` } as React.CSSProperties}
                onChange={(e) => set({ time_budget: budgets[+e.target.value] })} />
            </label>
            <label className="field">
              Judge models by
              <select className="input" value={plan.metric} onChange={(e) => set({ metric: e.target.value })}>
                {(regression ? REGRESSION_METRICS : CLASSIFICATION_METRICS).map((k) => <option key={k} value={k}>{METRIC_NAMES[k]}</option>)}
              </select>
              {regression && <span className="small muted">{plan.metric === "mae" ? "Typical size of an error, in the target's units; every error counts the same."
                : plan.metric === "r2" ? "Share of the variation the model explains: 1 is perfect, 0 is no better than always predicting the mean."
                : "Typical size of an error, in the target's units; large errors count more."}</span>}
            </label>
            {!regression && (
              <label className="field">
                Rare outcomes
                <select className="input" value={plan.imbalance ?? ""} onChange={(e) => set({ imbalance: e.target.value || null })}>
                  {Object.entries(IMBALANCE).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                </select>
              </label>
            )}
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
          {textColumns.length > 0 && (
            <div className="grid2">
              <label className="field">
                Free text ({textColumns.map((c) => `“${c}”`).join(", ")})
                <select className="input" value={text.method} onChange={(e) => setText({ method: e.target.value as typeof text.method })}>
                  {Object.entries(TEXT_METHODS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                </select>
              </label>
              {text.method === "embedding" && (
                <label className="field">
                  Language model (runs on this computer)
                  <select className="input" value={text.embedder} onChange={(e) => setText({ embedder: e.target.value })}>
                    {Object.entries(EMBEDDERS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                  </select>
                </label>
              )}
              {hasCategories && (
                <label className="toggle">
                  <input type="checkbox" checked={text.categories} onChange={(e) => setText({ categories: e.target.checked })} />
                  <span>Use the AI categories you reviewed
                    <span className="small muted" style={{ display: "block" }}>Compare plans with and without them to see whether they help.</span></span>
                </label>
              )}
            </div>
          )}
          <div className="stack" style={{ gap: 8 }}>
            <span className="small muted">Model families to try · <button className="linkish" onClick={goGuide}>What are they? Open the model guide</button></span>
            {[models.filter((m) => m.default !== false), models.filter((m) => m.default === false)].map((group, gi) => group.length > 0 && (
              <div key={gi} className="stack" style={{ gap: 6 }}>
                {gi === 1 && <span className="small muted">More families: off by default and not part of the benchmark. Useful to compare classic models, neural networks, or for small tables.
                  {group.some((m) => m.available === false) && <> The PyTorch networks (MLP, ResNet, FT-Transformer, LSTM, GRU, 1-D CNN) need PyTorch: <button className="linkish" onClick={goRuntime}>download it in Settings</button>{!desktopApp && <>, or run <Command text={'pip install "automl-studio[torch]"'} /></>}. A GPU is used automatically when present.</>}</span>}
                <div className="chips">
                  {group.map((m) => {
                    const on = selectedModels.includes(m.name);
                    return (
                      <button key={m.name} className="chip" aria-pressed={on} disabled={m.available === false && !on}
                        title={m.available === false ? m.needs : undefined}
                        onClick={() => {
                          const next = on ? selectedModels.filter((x) => x !== m.name) : [...selectedModels, m.name];
                          const isDefault = next.length === defaults.length && next.every((x) => defaults.includes(x));
                          set({ models: isDefault ? null : next.length ? next : selectedModels });
                        }}>{m.title}</button>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
          {plan.warm_start.length > 0 && (
            <p className="small muted">Starts with {plan.warm_start.length} suggested setting{plan.warm_start.length > 1 ? "s" : ""}: {plan.warm_start.map((w) => `${w.model} ${JSON.stringify(w.params)}`).join(", ")}</p>
          )}
          <label className="toggle">
            <input type="checkbox" checked={compare && !flow.also.length} onChange={(e) => setCompare(e.target.checked)} disabled={!others.length || flow.also.length > 0} />
            <span>
              Compare with another plan using the same time
              <span className="small muted" style={{ display: "block" }}>Shows whether a change helps beyond chance.</span>
            </span>
          </label>
          {compare && (
            <div className="stack" style={{ paddingLeft: 30 }}>
              <label className="field" style={{ maxWidth: 320 }}>
                Compare with
                <select className="input" value={baseline?.id ?? ""} onChange={(e) => setAgainst(e.target.value)}>
                  {others.map((p) => <option key={p.id} value={p.id}>{p.title}</option>)}
                </select>
              </label>
              <div className="stack" role="radiogroup" aria-label="How to compare" style={{ gap: 8 }}>
                <label className="toggle">
                  <input type="radio" name="method" checked={!rigorous} onChange={() => setRigorous(false)} />
                  <span>Quick: one held-out test set
                    <span className="small muted" style={{ display: "block" }}>Both plans are scored on the same 20% of rows (paired bootstrap). You also get a model to download.</span></span>
                </label>
                <label className="toggle">
                  <input type="radio" name="method" checked={rigorous} onChange={() => setRigorous(true)} />
                  <span>Experiment: repeated cross-validation
                    <span className="small muted" style={{ display: "block" }}>Every plan is searched and tested on {repeats} × {folds} different splits, then compared with the corrected resampled t-test. Slower, but a much more reliable verdict. No model is saved; train the winner afterwards.</span></span>
                </label>
                {rigorous && (
                  <div className="row">
                    <label className="field">Repeats
                      <select className="input" value={repeats} onChange={(e) => setRepeats(+e.target.value)}>
                        {[1, 2, 3, 5, 10].map((n) => <option key={n} value={n}>{n}</option>)}
                      </select>
                    </label>
                    <label className="field">Folds
                      <select className="input" value={folds} onChange={(e) => setFolds(+e.target.value)}>
                        {[2, 3, 5, 10].map((n) => <option key={n} value={n}>{n}</option>)}
                      </select>
                    </label>
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      )}

      <ErrorNote message={error} />
      <div className="row">
        <Button kind="primary" onClick={start} busy={busy === "run"} disabled={!plan}>Start the search</Button>
        {plan && <span className="muted small">Takes about {fmtSeconds(total * 1.1 + 15)}{fits > 2 ? ` (${fits} searches of ${fmtSeconds(plan.time_budget)})` : ""}.
          {compare && rigorous ? " Each plan is tested on every split. The 20% of rows a single run tests on are left out, for the model you train with the winner." : " 20% of rows are kept aside to test the final model."}</span>}
      </div>
    </>
  );
}
