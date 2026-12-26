import { useCallback, useEffect, useState } from "react";
import { api, checkConnection, disconnect, HOSTED, memory, mode } from "./api";
import Backdrop from "./components/Backdrop";
import { aiReady, LOWER_IS_BETTER } from "./components/ui";
import { UpdateBar, useUpdate } from "./components/Updates";
import type { DatasetMeta, Fix, Plan, Profile, Settings, Task, TrialEvent } from "./types";
import DataView from "./views/DataView";
import CheckView from "./views/CheckView";
import PlanView from "./views/PlanView";
import RunView from "./views/RunView";
import ResultsView from "./views/ResultsView";
import ResearchView from "./views/ResearchView";
import GuideView from "./views/GuideView";
import FeedbackView from "./views/FeedbackView";
import SettingsView from "./views/SettingsView";
import ConnectView from "./views/ConnectView";

export type View = "data" | "check" | "plan" | "run" | "results" | "guide" | "research" | "feedback" | "settings";

export interface Flow {
  dataset: DatasetMeta | null;
  target: string | null;
  /** More columns to predict: one model each, run one after another; the other targets are never inputs. */
  also: string[];
  /** How a numeric target is predicted, when the user overrides the detected choice. */
  task: Task | null;
  profile: Profile | null;
  fixes: Fix[];
  goal: string;
  arms: Plan[];
  /** The plan being edited on the Plan step, kept while the user visits the guide or settings. */
  draft: Plan | null;
  runId: string | null;
  /** Set by Research: run the comparison as an experiment (repeated cross-validation). */
  protocol: { repeats: number; folds: number; metric?: string } | null;
}

const STEPS: { id: View; label: string }[] = [
  { id: "data", label: "Data" },
  { id: "check", label: "Check" },
  { id: "plan", label: "Plan" },
  { id: "run", label: "Run" },
  { id: "results", label: "Results" },
];

/** The hosted build first asks for a connection to the studio on this computer (or the demo). */
export default function App() {
  const [ready, setReady] = useState(mode() !== "none");
  // The hosted page may open with a connection from the link or from this tab's earlier visit. The studio behind it
  // may be gone (closed, or restarted with a new key), so ask it before showing an app that cannot load anything.
  const [checking, setChecking] = useState(__HOSTED__ && mode() === "hosted");
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => {
    if (!checking) return;
    let live = true;
    void checkConnection().then((err) => {
      if (!live) return;
      if (err) {
        disconnect();
        history.replaceState(null, "", location.pathname);
        setProblem(err);
        setReady(false);
      }
      setChecking(false);
    });
    return () => { live = false; };
  }, []);  // eslint-disable-line react-hooks/exhaustive-deps
  if (checking) {
    return (
      <>
        <Backdrop trials={[]} better="higher" />
        <main className="stage glass connect-stage" id="main" aria-busy="true">
          <p className="muted">Connecting to AutoML Studio on this computer…</p>
        </main>
      </>
    );
  }
  if (!ready) {
    return (
      <>
        <Backdrop trials={[]} better="higher" />
        <main className="stage glass connect-stage" id="main">
          <ConnectView problem={problem} connected={async () => {
            setProblem(null);
            if (__HOSTED__ && mode() === "demo") {
              const { DEMO_START } = await import("./demo");
              history.replaceState(null, "", `#view=data&ds=${DEMO_START.ds}&target=${encodeURIComponent(DEMO_START.target)}`);
            }
            setReady(true);
          }} />
        </main>
      </>
    );
  }
  return <Studio leave={() => { disconnect(); history.replaceState(null, "", location.pathname); setReady(false); }} />;
}

const VIEWS: readonly string[] = ["data", "check", "plan", "run", "results", "research", "settings", "guide", "feedback"];

function Studio({ leave }: { leave: () => void }) {
  const [view, setView] = useState<View>("data");
  const [flow, setFlow] = useState<Flow>({ dataset: null, target: null, also: [], task: null, profile: null, fixes: [], goal: "", arms: [], draft: null, runId: null, protocol: null });
  const [trials, setTrials] = useState<TrialEvent[]>([]);
  const [settings, setSettings] = useState<Settings | null>(null);
  const [guideArticle, setGuideArticle] = useState<string | null>(null);  // a Guide article another view opened
  const [settingsSection, setSettingsSection] = useState<string | null>(null);  // a part of Settings another view opened
  const appUpdate = useUpdate();
  const goSettings = useCallback((section: string | null = null) => { setSettingsSection(section); setView("settings"); }, []);
  const update = useCallback((patch: Partial<Flow>) => setFlow((f) => ({ ...f, ...patch })), []);

  useEffect(() => {
    api.get<Settings>("/api/settings").then(setSettings).catch(() => undefined);
    const theme = memory.get("theme");
    if (theme) document.documentElement.dataset.theme = theme;
    const glass = memory.get("glass");
    if (glass) document.documentElement.dataset.glass = glass;
    // Restore from the link (#view=…&ds=…&target=…&run=…), else reopen the last dataset and target.
    const link = new URLSearchParams(location.hash.slice(1));
    // Ids become part of API paths, and a link can come from anywhere: "../" in one would call another address.
    const id = (v: string | null) => (v && /^[A-Za-z0-9_-]{1,80}$/.test(v) ? v : null);
    const ds = id(link.get("ds")) ?? id(memory.get("dataset"));
    const run = id(link.get("run"));
    if (run) update({ runId: run });
    if (ds)
      api.get<DatasetMeta>(`/api/datasets/${ds}`).then((meta) => {
        const target = link.get("target") ?? memory.get("target");
        update({ dataset: meta, target: target && meta.columns.includes(target) ? target : null });
        const v = link.get("view");
        if (v && VIEWS.includes(v) && (run || (v !== "run" && v !== "results"))) setView(v as View);
      }).catch(() => memory.set("dataset", null));
    else if (run && (link.get("view") === "results" || link.get("view") === "run")) setView(link.get("view") as View);
    else if (["research", "settings", "guide", "feedback"].includes(link.get("view") ?? "")) setView(link.get("view") as View);
  }, [update]);

  useEffect(() => {
    // The Guide adds a history entry for each jump inside an article (Markdown.tsx), with the Guide's address. After
    // leaving the Guide, the browser's Back reaches such an entry: show the Guide again, as its address says.
    const onPop = () => { if (new URLSearchParams(location.hash.slice(1)).get("view") === "guide") setView("guide"); };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  useEffect(() => {
    const link = new URLSearchParams({ view });
    if (flow.dataset) link.set("ds", flow.dataset.id);
    if (flow.target) link.set("target", flow.target);
    if (flow.runId) link.set("run", flow.runId);
    history.replaceState(null, "", `#${link}`);
  }, [view, flow.dataset, flow.target, flow.runId]);

  const done: Record<View, boolean> = {
    data: !!(flow.dataset && flow.target),
    check: !!(flow.profile || flow.runId),  // a run opened from a link has passed both
    plan: flow.arms.length > 0 || !!flow.runId,
    run: !!flow.runId,
    results: false,
    guide: false,
    feedback: false,
    research: false,
    settings: false,
  };
  const enabled: Record<View, boolean> = {
    data: true,
    check: done.data,
    plan: done.data,
    run: !!flow.runId,
    results: !!flow.runId,
    guide: true,
    feedback: true,
    research: true,
    settings: true,
  };
  const metric = flow.arms[0]?.metric ?? "roc_auc";

  return (
    <>
      <Backdrop trials={trials} better={LOWER_IS_BETTER.has(metric) ? "lower" : "higher"} />
      <div className="shell">
        <nav className="rail glass" aria-label="Steps">
          <div className="brand">
            <svg width="28" height="28" viewBox="0 0 64 64" aria-hidden="true">{/* the Constellation logo (docs/images/logo.svg) */}
              <defs><linearGradient id="brand-g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#15909a" /><stop offset="1" stopColor="#0b5a63" /></linearGradient></defs>
              <rect x="2" y="2" width="60" height="60" rx="15" fill="url(#brand-g)" />
              <g fill="none" stroke="#e8f6f7" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" opacity="0.55">
                <polyline points="15,44 25,24 36,36 48,16" /><polyline points="25,24 19,15" /><polyline points="36,36 47,45" />
              </g>
              <circle cx="15" cy="44" r="4" fill="#e8f6f7" /><circle cx="25" cy="24" r="4.5" fill="#e8f6f7" />
              <circle cx="19" cy="15" r="3" fill="#e8f6f7" opacity="0.8" /><circle cx="36" cy="36" r="4" fill="#e8f6f7" />
              <circle cx="47" cy="45" r="3" fill="#e8f6f7" opacity="0.8" /><circle cx="48" cy="16" r="6.5" fill="#7cf2c9" />
            </svg>
            AutoML Studio
          </div>
          <ol className="navlist steps">
            {STEPS.map((s, i) => (
              <li key={s.id}>
                <button className="nav" aria-current={view === s.id ? "page" : undefined} data-done={done[s.id]}
                  disabled={!enabled[s.id]} onClick={() => setView(s.id)}>
                  <span className="step" aria-hidden="true">{done[s.id] ? "✓" : i + 1}</span>
                  <span className="label">{s.label}</span>
                </button>
              </li>
            ))}
          </ol>
          <div className="sep" />
          <ul className="navlist">
            <li>
              <button className="nav" aria-current={view === "guide" ? "page" : undefined} onClick={() => { setGuideArticle(null); setView("guide"); }}>
                <span className="ico" aria-hidden="true">
                  <svg width="18" height="18" viewBox="0 0 20 20"><path d="M3.5 4.5c2-.8 4.2-.8 6.5.6 2.3-1.4 4.5-1.4 6.5-.6v11c-2-.8-4.2-.8-6.5.6-2.3-1.4-4.5-1.4-6.5-.6z" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" /><path d="M10 5.1v11" stroke="currentColor" strokeWidth="1.6" /></svg>
                </span>
                <span className="label">Guide</span>
              </button>
            </li>
            <li>
              <button className="nav" aria-current={view === "research" ? "page" : undefined} onClick={() => setView("research")}>
                <span className="ico" aria-hidden="true">
                  <svg width="18" height="18" viewBox="0 0 20 20"><circle cx="8.5" cy="8.5" r="5.5" fill="none" stroke="currentColor" strokeWidth="1.8" /><path d="m13 13 4.5 4.5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" /></svg>
                </span>
                <span className="label">Research</span>
              </button>
            </li>
            <li>
              <button className="nav" aria-current={view === "feedback" ? "page" : undefined} onClick={() => setView("feedback")}>
                <span className="ico" aria-hidden="true">
                  <svg width="18" height="18" viewBox="0 0 20 20"><path d="M3.5 4.5h13v8.5h-7l-4 3v-3h-2z" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" /></svg>
                </span>
                <span className="label">Feedback</span>
              </button>
            </li>
            <li>
              <button className="nav" aria-current={view === "settings" ? "page" : undefined} onClick={() => goSettings()}>
                <span className="ico" aria-hidden="true">
                  <svg width="18" height="18" viewBox="0 0 20 20"><path d="M3 6h9M15 6h2M3 14h2M8 14h9" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" /><circle cx="13.5" cy="6" r="1.8" fill="none" stroke="currentColor" strokeWidth="1.6" /><circle cx="6.5" cy="14" r="1.8" fill="none" stroke="currentColor" strokeWidth="1.6" /></svg>
                </span>
                <span className="label">Settings</span>
              </button>
            </li>
          </ul>
          <p className="foot">
            {settings && (
              <span className="ai-chip" data-ready={aiReady(settings)}>
                {`AI: ${settings.providers.find((p) => p.name === settings.provider)?.title ?? "off"}${aiReady(settings) ? "" : " (no key)"}`}
              </span>
            )}
          </p>
        </nav>
        <main className="stage glass" id="main">
          {HOSTED && (
            <div className={`notice ${mode() === "demo" ? "info" : ""} hosted-bar small`}>
              <span>{mode() === "demo"
                ? "Demo: a real run, recorded on a synthetic table of made-up customers. Uploads, model downloads and AI features need AutoML Studio on your computer."
                : `Connected to AutoML Studio on this computer. Your data stays there.`}</span>
              <button className="btn quiet" onClick={leave}>{mode() === "demo" ? "Connect my own" : "Disconnect"}</button>
            </div>
          )}
          <UpdateBar update={appUpdate} goSettings={() => goSettings("updates")} />
          {view === "data" && <DataView flow={flow} update={update} next={() => setView("check")} />}
          {view === "check" && <CheckView flow={flow} update={update} settings={settings} goSettings={() => goSettings()} next={() => setView("plan")} />}
          {view === "plan" && <PlanView flow={flow} update={update} settings={settings} goSettings={() => goSettings()}
            goRuntime={() => goSettings("runtime")} goGuide={() => setView("guide")}
            started={(runId) => { update({ runId }); setTrials([]); setView("run"); }} />}
          {view === "run" && flow.runId && <RunView key={flow.runId} runId={flow.runId} onTrials={setTrials}
            finished={(firstOfGroup) => { if (firstOfGroup) update({ runId: firstOfGroup }); setView("results"); }}
            next={(runId) => { update({ runId }); setTrials([]); }}
            restarted={(runId) => { update({ runId }); setTrials([]); }} again={() => setView("plan")} />}
          {view === "results" && flow.runId && <ResultsView key={flow.runId} runId={flow.runId} again={() => setView("plan")}
            openRun={(runId) => update({ runId })}
            openGuide={(article) => { setGuideArticle(article); setView("guide"); document.getElementById("main")?.scrollTo(0, 0); window.scrollTo(0, 0); }}
            trainWinner={(plan) => { update({ arms: [{ ...plan, id: "custom" }], protocol: null }); setView("plan"); }} />}
          {view === "research" && <ResearchView flow={flow} settings={settings} goSettings={() => goSettings()}
            setUp={(protocol) => { update({ protocol }); setView(flow.dataset && flow.target ? "plan" : "data"); }} />}
          {view === "guide" && <GuideView article={guideArticle} task={flow.profile?.target ? (flow.profile.target.task === "regression" ? "regression" : "classification") : null} />}
          {view === "feedback" && <FeedbackView settings={settings} goSettings={() => goSettings()} />}
          {view === "settings" && <SettingsView settings={settings} onChange={setSettings} update={appUpdate} section={settingsSection} />}
        </main>
      </div>
    </>
  );
}
