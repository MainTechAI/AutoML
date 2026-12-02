import { useEffect, useRef, useState } from "react";
import { api, events, mode } from "../api";
import { TrialChart } from "../components/charts";
import { Button, ErrorNote, fmtMetric, fmtSeconds, Head, LOWER_IS_BETTER, METRIC_NAMES } from "../components/ui";
import type { RunInfo, TrialEvent } from "../types";

export default function RunView({ runId, onTrials, finished, next, restarted, again }: {
  runId: string; onTrials: (t: TrialEvent[]) => void;
  /** All done; for a group of runs (several targets), the first one's id, whose results open first. */
  finished: (firstOfGroup?: string) => void;
  /** A group: the next target's run, once this one is done. */
  next: (runId: string) => void;
  restarted: (runId: string) => void; again: () => void;
}) {
  const [info, setInfo] = useState<RunInfo | null>(null);
  const [trials, setTrials] = useState<TrialEvent[]>([]);
  const [arm, setArm] = useState(0);
  const [split, setSplit] = useState<{ i: number; n: number } | null>(null);
  const [log, setLog] = useState<string[]>([]);
  const [state, setState] = useState<string>("queued");
  const [error, setError] = useState<string | null>(null);
  const [now, setNow] = useState(Date.now() / 1000);
  const armStart = useRef<number>(Date.now() / 1000);
  // Paused time does not count: the run's clock stands still while it is paused (runner.run_clock).
  const pausedTotal = useRef(0);          // seconds paused so far in this run
  const pausedAtArmStart = useRef(0);     // pausedTotal when the current plan started
  const [pausedSince, setPausedSince] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const cb = useRef({ onTrials, finished, next });
  cb.current = { onTrials, finished, next };

  useEffect(() => {
    let live = true;
    let streamed = false;  // once the stream has spoken, it is ahead of the state in the run's details
    const load = () => api.get<RunInfo>(`/api/runs/${runId}`).then((r) => { if (live) setInfo(r); return r; });
    const loaded = load();
    loaded.then((r) => { if (live && !streamed) setState(r.status.state); }, (e) => { if (live) setError(e.message); });
    const all: TrialEvent[] = [];
    const stop = events(runId, (e) => {
      streamed = true;
      if (e.type === "trial") {
        all.push(e);
        setTrials([...all]);
        cb.current.onTrials([...all]);
      } else if (e.type === "prepared") {
        setState("running");
        setLog((l) => [...l, ...e.log, e.experiment
          ? `Experiment: every plan is searched and tested on ${e.n_splits} cross-validation splits of ${e.n_rows.toLocaleString()} rows.`
          : `Training on ${e.n_train.toLocaleString()} rows, testing on ${e.n_test.toLocaleString()} rows kept aside.`]);
      } else if (e.type === "arm_start") {
        setArm(e.arm);
        if (e.split !== undefined) setSplit({ i: e.split, n: e.n_splits });
        armStart.current = e.t;
        pausedAtArmStart.current = pausedTotal.current;
        setLog((l) => [...l, e.split !== undefined ? `Split ${e.split + 1} of ${e.n_splits}: searching ${e.title}` : `Searching: ${e.title}`]);
      } else if (e.type === "arm_done") {
        setLog((l) => [...l, `Finished after ${e.n_trials} trials. Test ${METRIC_NAMES[e.metric] ?? e.metric}: ${fmtMetric(e.metric, e.score)}`]);
      } else if (e.type === "arm_failed") {
        setLog((l) => [...l, `Split ${e.split + 1}: this plan produced no model (${e.error}). The split is left out of the comparison.`]);
      } else if (e.type === "paused") {
        setPausedSince(e.t);
        setState("paused");
        setLog((l) => [...l, "Paused."]);
      } else if (e.type === "resumed") {
        pausedTotal.current = e.paused_total;
        setPausedSince(null);
        setState("running");
        setLog((l) => [...l, "Resumed."]);
      } else if (e.type === "failed") {
        setError(e.error);
      }
    }, (status) => {
      streamed = true;
      setState(status.state);
      if (status.state === "done") {
        // Several targets: move on to the next one, then show the results. The group is in the run's details, which
        // may arrive after the stream has ended, so wait for them (and ask once more if that request failed).
        loaded.catch(load).then((r) => {
          if (!live) return;
          const group = r.spec.group;
          const i = group ? group.indexOf(runId) : -1;
          if (group && i >= 0 && i < group.length - 1) cb.current.next(group[i + 1]);
          else cb.current.finished(group?.[0]);
        }, () => { if (live) cb.current.finished(); });
      }
      if (status.state === "failed") setError(status.error ?? "The run failed.");
    });
    const tick = setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => { live = false; stop(); clearInterval(tick); };
  }, [runId]);

  const plan = info?.spec.arms[arm];
  const metric = plan?.metric ?? "roc_auc";
  const armTrials = trials.filter((t) => t.arm === arm && (split === null || t.split === split.i));
  const feasible = armTrials.filter((t) => t.feasible);
  const best = feasible.length ? (LOWER_IS_BETTER.has(metric) ? Math.min : Math.max)(...feasible.map((t) => t.score)) : null;
  const paused = pausedTotal.current - pausedAtArmStart.current + (pausedSince !== null ? Math.max(0, now - pausedSince) : 0);
  const elapsed = Math.max(0, now - armStart.current - paused);
  const demo = __HOSTED__ && mode() === "demo";
  const act = (path: string, then: (r: any) => void) => {
    setBusy(true);
    setError(null);
    api.post<any>(`/api/runs/${runId}/${path}`).then(then).catch((e) => setError(e.message)).finally(() => setBusy(false));
  };
  const budget = plan?.time_budget ?? 60;

  return (
    <>
      <Head title={state === "cancelled" ? "Search stopped" : state === "failed" ? "The search failed" : state === "paused" ? "Search paused" : "Searching"}>
        {info?.spec.group ? `Target ${info.spec.group.indexOf(runId) + 1} of ${info.spec.group.length}: “${info.spec.target}”. ` : ""}
        {split ? `Split ${split.i + 1} of ${split.n}. ` : ""}
        {info && info.spec.arms.length > 1 ? `Plan ${arm + 1} of ${info.spec.arms.length}: ${plan?.title}. ` : ""}
        Every point is one model tried on data it did not train on.
      </Head>
      {state === "paused" && <p className="notice info small">The search is frozen and uses no CPU. Its time budget waits too: the search continues where it stopped when you resume.</p>}

      <section className="panel">
        <div className="spread" style={{ alignItems: "flex-end" }}>
          <div className="stack" style={{ gap: 4 }}>
            <span className="muted small">Best {METRIC_NAMES[metric] ?? metric} so far</span>
            <span className="big">{best === null ? "—" : fmtMetric(metric, best)}</span>
          </div>
          <dl className="kv">
            <dt>Models tried</dt><dd>{armTrials.length}</dd>
            <dt>Time</dt><dd>{fmtSeconds(Math.min(elapsed, budget))} of {fmtSeconds(budget)}</dd>
          </dl>
        </div>
        <div className="meter" style={{ marginTop: 16 }} role="progressbar" aria-valuemin={0} aria-valuemax={budget} aria-valuenow={Math.round(Math.min(elapsed, budget))} aria-label="Search time used">
          <div style={{ width: `${Math.min(100, (100 * elapsed) / budget)}%` }} />
        </div>
      </section>

      {armTrials.length > 0 && (
        <section className="panel stack">
          <h2>Every trial</h2>
          <TrialChart trials={armTrials} metric={metric} budget={budget} />
        </section>
      )}

      <section className="stack">
        <h3>What happened</h3>
        <ul className="log" aria-live="polite">{log.map((l, i) => <li key={i}>{l}</li>)}</ul>
      </section>

      <ErrorNote message={error} />
      <div className="row">
        {state === "running" && !demo && <Button busy={busy} onClick={() => act("pause", () => undefined)}>Pause</Button>}
        {state === "paused" && <Button kind="primary" busy={busy} onClick={() => act("resume", () => undefined)}>Resume</Button>}
        {(state === "running" || state === "queued" || state === "paused") && (
          <Button title="Ends the search; it cannot be continued, only started again" onClick={() => act("cancel", () => setState("cancelled"))}>Stop the search</Button>
        )}
        {(state === "cancelled" || state === "failed") && !demo && <>
          <Button kind="primary" busy={busy} onClick={() => act("restart", (r) => restarted(r.id))}>Start again</Button>
          <Button onClick={again}>Change the plan</Button>
        </>}
        {state === "done" && <Button kind="primary" onClick={() => finished(info?.spec.group?.[0])}>See the results</Button>}
      </div>
    </>
  );
}
