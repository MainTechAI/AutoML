import { useEffect, useRef, useState } from "react";
import { api, events, mode, runClock } from "../api";
import { TrialChart } from "../components/charts";
import { Button, ErrorNote, fmtMetric, fmtSeconds, Head, LOWER_IS_BETTER, METRIC_NAMES } from "../components/ui";
import type { RunInfo, TrialEvent } from "../types";

// Everything on this page follows one clock (api.runClock): the time shown, the trials, the best score and the chart
// all agree with it. A run compares its plans one after another (and, in an experiment, on one split after another):
// the list of plans says which ones are finished, with their result, which one runs now and how far it is.

/** The end of a plan's search (the arm_searched event): its time, why it stopped and what it tried. */
interface Searched { elapsed: number; reason: string; n_trials: number; n_stacked: number; t: number }
/** A plan that is finished on the current split: its test score, or no model (an experiment's failed split). */
interface Finished { score: number | null; metric: string; n_trials: number }

const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString()} ${n === 1 ? one : many}`;

/** One plain sentence when a search ended clearly before its time was up, or after it, with the reason. */
function timeNote(s: Searched, budget: number): string | null {
  if (s.elapsed > budget + 1)
    return `The search took ${fmtSeconds(s.elapsed)}, ${fmtSeconds(s.elapsed - budget)} more than its budget, to finish the models it had started and combine the best ones.`;
  if (s.elapsed >= 0.95 * budget) return null;
  const used = `The search ended after ${fmtSeconds(s.elapsed)} of its ${fmtSeconds(budget)}`;
  return s.reason === "too_slow"
    ? `${used}: no model it could still try would have finished in the time left.`
    : `${used}: it stops starting new models before the end, so that it can combine the best ones in time.`;
}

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
  const [now, setNow] = useState(runClock.now());
  const [started, setStarted] = useState(false);  // the first plan has started: its clock runs
  const [searched, setSearched] = useState<Searched | null>(null);  // the current plan's search is over
  const [done, setDone] = useState<Record<string, Finished>>({});   // finished plans, by `${split}-${arm}`
  const [testRows, setTestRows] = useState<number | null>(null);    // a single run: the rows kept aside for the test
  const armStart = useRef<number>(runClock.now());
  // Paused time does not count: the run's clock stands still while it is paused (runner.run_clock).
  const pausedTotal = useRef(0);          // seconds paused so far in this run
  const pausedAtArmStart = useRef(0);     // pausedTotal when the current plan started
  const [pausedSince, setPausedSince] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const cb = useRef({ onTrials, finished, next });
  cb.current = { onTrials, finished, next };
  const demo = __HOSTED__ && mode() === "demo";

  useEffect(() => {
    let live = true;
    let streamed = false;  // once the stream has spoken, it is ahead of the state in the run's details
    const load = () => api.get<RunInfo>(`/api/runs/${runId}`).then((r) => { if (live) setInfo(r); return r; });
    const loaded = load();
    loaded.then((r) => { if (live && !streamed) setState(r.status.state); }, (e) => { if (live) setError(e.message); });
    const all: TrialEvent[] = [];
    const stop = events(runId, (e) => {
      streamed = true;
      setNow(runClock.now());  // the clock shown is never behind what it shows
      if (e.type === "trial") {
        all.push(e);
        setTrials([...all]);
        cb.current.onTrials([...all]);
      } else if (e.type === "prepared") {
        setState("running");
        if (!e.experiment) setTestRows(e.n_test);
        setLog((l) => [...l, ...e.log, e.experiment
          ? `Experiment: every plan is searched and tested on ${e.n_splits} cross-validation splits of ${e.n_rows.toLocaleString()} rows.`
          : `Training on ${e.n_train.toLocaleString()} rows, testing on ${e.n_test.toLocaleString()} rows kept aside.`]);
      } else if (e.type === "arm_start") {
        setArm(e.arm);
        setStarted(true);
        setSearched(null);
        if (e.split !== undefined) setSplit({ i: e.split, n: e.n_splits });
        armStart.current = e.t;
        pausedAtArmStart.current = pausedTotal.current;
        setLog((l) => [...l, e.split !== undefined ? `Split ${e.split + 1} of ${e.n_splits}: searching ${e.title}` : `Searching: ${e.title}`]);
      } else if (e.type === "arm_searched") {
        setSearched({ elapsed: e.elapsed, reason: e.reason, n_trials: e.n_trials, n_stacked: e.n_stacked, t: e.t });
        setLog((l) => [...l, `Search over after ${fmtSeconds(e.elapsed)}: ${plural(e.n_trials, "model")} tried`
          + `${e.n_stacked ? ` and ${plural(e.n_stacked, "stacked model")}` : ""}. Testing the final model.`]);
      } else if (e.type === "arm_done") {
        setDone((d) => ({ ...d, [`${e.split ?? 0}-${e.arm}`]: { score: e.score, metric: e.metric, n_trials: e.n_trials } }));
        setLog((l) => [...l, `Finished after ${e.n_trials} trials. Test ${METRIC_NAMES[e.metric] ?? e.metric}: ${fmtMetric(e.metric, e.score)}`]);
      } else if (e.type === "arm_failed") {
        setDone((d) => ({ ...d, [`${e.split ?? 0}-${e.arm}`]: { score: null, metric: "", n_trials: 0 } }));
        setLog((l) => [...l, e.split === undefined
          ? `This plan produced no model (${e.error}). The other plans go on.`
          : `Split ${e.split + 1}: this plan produced no model (${e.error}). The split is left out of the comparison.`]);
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
    // the demo's clock runs faster than this computer's: tick more often, so its seconds still count one by one
    const tick = setInterval(() => setNow(runClock.now()), demo ? 250 : 1000);
    return () => { live = false; stop(); clearInterval(tick); };
  }, [runId]);  // eslint-disable-line react-hooks/exhaustive-deps

  const plans = info?.spec.arms ?? [];
  const plan = plans[arm];
  const metric = plan?.metric ?? "roc_auc";
  const name = METRIC_NAMES[metric] ?? metric;
  const budget = plan?.time_budget ?? 60;
  const armTrials = trials.filter((t) => t.arm === arm && (split === null || t.split === split.i));
  const stacked = armTrials.filter((t) => t.source === "stack").length;
  const feasible = armTrials.filter((t) => t.feasible);
  const best = feasible.length ? (LOWER_IS_BETTER.has(metric) ? Math.min : Math.max)(...feasible.map((t) => t.score)) : null;
  const paused = pausedTotal.current - pausedAtArmStart.current + (pausedSince !== null ? Math.max(0, now - pausedSince) : 0);
  const running = state === "running" || state === "paused";
  // Seconds of the current plan's search: its own time once it is over; before the first plan starts, none.
  const elapsed = searched ? searched.elapsed : started ? Math.max(0, now - armStart.current - paused) : 0;
  const shown = searched ? searched.elapsed : Math.min(elapsed, budget);
  // "search", then "finishing" (its time is up; models it started still finish) and "testing" (the search is over)
  const phase = !running || !started ? "search" : searched ? "testing" : elapsed >= budget ? "finishing" : "search";
  const note = searched ? timeNote(searched, budget) : null;
  const key = (a: number) => `${split?.i ?? 0}-${a}`;
  const comparing = plans.length > 1;
  const finishedHere = plans.filter((_, i) => done[key(i)]).length;
  const act = (path: string, then: (r: any) => void) => {
    setBusy(true);
    setError(null);
    api.post<any>(`/api/runs/${runId}/${path}`).then(then).catch((e) => setError(e.message)).finally(() => setBusy(false));
  };

  /** The state of plan ``i`` in words, and how far it is (0 to 1). */
  const step = (i: number): { state: "done" | "failed" | "current" | "waiting"; text: string; part: number } => {
    const f = done[key(i)];
    if (f && f.score === null) return { state: "failed", text: "No model on this split", part: 1 };
    if (f) return { state: "done", text: `Finished: test ${METRIC_NAMES[f.metric] ?? f.metric} ${fmtMetric(f.metric, f.score)} · ${plural(f.n_trials, "model")}`, part: 1 };
    if (i === arm && started && state !== "done") {
      if (phase === "testing") return { state: "current", text: "Search over · testing the final model", part: 1 };
      if (phase === "finishing") return { state: "current", text: "Time is up · finishing the last models", part: 1 };
      return { state: "current", text: `${state === "paused" ? "Paused" : "Searching"} · ${fmtSeconds(shown)} of ${fmtSeconds(budget)}`, part: shown / budget };
    }
    if (i < arm) return { state: "done", text: "Finished", part: 1 };
    return { state: "waiting", text: i === arm ? "Starting" : `Starts when plan ${i} is done`, part: 0 };
  };

  return (
    <>
      <Head title={state === "cancelled" ? "Search stopped" : state === "failed" ? "The search failed" : state === "paused" ? "Search paused" : "Searching"}>
        {info?.spec.group ? `Target ${info.spec.group.indexOf(runId) + 1} of ${info.spec.group.length}: “${info.spec.target}”. ` : ""}
        {split ? `Split ${split.i + 1} of ${split.n}. ` : ""}
        {comparing ? `Plan ${arm + 1} of ${plans.length}: ${plan?.title}. ` : ""}
        Every point is one model tried on data it did not train on.
      </Head>
      {demo && runClock.speed > 1 && (
        <p className="notice info small">A recording of a real run, replayed {runClock.speed} times faster than it ran. The clock shows the time of the recording, so every model appears when it was really tried.</p>
      )}
      {state === "paused" && <p className="notice info small">The search is frozen and uses no CPU. Its time budget waits too: the search continues where it stopped when you resume.</p>}

      {comparing && (
        <section className="panel stack plan-steps" aria-label="Plans in this comparison" data-plan={arm}>
          <div className="spread">
            <h2>{split ? `Split ${split.i + 1} of ${split.n}: ` : ""}{plans.length} plans, one after another</h2>
            <span className="muted small" aria-live="polite">{finishedHere} of {plans.length} finished{split ? " on this split" : ""}</span>
          </div>
          <ol className="plan-list">
            {plans.map((p, i) => {
              const s = step(i);
              return (
                <li key={i} data-state={s.state} aria-current={s.state === "current" ? "step" : undefined}>
                  <span className="plan-dot" aria-hidden="true">{s.state === "done" ? "✓" : s.state === "failed" ? "–" : i + 1}</span>
                  <span className="stack plan-text"><strong>{p.title}</strong><span className="small muted">{s.text}</span></span>
                  <span className="plan-meter" aria-hidden="true"><span style={{ width: `${Math.round(100 * Math.min(1, s.part))}%` }} /></span>
                </li>
              );
            })}
          </ol>
        </section>
      )}

      <section className="panel" aria-label="This plan's search" data-arm={arm} data-elapsed={elapsed.toFixed(2)} data-phase={phase}>
        {comparing && <p className="small muted" style={{ marginTop: 0 }}>Now: plan {arm + 1}, {plan?.title}</p>}
        <div className="spread" style={{ alignItems: "flex-end" }}>
          <div className="stack" style={{ gap: 4 }}>
            <span className="stat-label">Best {name} so far</span>
            <span className="big">{best === null ? "—" : fmtMetric(metric, best)}</span>
          </div>
          <dl className="kv nums">
            <dt>Models tried</dt><dd>{armTrials.length - stacked}{stacked > 0 && <span className="muted small"> + {stacked} stacked</span>}</dd>
            <dt>{searched ? "Search time" : "Time"}</dt><dd>{shown > budget + 1 ? `${fmtSeconds(shown)} (budget ${fmtSeconds(budget)})` : `${fmtSeconds(shown)} of ${fmtSeconds(budget)}`}</dd>
          </dl>
        </div>
        <div className="meter" style={{ marginTop: 16 }} role="progressbar" aria-valuemin={0} aria-valuemax={budget} aria-valuenow={Math.round(Math.min(shown, budget))} aria-label="Search time used">
          <div style={{ width: `${Math.min(100, (100 * shown) / budget)}%` }} />
        </div>
        {phase === "finishing" && (
          <p className="small run-phase" role="status">The search time is up. The search finishes the models it has started and combines the best ones into the final model.</p>
        )}
        {phase === "testing" && (
          <p className="small run-phase" role="status">
            {note ? `${note} ` : ""}
            {testRows !== null
              ? `Now the final model is tested on the ${testRows.toLocaleString()} rows kept aside, and checked against simple baselines.`
              : "Now the final model is scored on this split's test rows."}
          </p>
        )}
      </section>

      {(armTrials.length > 0 || (running && started)) && (
        <section className="panel stack">
          <h2>Every trial{comparing ? ` of plan ${arm + 1}` : ""}</h2>
          {armTrials.length > 0
            ? <TrialChart trials={armTrials} metric={metric} budget={budget} />
            : <p className="muted small">{arm > 0 && done[key(arm - 1)] ? `Plan ${arm + 1} has just started; plan ${arm}'s result is in the list above. ` : ""}Its first models appear here as soon as they are tried.</p>}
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
