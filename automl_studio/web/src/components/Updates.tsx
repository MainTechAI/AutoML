// The app's own updates (automl_studio/updates.py): one poller in App, shown as a bar when a new version is ready
// and as a section in Settings.
import { useCallback, useEffect, useState } from "react";
import { api, memory, mode } from "../api";
import type { UpdateStatus } from "../types";
import { Button, Command, ErrorNote, fmtBytes, safeUrl } from "./ui";

const WORKING = ["checking", "downloading", "unpacking", "restarting"];

export interface UpdateHandle {
  status: UpdateStatus | null;
  error: string | null;
  /** Ask the server to do something ("check", "check?download=true", "apply"), then show its new state. */
  act: (action: string) => Promise<void>;
  refresh: () => void;
}

/** Follows the server's update state: every 2 s while something is happening, every half hour otherwise (the
 *  server asks GitHub at most every six hours). Not in the demo, which has no app to update. */
export function useUpdate(): UpdateHandle {
  const [status, setStatus] = useState<UpdateStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const refresh = useCallback(() => {
    if (mode() === "demo") return;
    api.get<UpdateStatus>("/api/update").then(setStatus).catch(() => undefined);  // an older server: no updates shown
  }, []);
  const working = !!status && WORKING.includes(status.state);
  useEffect(() => {
    refresh();
    const t = setInterval(refresh, working ? 2000 : 30 * 60_000);
    return () => clearInterval(t);
  }, [refresh, working]);
  const act = useCallback(async (action: string) => {
    setError(null);
    try { setStatus(await api.post<UpdateStatus>(`/api/update/${action}`)); } catch (e) { setError((e as Error).message); }
  }, []);
  return { status, error, act, refresh };
}

function progress(s: UpdateStatus): string {
  if (s.state === "unpacking") return `Unpacking version ${s.latest}…`;
  return `Downloading version ${s.latest}: ${fmtBytes(s.done)} of ${fmtBytes(s.total)}`;
}

/** Above the page: only when there is something to do. "Later" hides it for that version on this computer. */
export function UpdateBar({ update, goSettings }: { update: UpdateHandle; goSettings: () => void }) {
  const s = update.status;
  const [hidden, setHidden] = useState(memory.get("update.later"));
  if (!s || !s.latest || hidden === s.latest) return null;
  const later = <button className="btn quiet" onClick={() => { memory.set("update.later", s.latest); setHidden(s.latest); }}>Later</button>;
  if (s.state === "restarting")
    return <div className="notice info update-bar small" role="status"><span>Installing version {s.latest}. AutoML Studio closes and opens again in a moment…</span></div>;
  if (s.state === "ready")
    return (
      <div className="notice info update-bar small" role="status">
        <span><strong>AutoML Studio {s.latest} is ready to install.</strong> {s.runs > 0 ? "It can be installed once the runs in progress have finished." : "The app closes and opens again; your data and runs stay as they are."}</span>
        <span className="row">
          <button className="btn primary" disabled={s.runs > 0} onClick={() => void update.act("apply")}>Restart and update</button>
          {later}
        </span>
        {update.error && <span className="rt-bad" role="alert">{update.error}</span>}
      </div>
    );
  if (s.state === "available" && !s.can_install)
    return (
      <div className="notice info update-bar small" role="status">
        <span><strong>AutoML Studio {s.latest} is available</strong> (you have {s.current}).</span>
        <span className="row"><button className="btn" onClick={goSettings}>How to update</button>{later}</span>
      </div>
    );
  return null;
}

/** Settings > Updates. */
export function UpdatePanel({ update, auto, setAuto }: { update: UpdateHandle; auto: boolean; setAuto: (on: boolean) => void }) {
  const s = update.status;
  const [busy, setBusy] = useState<string | null>(null);
  const run = async (action: string) => { setBusy(action); await update.act(action); setBusy(null); };
  if (!s) return null;
  const notes = safeUrl(s.notes_url);
  const checked = s.checked ? new Date(s.checked * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : null;
  return (
    <section className="panel stack" id="updates">
      <div className="spread">
        <h2>Updates</h2>
        <Button kind="quiet" busy={busy === "check" || s.state === "checking"} disabled={WORKING.includes(s.state)} onClick={() => void run("check")}>Check for updates</Button>
      </div>
      <p role="status">
        You have <strong>AutoML Studio {s.current}</strong>.{" "}
        {s.state === "checking" && "Checking for a newer version…"}
        {s.state === "current" && `That is the latest version${checked ? ` (checked at ${checked})` : ""}.`}
        {s.state === "idle" && !s.error && (s.auto ? "" : "Automatic checks are off.")}
        {(s.state === "available" || s.state === "downloading" || s.state === "unpacking" || s.state === "ready") && <>Version <strong>{s.latest}</strong> is {s.state === "ready" ? "downloaded and ready to install" : "available"}.{notes && <> <a href={notes} target="_blank" rel="noreferrer">What's new</a></>}</>}
        {s.state === "restarting" && `Installing version ${s.latest}: the app closes and opens again in a moment…`}
      </p>
      {(s.state === "downloading" || s.state === "unpacking") && (
        <div className="rt-progress" role="status">
          <div className="meter" aria-hidden="true">
            <div className={s.state === "unpacking" ? "rt-wait" : undefined} style={{ width: s.state === "unpacking" || !s.total ? "100%" : `${Math.min(100, (100 * s.done) / s.total)}%` }} />
          </div>
          <span className="small muted">{progress(s)}</span>
        </div>
      )}
      {s.state === "ready" && (
        <div className="row">
          <Button kind="primary" busy={busy === "apply"} disabled={s.runs > 0} onClick={() => void run("apply")}>Restart and update</Button>
          <span className="small muted">{s.runs > 0 ? "Runs are in progress: the update can be installed when they have finished." : "The app closes, replaces its program files and opens again. Datasets, runs, models and settings are not touched."}</span>
        </div>
      )}
      {s.state === "available" && s.can_install && (
        <div className="row"><Button kind="primary" busy={busy === "check?download=true"} onClick={() => void run("check?download=true")}>Download version {s.latest}</Button></div>
      )}
      {s.state === "available" && !s.can_install && (
        s.command
          ? <p className="small">This copy was installed with pip. Update it with <Command text={s.command} />, then start the studio again.</p>
          : <p className="small">{s.problem} <a href={safeUrl(s.release_url)} target="_blank" rel="noreferrer">Download the new version</a></p>
      )}
      <ErrorNote message={update.error ?? s.error} />
      <label className="toggle">
        <input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} />
        <span>
          Check for updates automatically
          <span className="small muted" style={{ display: "block" }}>
            When the app starts and every six hours, it asks GitHub whether this project has a newer release. Nothing about you or your data is sent.
            {s.command ? " A pip install is never changed: you get the command to run." : " The desktop app downloads the new version in the background, checks it against the release's checksum, and installs it only when you choose Restart and update."}
          </span>
        </span>
      </label>
    </section>
  );
}
