// Settings > Runtime: the PyTorch builds this computer can use, downloaded on request (automl_studio/runtimes.py).
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { RuntimeItem, RuntimeJob, Runtimes } from "../types";
import { Button, Command, ErrorNote, fmtBytes } from "./ui";

const BUSY = ["starting", "downloading", "installing", "checking"];
const isBusy = (job: RuntimeJob | null) => !!job && BUSY.includes(job.state);

function jobText(job: RuntimeJob): string {
  if (job.state === "downloading" && job.total > 0)
    return `Downloading ${job.file ?? ""}: ${fmtBytes(job.done)} of ${fmtBytes(job.total)}`;
  if (job.state === "downloading") return `Downloading ${job.file ?? ""}…`;
  if (job.state === "installing") return "Unpacking… a CUDA build takes a few minutes.";
  if (job.state === "checking") return "Checking that it loads and trains on this computer…";
  return "Starting…";
}

export default function RuntimePanel({ onChange }: { onChange?: () => void }) {
  const [data, setData] = useState<Runtimes | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState<string | null>(null);  // the row whose button was just pressed
  const wasBusy = useRef(false);

  const load = useCallback((refresh = false) =>
    api.get<Runtimes>(`/api/runtimes${refresh ? "?refresh=true" : ""}`).then(setData).catch((e) => setError((e as Error).message)), []);
  useEffect(() => { void load(); }, [load]);

  const busy = isBusy(data?.job ?? null);
  useEffect(() => {  // follow a download; when it ends, the families on the Plan step may have changed
    if (wasBusy.current && !busy) onChange?.();
    wasBusy.current = busy;
    if (!busy) return;
    const t = setInterval(() => void load(), 1000);
    return () => clearInterval(t);
  }, [busy, load, onChange]);

  async function setFolder(folder: string | null) {
    setPending("folder");
    setError(null);
    try {
      setData(await api.post<Runtimes>("/api/runtimes/folder", { folder }));
      return true;
    } catch (e) { setError((e as Error).message); return false; } finally { setPending(null); }
  }

  async function act(id: string | null, action: string) {
    setPending(id ?? "all");
    setError(null);
    try {
      setData(await api.post<Runtimes>(id ? `/api/runtimes/${id}/${action}` : `/api/runtimes/${action}`));
      if (action === "use" || action === "remove") onChange?.();
    } catch (e) { setError((e as Error).message); } finally { setPending(null); }
  }

  const job = data?.job ?? null;
  const active = data?.items.find((i) => i.active);
  return (
    <section className="panel stack" id="runtime">
      <div className="spread">
        <h2>Runtime</h2>
        {data?.supported && <Button kind="quiet" busy={pending === "refresh"} disabled={busy}
          onClick={async () => { setPending("refresh"); setError(null); await load(true); setPending(null); }}>Check for new versions</Button>}
      </div>
      <p className="muted">
        PyTorch runs the neural-network families (MLP, ResNet, FT-Transformer, LSTM, GRU, 1-D CNN). It is large, so the
        studio downloads it only when you ask, in the build that fits this computer. Everything else works without it.
      </p>
      {!data && !error && <p className="muted small">Loading…</p>}
      {data && data.environment && (
        <p className="small" role="status">
          <span className="rt-ok">✓</span> PyTorch{data.environment.version ? ` ${data.environment.version}` : ""} is
          installed in this Python environment, and the studio uses it. Change it with pip.
        </p>
      )}
      {data && !data.environment && !data.supported && (
        <p className="small muted">{data.reason} You can still install it yourself: <Command text={'pip install "automl-studio[torch]"'} /></p>
      )}
      {data?.supported && (
        <>
          <p className="small" role="status">
            {active
              ? <><span className="rt-ok">✓</span> In use: <strong>{active.title}</strong> {active.installed?.version}{active.installed?.device ? `, training on ${active.installed.device}` : ""}.</>
              : "No PyTorch is installed yet: the PyTorch families are switched off on the Plan step."}
            {data.gpu ? <span className="muted"> GPU found: {data.gpu}.</span> : null}
          </p>
          <ul className="rt-list" aria-label="PyTorch builds for this computer">
            {data.items.map((item) => (
              <Row key={item.id} item={item} job={job?.id === item.id ? job : null} locked={busy || pending !== null}
                act={(action) => void act(action === "cancel" ? null : item.id, action)} />
            ))}
          </ul>
          {data.error && <p className="small muted" role="status">{data.error}{data.items.length ? " The list may be out of date." : ""}</p>}
          <Folder data={data} locked={busy || (pending !== null && pending !== "folder")} saving={pending === "folder"} save={setFolder} />
          <p className="small muted">PyTorch is BSD-licensed software by the PyTorch Foundation.</p>
        </>
      )}
      <ErrorNote message={error} />
    </section>
  );
}

function Folder({ data, locked, saving, save }: { data: Runtimes; locked: boolean; saving: boolean; save: (folder: string | null) => Promise<boolean> }) {
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState(data.base);
  const hasBuilds = data.items.some((i) => i.installed);
  async function submit(folder: string | null) {
    if (await save(folder)) setEditing(false);
  }
  if (!editing)
    return (
      <div className="rt-folder">
        <p className="small muted">
          Downloaded from download.pytorch.org into <code className="rt-path">{data.folder}</code>
          {data.custom_folder ? " (a folder you chose)" : ""}.
        </p>
        <Button kind="quiet" disabled={locked || hasBuilds}
          title={hasBuilds ? "Remove the downloaded builds first; they are not moved." : undefined}
          onClick={() => { setValue(data.base); setEditing(true); }}>Change folder</Button>
      </div>
    );
  return (
    <form className="stack rt-folder-form" onSubmit={(e) => { e.preventDefault(); void submit(value); }}>
      <label className="field">
        Download PyTorch into this folder
        <input className="input rt-path" value={value} autoFocus spellCheck={false}
          placeholder="K:\AutoML\runtimes" onChange={(e) => setValue(e.target.value)} />
      </label>
      <p className="small muted">
        A folder on any disk, for example one with more free space: a CUDA build needs about 7 GB while it installs.
        The studio creates it if needed. Default: <code className="rt-path">{data.default_base}</code>
      </p>
      <div className="row">
        <Button type="submit" kind="primary" busy={saving} disabled={locked || !value.trim()}>Save</Button>
        {data.custom_folder && <Button disabled={locked || saving} onClick={() => void submit(null)}>Use the default</Button>}
        <Button kind="quiet" disabled={saving} onClick={() => setEditing(false)}>Cancel</Button>
      </div>
    </form>
  );
}

function Row({ item, job, locked, act }: { item: RuntimeItem; job: RuntimeJob | null; locked: boolean; act: (action: string) => void }) {
  const inst = item.installed;
  const running = isBusy(job);
  const pct = job && job.total > 0 ? Math.min(100, (100 * job.done) / job.total) : 0;
  const size = item.size ? `${fmtBytes(item.size)} download` : null;
  return (
    <li className="rt-row" data-active={item.active || undefined}>
      <div className="rt-main">
        <div className="rt-title">
          <strong>{item.title}</strong>
          {(inst?.version ?? item.version) && <span className="badge num">{inst?.version ?? item.version}</span>}
          {item.active && <span className="badge rt-inuse">In use</span>}
          {item.recommended && !inst && <span className="badge">Suggested for this computer</span>}
        </div>
        <span className="small muted">{item.description}{!inst && size ? ` ${size}.` : ""}{inst?.size ? ` ${fmtBytes(inst.size)} on disk.` : ""}</span>
        {item.note && !inst && <span className="small rt-note">{item.note}</span>}
        {inst?.error && <span className="small rt-bad">Installed, but it does not work on this computer: {inst.error}</span>}
        {inst && !inst.error && item.kind === "cuda" && !inst.cuda && <span className="small rt-note">No usable NVIDIA GPU was found when it was checked, so it trains on the processor. Update the NVIDIA driver, then download it again.</span>}
        {running && job && (
          <div className="rt-progress" role="status">
            <div className="meter" aria-hidden="true">
              <div className={job.state === "downloading" && job.total > 0 ? undefined : "rt-wait"} style={{ width: job.state === "downloading" && job.total > 0 ? `${pct}%` : "100%" }} />
            </div>
            <span className="small muted">{jobText(job)}</span>
          </div>
        )}
        {job && job.state === "failed" && job.error && <span className="small rt-bad" role="alert">{job.error}</span>}
      </div>
      <div className="rt-actions">
        {running ? <Button kind="quiet" onClick={() => act("cancel")}>Cancel</Button> : (
          <>
            {!inst && item.version && <Button kind={item.recommended ? "primary" : undefined} disabled={locked} onClick={() => act("install")}>Download</Button>}
            {inst && !inst.error && !item.active && <Button disabled={locked} onClick={() => act("use")}>Use this</Button>}
            {inst && item.version && (item.update || inst.error) && <Button disabled={locked} onClick={() => act("install")}>{inst.error ? "Download again" : `Update to ${item.version}`}</Button>}
            {inst && <Button kind="quiet" disabled={locked} onClick={() => act("remove")}>Remove</Button>}
          </>
        )}
      </div>
    </li>
  );
}
