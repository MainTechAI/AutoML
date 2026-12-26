import { useEffect, useRef, useState } from "react";
import type { Flow } from "../App";
import { api, memory } from "../api";
import CatalogPicker from "../components/CatalogPicker";
import ConnectorForm, { type ConnectorInfo } from "../components/ConnectorForm";
import { Button, ErrorNote, Head, safeUrl } from "../components/ui";
import type { DatasetMeta, Workbook } from "../types";

export default function DataView({ flow, update, next }: { flow: Flow; update: (p: Partial<Flow>) => void; next: () => void }) {
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [recent, setRecent] = useState<DatasetMeta[]>([]);
  const [connectors, setConnectors] = useState<ConnectorInfo[]>([]);
  const [source, setSource] = useState("file");
  const [workbook, setWorkbook] = useState<Workbook | null>(null);
  const [sheet, setSheet] = useState<string>("");
  const input = useRef<HTMLInputElement>(null);
  const ds = flow.dataset;

  useEffect(() => {
    api.get<DatasetMeta[]>("/api/datasets").then(setRecent).catch(() => undefined);
  }, [ds?.id]);

  useEffect(() => {
    api.get<ConnectorInfo[]>("/api/connectors").then(setConnectors).catch(() => undefined);
  }, []);

  async function upload(file: File) {
    setBusy(true);
    setError(null);
    const form = new FormData();
    form.append("file", file);
    try {
      const r = await api.post<DatasetMeta | Workbook>("/api/datasets", form);
      if ("needs_sheet" in r) {
        setWorkbook(r);
        setSheet(r.sheets[0]?.name ?? "");
      } else {
        await open(r.id);
      }
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function importSheets() {
    if (!workbook) return;
    setBusy(true);
    setError(null);
    try {
      const r = await api.post<{ datasets: DatasetMeta[] }>(`/api/uploads/${workbook.upload_id}/import`, { sheet });
      setWorkbook(null);
      setRecent((old) => [...r.datasets, ...old]);
      await open(r.datasets[0].id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function open(id: string, target: string | null = null, task: Flow["task"] = null) {
    setError(null);
    try {
      const meta = await api.get<DatasetMeta>(`/api/datasets/${id}`);
      memory.set("dataset", id);
      memory.set("target", target);
      update({ dataset: meta, target, also: [], task, profile: null, fixes: [], arms: [], draft: null });
    } catch (e) {
      setError((e as Error).message);
    }
  }

  function chooseTarget(t: string) {
    memory.set("target", t);
    update({ target: t, also: flow.also.filter((x) => x !== t), task: null, profile: null, fixes: [], arms: [], draft: null });
  }

  return (
    <>
      <Head title="What do you want to predict?">
        Bring a table where each row is one case and one column holds the outcome you want to predict.
      </Head>

      <div className="chips" role="tablist" aria-label="Where the data comes from">
        <button className="chip" role="tab" aria-selected={source === "file"} aria-pressed={source === "file"} onClick={() => setSource("file")}>File on this computer</button>
        <button className="chip" role="tab" aria-selected={source === "catalog"} aria-pressed={source === "catalog"} onClick={() => setSource("catalog")}>Scientific datasets</button>
        {connectors.map((c) => (
          <button key={c.name} className="chip" role="tab" aria-selected={source === c.name} aria-pressed={source === c.name}
            onClick={() => setSource(c.name)}>{c.title}</button>
        ))}
      </div>

      {source === "catalog" && <CatalogPicker imported={(m, target, task) => { setSource("file"); setRecent((old) => [m, ...old]); open(m.id, target, task); }} />}

      {source !== "file" && connectors.find((c) => c.name === source) && (
        <ConnectorForm key={source} connector={connectors.find((c) => c.name === source)!} imported={(m) => { setSource("file"); open(m.id); }} />
      )}

      {source === "file" && <button className="drop" data-over={over} onClick={() => input.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files[0]; if (f) upload(f); }}>
        <svg width="40" height="40" viewBox="0 0 40 40" aria-hidden="true">
          <path d="M20 26V8m0 0-7 7m7-7 7 7" fill="none" stroke="var(--lagoon)" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
          <path d="M8 26v4a3 3 0 0 0 3 3h18a3 3 0 0 0 3-3v-4" fill="none" stroke="var(--lagoon)" strokeWidth="2.4" strokeLinecap="round" />
        </svg>
        <strong>{busy ? "Reading your file…" : "Drop a file here, or choose one"}</strong>
        <span className="muted small">CSV, Excel, Parquet or JSON, up to 500 MB. It stays on this computer.</span>
      </button>}
      <input ref={input} type="file" hidden accept=".csv,.tsv,.txt,.xlsx,.xls,.xlsm,.parquet,.json"
        onChange={(e) => { const f = e.target.files?.[0]; if (f) upload(f); e.target.value = ""; }} />
      {workbook && (
        <section className="panel stack" aria-label="Choose a sheet">
          <div>
            <h2>“{workbook.filename}” has {workbook.sheets.length} sheets with data</h2>
            <p className="muted small">Choose what to use. Sheets without data are left out.</p>
          </div>
          <div className="stack" role="radiogroup" aria-label="Sheets" style={{ gap: 8 }}>
            {workbook.sheets.map((s) => (
              <label key={s.name} className="toggle">
                <input type="radio" name="sheet" checked={sheet === s.name} onChange={() => setSheet(s.name)} />
                <span><strong>{s.name}</strong> · {s.n_rows.toLocaleString()} rows, {s.n_cols} columns
                  <span className="small muted" style={{ display: "block" }}>{s.columns.join(", ")}{s.n_cols > s.columns.length ? ", …" : ""}</span></span>
              </label>
            ))}
            {workbook.stackable.length > 1 && (
              <label className="toggle">
                <input type="radio" name="sheet" checked={sheet === "__stack__"} onChange={() => setSheet("__stack__")} />
                <span><strong>Stack {workbook.stackable.length} sheets with the same columns</strong>
                  <span className="small muted" style={{ display: "block" }}>{workbook.stackable.join(", ")}: one table, with a “sheet” column saying where each row came from.</span></span>
              </label>
            )}
            <label className="toggle">
              <input type="radio" name="sheet" checked={sheet === "__each__"} onChange={() => setSheet("__each__")} />
              <span><strong>Import each sheet as its own table</strong>
                <span className="small muted" style={{ display: "block" }}>They appear under Recent tables; the first one opens.</span></span>
            </label>
          </div>
          <div className="row">
            <Button kind="primary" onClick={importSheets} busy={busy} disabled={!sheet}>Import</Button>
            <Button onClick={() => setWorkbook(null)}>Cancel</Button>
          </div>
        </section>
      )}
      <ErrorNote message={error} />

      {!ds && recent.length > 0 && (
        <section className="stack">
          <h2>Recent tables</h2>
          <div className="chips">
            {recent.slice(0, 8).map((r) => (
              <button key={r.id} className="chip" onClick={() => open(r.id)}>
                {r.name} ({r.n_rows.toLocaleString()} rows)
              </button>
            ))}
          </div>
        </section>
      )}

      {ds && (
        <section className="stack">
          <div className="spread">
            <div>
              <h2>{ds.name}</h2>
              <p className="muted">{ds.n_rows.toLocaleString()} rows and {ds.n_cols} columns
                {ds.source && ds.source.connector === "openml" && <>, from <a href={safeUrl(ds.source.url)} target="_blank" rel="noreferrer">OpenML</a></>}
                {ds.source && ds.source.connector === "catalog" && <>, from <a href={safeUrl(ds.source.url)} target="_blank" rel="noreferrer">{ds.source.name ?? "its publisher"}</a></>}
                {ds.source && !["file", "openml", "catalog"].includes(ds.source.connector ?? "file") && <>, imported from {ds.source.url ?? ds.source.path ?? ds.source.connector}{ds.source.table ? ` (${ds.source.table})` : ""}</>}</p>
            </div>
            <label className="field" style={{ minWidth: 260 }}>
              Column to predict
              <select className="input" value={flow.target ?? ""} onChange={(e) => chooseTarget(e.target.value)}>
                <option value="" disabled>Choose a column</option>
                {ds.columns.map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            </label>
          </div>
          {flow.target && (
            <div className="stack" style={{ gap: 6 }}>
              <div className="row" style={{ flexWrap: "wrap", gap: 8, alignItems: "center" }}>
                <span className="small muted">Also predict</span>
                {flow.also.map((t) => (
                  <span key={t} className="chip editable">{t}
                    <button aria-label={`Stop predicting ${t}`} onClick={() => update({ also: flow.also.filter((x) => x !== t), arms: [] })}>×</button>
                  </span>
                ))}
                {flow.also.length < 9 && (
                  <select className="input" style={{ width: "auto" }} value="" aria-label="Also predict another column"
                    onChange={(e) => e.target.value && update({ also: [...flow.also, e.target.value], arms: [] })}>
                    <option value="">{flow.also.length ? "Add another column…" : "Another column (optional)…"}</option>
                    {ds.columns.filter((c) => c !== flow.target && !flow.also.includes(c)).map((c) => <option key={c} value={c}>{c}</option>)}
                  </select>
                )}
              </div>
              {flow.also.length > 0 && <p className="small muted">Each column gets its own model, trained one after another. While one is predicted,
                the other columns to predict are left out of its inputs, because they are usually unknown when you predict.</p>}
            </div>
          )}
          <div className="tablewrap" tabIndex={0} aria-label="First rows of the table">
            <table className="data preview">
              <thead>
                <tr>{ds.columns.map((c) => <th key={c} className={c === flow.target || flow.also.includes(c) ? "target" : ""} scope="col">{c}</th>)}</tr>
              </thead>
              <tbody>
                {(ds.preview ?? []).slice(0, 30).map((row, i) => (
                  <tr key={i}>
                    {ds.columns.map((c) => {
                      const v = row[c];
                      return <td key={c} className={`${typeof v === "number" ? "n" : ""} ${c === flow.target ? "target" : ""}`}>
                        {v === null || v === undefined ? <span className="muted empty">empty</span> : String(v)}</td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <label className="field">
            In a sentence, what is the prediction for? (optional, helps the AI assistant)
            <input className="input" value={flow.goal} placeholder="e.g. Find customers likely to cancel next month so the team can call them"
              onChange={(e) => update({ goal: e.target.value })} />
          </label>
          <div className="row">
            <Button kind="primary" disabled={!flow.target} onClick={next}>Check the data</Button>
          </div>
        </section>
      )}
    </>
  );
}
