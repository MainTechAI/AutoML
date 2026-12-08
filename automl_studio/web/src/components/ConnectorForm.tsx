import { useState } from "react";
import { api } from "../api";
import type { DatasetMeta } from "../types";
import { Button, Command, ErrorNote, isCommand } from "./ui";

export interface ConnectorInfo {
  name: string;
  title: string;
  description: string;
  fields: { name: string; label: string; kind: string; placeholder: string; help: string; required: boolean }[];
  available: boolean;
  install: string;
  lists_tables: boolean;
}

/** A form generated from a connector's field list. Values are sent once for the import and not kept. */
export default function ConnectorForm({ connector, imported }: { connector: ConnectorInfo; imported: (meta: DatasetMeta) => void }) {
  const [config, setConfig] = useState<Record<string, string>>({});
  const [tables, setTables] = useState<string[] | null>(null);
  const [table, setTable] = useState("");
  const [busy, setBusy] = useState<"tables" | "import" | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!connector.available) {
    // "pip install x (and the driver, e.g. y)": only the command is copied, the note stays text
    const cut = connector.install.indexOf(" (");
    const [cmd, note] = cut < 0 ? [connector.install, ""] : [connector.install.slice(0, cut), connector.install.slice(cut)];
    return <div className="notice info"><span>{connector.title} needs extra packages: {isCommand(cmd) ? <Command text={cmd} /> : <code>{cmd}</code>}{note}</span></div>;
  }

  const missing = connector.fields.some((f) => f.required && !(config[f.name] ?? "").trim());
  const needsTable = connector.lists_tables && !(config.query ?? "").trim();

  async function listTables() {
    setBusy("tables");
    setError(null);
    try {
      const r = await api.post<{ tables: string[] }>(`/api/connectors/${connector.name}/tables`, { config });
      setTables(r.tables);
      if (r.tables.length) setTable(r.tables[0]);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }

  async function doImport() {
    setBusy("import");
    setError(null);
    try {
      imported(await api.post<DatasetMeta>(`/api/connectors/${connector.name}/import`, { config, table: needsTable ? table : null }));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }

  return (
    <section className="panel stack">
      <p className="muted">{connector.description}</p>
      {connector.fields.map((f) => (
        <label key={f.name} className="field">
          {f.label}
          {f.kind === "textarea" ? (
            <textarea className="input" placeholder={f.placeholder} value={config[f.name] ?? ""}
              onChange={(e) => setConfig({ ...config, [f.name]: e.target.value })} />
          ) : (
            <input className="input" type={f.kind === "password" ? "password" : f.kind === "number" ? "number" : "text"}
              autoComplete="off" placeholder={f.placeholder} value={config[f.name] ?? ""}
              onChange={(e) => setConfig({ ...config, [f.name]: e.target.value })} />
          )}
          {f.help && <span className="small muted">{f.help}</span>}
        </label>
      ))}
      {connector.lists_tables && needsTable && (
        <div className="row">
          <Button onClick={listTables} busy={busy === "tables"} disabled={!(config.url ?? "").trim()}>Connect and list tables</Button>
          {tables && (tables.length ? (
            <label className="field" style={{ minWidth: 240 }}>
              Table
              <select className="input" value={table} onChange={(e) => setTable(e.target.value)}>
                {tables.map((t) => <option key={t} value={t}>{t}</option>)}
              </select>
            </label>
          ) : <span className="muted small">No tables found.</span>)}
        </div>
      )}
      <ErrorNote message={error} />
      <div className="row">
        <Button kind="primary" onClick={doImport} busy={busy === "import"} disabled={missing || (needsTable && !table)}>Import the table</Button>
        <span className="muted small">Up to a million rows. Credentials are used for this import only.</span>
      </div>
    </section>
  );
}
