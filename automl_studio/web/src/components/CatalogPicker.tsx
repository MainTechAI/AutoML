import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type { CatalogEntry, DatasetMeta } from "../types";
import { Button, ErrorNote, fmtMetric, safeUrl } from "./ui";

const SUITES = ["All", "Residential energy", "AutoML Benchmark", "OpenML-CC18", "OpenML-CTR23", "Classic"] as const;
const SUITE_NOTES: Record<string, string> = {
  "Residential energy": "Energy use of homes: OpenML datasets plus the U.S. EIA's RECS 2020 survey and NREL's ResStock simulations",
  "AutoML Benchmark": "The classification tasks of the AutoML Benchmark that automl_v2 was compared on",
  "OpenML-CC18": "OpenML's curated classification suite (Bischl et al. 2021)",
  "OpenML-CTR23": "OpenML's curated regression suite (Fischer, Feurer & Bischl 2023)",
  Classic: "Small, well-known teaching datasets",
};
const SORTS = { runs: "Most used first", name: "Name", rows: "Smallest first" } as const;
const SYSTEM_NAMES: Record<string, string> = {
  automl_v2: "automl_v2", autogluon: "AutoGluon", flaml: "FLAML", lightautoml: "LightAutoML", h2o: "H2O",
  autosklearn: "auto-sklearn", mljar: "mljar", tpot: "TPOT", tabpfn: "TabPFN", tabicl: "TabICL",
  lightgbm: "LightGBM", catboost: "CatBoost", random_forest: "random forest", auto_ml: "auto_ml (2020)",
};
export const systemName = (s: string) => SYSTEM_NAMES[s] ?? s;
const compact = (n: number) => n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : String(n);

/** Known scientific datasets (OpenML, plus a few from public agencies), most used first; picking one downloads it
 * from its source and opens it with its usual target and task. */
export default function CatalogPicker({ imported }: {
  imported: (meta: DatasetMeta, target: string, task: "classification" | "regression") => void;
}) {
  const [items, setItems] = useState<CatalogEntry[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [suite, setSuite] = useState<(typeof SUITES)[number]>("All");
  const [sort, setSort] = useState<keyof typeof SORTS>("runs");
  const [busy, setBusy] = useState<number | string | null>(null);

  useEffect(() => {
    api.get<{ datasets: CatalogEntry[] }>("/api/catalog").then((c) => setItems(c.datasets)).catch((e) => setError(e.message));
  }, []);

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = (items ?? []).filter((d) => (suite === "All" || d.suites.includes(suite))
      && (!q || d.name.toLowerCase().includes(q) || d.summary.toLowerCase().includes(q)));
    return [...list].sort((a, b) => sort === "name" ? a.name.localeCompare(b.name) : sort === "rows" ? a.rows - b.rows : b.runs - a.runs);
  }, [items, query, suite, sort]);

  async function use(d: CatalogEntry) {
    setBusy(d.id);
    setError(null);
    try {
      const r = await api.post<{ dataset: DatasetMeta; target: string; task: "classification" | "regression" }>(
        `/api/catalog/${encodeURIComponent(String(d.id))}/import`);
      imported(r.dataset, r.target, r.task);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }

  return (
    <section className="panel stack" aria-label="Scientific datasets">
      <div>
        <h2>Scientific datasets</h2>
        <p className="muted small">Well-known classification and regression datasets from <a href="https://www.openml.org" target="_blank" rel="noreferrer">OpenML</a>,
          most used first (by the experiments researchers have shared on OpenML), and residential energy data from the U.S. EIA and NREL.
          Picking one downloads it from its source and selects its usual target.
          The {items?.filter((d) => d.benchmark).length ?? 55} marked with a benchmark score were in our AutoML Benchmark comparison: compare your run with the published results.</p>
      </div>
      <div className="row" style={{ flexWrap: "wrap", gap: 8 }}>
        <input className="input" style={{ flex: "1 1 220px" }} placeholder="Search by name or description" value={query}
          onChange={(e) => setQuery(e.target.value)} aria-label="Search datasets" />
        <select className="input" style={{ flex: "0 1 190px" }} value={sort} onChange={(e) => setSort(e.target.value as keyof typeof SORTS)} aria-label="Sort">
          {Object.entries(SORTS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
      </div>
      <div className="chips" role="group" aria-label="Collection">
        {SUITES.map((s) => (
          <button key={s} className="chip" aria-pressed={suite === s} onClick={() => setSuite(s)} title={SUITE_NOTES[s]}>
            {s}{items ? ` ${s === "All" ? items.length : items.filter((d) => d.suites.includes(s)).length}` : ""}
          </button>
        ))}
      </div>
      <ErrorNote message={error} />
      {!items && !error && <p className="muted">Loading the list…</p>}
      <ul className="catalog" aria-label="Datasets">
        {shown.map((d) => (
          <li key={d.id}>
            <div className="catalog-main">
              <div className="catalog-title">
                <a href={safeUrl(d.url)} target="_blank" rel="noreferrer"><strong>{d.name}</strong></a>
                <span className="small muted">{d.rows.toLocaleString()} rows · {d.features} columns · {d.task === "regression" ? "a number to predict (regression)" : `${d.classes} classes`}{d.missing ? " · missing values" : ""}</span>
              </div>
              {d.summary && <p className="small muted catalog-summary">{d.summary}</p>}
              <p className="small catalog-meta">
                {d.source
                  ? <span title={`Downloaded from ${d.source}; licence: ${d.licence}`}>From {d.source}</span>
                  : <span title="Experiments shared on OpenML for this dataset">{compact(d.runs)} OpenML runs</span>}
                {d.suites.map((s) => <span key={s} className="tag">{s}</span>)}
                {d.benchmark && <span title={`Mean test ${d.benchmark.metric === "log_loss" ? "log loss (lower is better)" : "ROC AUC"} over AMLB folds, ${d.benchmark.budget_s / 60} min per run, 8 cores`}>
                  Benchmark: automl_v2 {d.benchmark.automl_v2 === null ? "–" : fmtMetric(d.benchmark.metric, d.benchmark.automl_v2)} · best {fmtMetric(d.benchmark.metric, d.benchmark.best)} ({systemName(d.benchmark.best_system)})
                </span>}
              </p>
            </div>
            <Button busy={busy === d.id} disabled={busy !== null && busy !== d.id} onClick={() => use(d)}>Use</Button>
          </li>
        ))}
      </ul>
      {items && shown.length === 0 && <p className="muted">No dataset matches.</p>}
    </section>
  );
}
