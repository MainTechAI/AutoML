import { useMemo, useState } from "react";
import { api } from "../api";
import type { Clusters as Result } from "../types";
import { Button, ErrorNote, fmtNumber } from "./ui";

// Groups of similar rows, for exploring the table before modelling. Found without the target; the target is
// only described per group afterwards. Nothing here changes what the models are trained on.

const COLORS = ["var(--fam-blue)", "var(--fam-orange)", "var(--fam-aqua)", "var(--fam-magenta)",
  "var(--fam-green)", "var(--fam-violet)", "var(--fam-yellow)", "var(--fam-red)"];
const color = (g: number) => COLORS[g % COLORS.length];
const SEPARATION = {
  clear: "the groups are clearly apart.",
  moderate: "the groups overlap somewhat.",
  weak: "the groups overlap a lot, so read them as rough segments rather than distinct types of rows.",
};

function Dot({ g }: { g: number }) {
  return <svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="5" fill={color(g)} /></svg>;
}

function GroupMap({ r, focus, setFocus }: { r: Result; focus: number | null; setFocus: (g: number | null) => void }) {
  const W = 520, H = 320, P = 12;
  const { sx, sy } = useMemo(() => {
    const xs = r.points.map((p) => p.x), ys = r.points.map((p) => p.y);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    return {
      sx: (v: number) => P + ((v - x0) / (x1 - x0 || 1)) * (W - 2 * P),
      sy: (v: number) => H - P - ((v - y0) / (y1 - y0 || 1)) * (H - 2 * P),
    };
  }, [r]);
  return (
    <div className="chart cluster-map">
      <svg viewBox={`0 0 ${W} ${H}`} role="img"
        aria-label={`Map of ${r.points.length} rows coloured by group; nearby points are similar rows`}>
        <rect x={0.5} y={0.5} width={W - 1} height={H - 1} rx={8} fill="none" stroke="var(--hairline)" />
        {r.points.map((p, i) => (
          <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={2.6} fill={color(p.c)}
            fillOpacity={focus === null || focus === p.c ? 0.7 : 0.08} />
        ))}
      </svg>
      <div className="legend" role="group" aria-label="Groups">
        {r.groups.map((g) => (
          <button key={g.id} type="button" className="legend-item" aria-pressed={focus === g.id}
            onMouseEnter={() => setFocus(g.id)} onMouseLeave={() => setFocus(null)}
            onFocus={() => setFocus(g.id)} onBlur={() => setFocus(null)}>
            <Dot g={g.id} /> Group {g.id + 1} <span className="muted">{(100 * g.share).toFixed(0)}%</span>
          </button>
        ))}
      </div>
    </div>
  );
}

export default function ClusterExplorer({ datasetId, target, exclude, task }: { datasetId: string; target: string; exclude: string[]; task: "classification" | "regression" }) {
  const [r, setR] = useState<Result | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [focus, setFocus] = useState<number | null>(null);

  async function find(k: number | null) {
    setBusy(true);
    setError(null);
    try {
      const q = new URLSearchParams({ target, task });
      exclude.forEach((c) => q.append("exclude", c));
      if (k) q.set("k", String(k));
      setR(await api.get<Result>(`/api/datasets/${datasetId}/clusters?${q}`));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel stack" aria-label="Groups in your data">
      <div className="spread">
        <div>
          <h2>Groups in your data</h2>
          <p className="muted">Rows that are alike, found without looking at “{target}” (k-means), and {task === "regression"
            ? `the average “${target}” in each group` : "how often each outcome occurs in each group"}. For exploring only: the models don't use the groups.</p>
        </div>
        {!r && <Button onClick={() => find(null)} busy={busy}>Look for groups</Button>}
      </div>
      <ErrorNote message={error} />
      {r && (
        <>
          <div className="row">
            <label className="row small" style={{ gap: 6 }}>Number of groups
              <select className="input" style={{ width: "auto" }} value={r.chosen === "you" ? r.k : 0} disabled={busy}
                onChange={(e) => find(Number(e.target.value) || null)}>
                <option value={0}>Best fit{r.chosen === "silhouette" ? ` (${r.k})` : ""}</option>
                {[2, 3, 4, 5, 6, 7, 8].map((k) => <option key={k} value={k}>{k}</option>)}
              </select>
            </label>
            {busy && <span className="muted small">Grouping…</span>}
          </div>
          <p className="small">
            {r.k} groups in {r.rows.toLocaleString()} rows{r.rows < r.total_rows ? ` (a random sample of ${r.total_rows.toLocaleString()})` : ""}.
            {" "}Silhouette {r.silhouette.toFixed(2)}: {SEPARATION[r.separation]}
          </p>
          <div className="cluster-layout">
            <div className="stack" style={{ gap: 6 }}>
              <GroupMap r={r} focus={focus} setFocus={setFocus} />
              <p className="muted small">Each dot is a row; nearby dots are similar rows. The map flattens the data to
                two dimensions (PCA) and keeps {(100 * r.variance_shown).toFixed(0)}% of the differences between rows,
                so groups that overlap here can still be apart in the data.</p>
            </div>
            <ol className="cluster-groups">
              {r.groups.map((g) => {
                const shifts = (g.outcomes ?? []).map((o) => ({ ...o, d: o.share - o.overall }))
                  .sort((a, b) => Math.abs(b.d) - Math.abs(a.d)).slice(0, 2);
                return (
                  <li key={g.id} className={focus === g.id ? "focus" : ""}
                    onMouseEnter={() => setFocus(g.id)} onMouseLeave={() => setFocus(null)}>
                    <h3><Dot g={g.id} /> Group {g.id + 1}
                      <span className="muted small">{g.size.toLocaleString()} rows ({(100 * g.share).toFixed(0)}%)</span></h3>
                    <ul className="small">
                      {g.traits.slice(0, 3).map((t) => <li key={t.column}>{t.text}</li>)}
                    </ul>
                    {g.target_numbers && (
                      <p className="small">“{target}”: <strong>{fmtNumber(g.target_numbers.mean)}</strong> on average here vs {fmtNumber(g.target_numbers.overall_mean)} overall
                        {" "}(median {fmtNumber(g.target_numbers.median)} vs {fmtNumber(g.target_numbers.overall_median)})</p>
                    )}
                    {shifts.length > 0 && (
                      <p className="small">{shifts.map((o, i) => (
                        <span key={o.value}>{i > 0 && "; "}“{target}” = {o.value}: <strong>{(100 * o.share).toFixed(0)}%</strong> here vs {(100 * o.overall).toFixed(0)}% overall</span>
                      ))}</p>
                    )}
                  </li>
                );
              })}
            </ol>
          </div>
          <details className="small">
            <summary>How the groups were found</summary>
            <p>Grouped on {r.columns.length} column{r.columns.length === 1 ? "" : "s"}: {r.columns.map((c) => `“${c}”`).join(", ")}.
              {r.skipped.length > 0 && <> Left out as IDs, free text, dates or single values: {r.skipped.map((c) => `“${c}”`).join(", ")}.</>}
              {exclude.length > 0 && <> Also left out: {exclude.map((c) => `“${c}”`).join(", ")} (other columns to predict, or left out by your fixes).</>}
              {" "}Numbers are standardised and categories one-hot encoded. The best fit is the number of groups with
              the highest silhouette, which measures how much closer rows are to their own group than to the next one:
              {" "}{r.scores.map((s) => `${s.k}: ${s.silhouette.toFixed(2)}`).join(", ")}.</p>
          </details>
        </>
      )}
    </section>
  );
}
