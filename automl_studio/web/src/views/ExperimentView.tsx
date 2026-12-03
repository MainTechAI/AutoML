import { ArmCompare } from "../components/charts";
import { Button, fmtMetric, Head, LOWER_IS_BETTER, METRIC_NAMES } from "../components/ui";
import type { ExperimentResult, Plan } from "../types";

/** One sentence per plan compared with the first one. */
function verdict(res: ExperimentResult): string {
  return res.comparisons.map((c) => compareSentence(res, c)).join(" ");
}

function compareSentence(res: ExperimentResult, c: ExperimentResult["comparisons"][number]): string {
  if (c.p_holm === null || c.difference === null)
    return `Not enough splits where “${res.arms[c.arm].title}” and “${res.arms[c.versus].title}” both produced a model (${c.n_pairs}) to compare them. Check the failures below.`;
  const a = res.arms[c.arm].title, b = res.arms[c.versus].title;
  const m = METRIC_NAMES[res.arms[0].metric] ?? res.arms[0].metric;
  const d = Math.abs(c.difference ?? 0).toFixed(3);
  if (!c.significant)
    return `No reliable difference: “${a}” and “${b}” differ by ${d} ${m} on average (p = ${c.p_holm.toFixed(2)}, ${c.wins} splits won, ${c.losses} lost). Pick either, or the cheaper one.`;
  return `“${c.better ? a : b}” is reliably better, by ${d} ${m} on average across ${c.n_pairs} splits (p = ${c.p_holm.toFixed(3)} after correction).`;
}

export default function ExperimentView({ res, trainWinner }: { res: ExperimentResult; trainWinner: (p: Plan) => void }) {
  const m = res.arms[0].metric;
  const best = res.arms[res.best_arm];
  return (
    <>
      <Head title="Experiment result">
        {res.arms.length} plans, each searched and tested on {res.protocol.repeats} × {res.protocol.folds} cross-validation splits of{" "}
        {res.n_rows.toLocaleString()} rows. Intervals and p-values use the corrected resampled t-test, which accounts for the
        splits sharing training rows{LOWER_IS_BETTER.has(m) ? "; lower is better" : ""}.
      </Head>

      <section className="panel stack">
        <h2>Mean test {METRIC_NAMES[m] ?? m} with 95% intervals</h2>
        <ArmCompare metric={m} arms={res.arms.filter((a) => a.mean !== null)
          .map((a) => ({ title: a.title, value: a.mean as number, ci: a.ci as [number, number] }))} />
        <p>{verdict(res)}</p>
      </section>

      <section className="panel stack">
        <h2>Score on every split</h2>
        <div className="tablewrap">
          <table className="data">
            <thead>
              <tr>
                <th scope="col">Plan</th>
                {res.arms[0].scores.map((_, i) => <th key={i} scope="col" className="n">{i + 1}</th>)}
                <th scope="col" className="n">Mean</th><th scope="col" className="n">SD</th>
              </tr>
            </thead>
            <tbody>
              {res.arms.map((a, ai) => (
                <tr key={ai}>
                  <td>{a.title}</td>
                  {a.scores.map((s, i) => <td key={i} className="n">{s === null ? <span className="muted">failed</span> : fmtMetric(m, s)}</td>)}
                  <td className="n"><strong>{a.mean === null ? "—" : fmtMetric(m, a.mean)}</strong></td>
                  <td className="n">{a.std.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {res.arms.filter((a) => a.failures > 0).map((a, i) => (
          <p key={`f${i}`} className="small">“{a.title}” failed on {a.failures} of {a.scores.length} splits (for example, no model met its size or speed limits); those splits are left out of the paired comparison, and count as a class-frequency guess when picking the best plan.</p>
        ))}
        {res.comparisons.filter((c) => c.difference !== null && c.p_holm !== null).map((c, i) => (
          <p key={i} className="small muted">
            {res.arms[c.arm].title} minus {res.arms[c.versus].title}: {c.difference! >= 0 ? "+" : ""}{c.difference!.toFixed(4)}
            {c.ci ? ` (95% CI ${c.ci[0].toFixed(4)} to ${c.ci[1].toFixed(4)})` : ""}, p = {c.p_value!.toFixed(3)}, Holm-corrected {c.p_holm!.toFixed(3)}
            {c.n_pairs < res.protocol.n_splits ? ` (${c.n_pairs} paired splits)` : ""}.
          </p>
        ))}
        <p className="small muted">Test: {res.protocol.test}.</p>
      </section>

      {res.prep_log.length > 0 && <p className="small muted">Before training: {res.prep_log.join("; ")}.</p>}
      <div className="row">
        <Button kind="primary" onClick={() => trainWinner(best.plan)}>Train a model with “{best.title}”</Button>
        <span className="muted small">The experiment compared the plans and kept no model. This opens the plan step for one more search with this plan: as in any single run, 20% of the rows are kept aside to test the model. Those rows took no part in this experiment.</span>
      </div>
    </>
  );
}
