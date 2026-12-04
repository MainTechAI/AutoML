import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { family, Marker } from "./families";
import { fmtMetric, METRIC_NAMES } from "./ui";
import type { Composition as Comp, CompositionModel } from "../types";

// "How the final model is built": the models the final model uses, from left to right. The trials that take part,
// the stacked models (a level-2 model on some trials' predictions) with a line from every trial each reads, and the
// final model, with a line from every member of its blend whose thickness is the member's weight. Hovering, focusing
// or clicking a model marks its lines and the models at their other ends; the same is written out as a list, which
// is what a phone shows. Data: automl_v2 composition, stored with the results (missing in older results).

export const COMPOSITION_ID = "final-model";

const LEVEL2: Record<string, string> = { logreg: "a logistic regression", ridge: "a ridge regression", lightgbm: "LightGBM" };
const LEVEL2_SHORT: Record<string, string> = { logreg: "logistic regression", ridge: "ridge regression", lightgbm: "LightGBM" };

/** "a logistic regression on the predictions of 8 models": what a stacked model's level-2 model reads. */
export function stackReads(level2: string | null | undefined, n: number, withColumns: boolean): string {
  const what = level2 ? LEVEL2[level2] ?? level2 : "a level-2 model";
  return `${what} on ${withColumns ? "the table's columns and " : ""}the predictions of ${n} model${n === 1 ? "" : "s"}`;
}

/** The level-2 model of a stacked model's family (stack_logreg, stack_lgbm, stack_ridge). */
export function level2Of(stackFamily: string): string | null {
  return ({ stack_logreg: "logreg", stack_ridge: "ridge", stack_lgbm: "lightgbm" } as Record<string, string>)[stackFamily] ?? null;
}

const pct = (w: number) => `${w >= 0.995 ? 100 : w < 0.005 ? "<1" : Math.round(100 * w)}%`;
const fit = (s: string, n: number) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);
const who = (m: CompositionModel) => (m.stacked ? family(m.family).label : `${family(m.family).label}, trial ${m.trial}`);

interface Node { key: string; m: CompositionModel | null; x: number; y: number; w: number; h: number }
interface Edge { from: string; to: string; weight: number | null }

const NODE_H = 62, GAP = 12, BASE_W = 250, STACK_W = 250, FINAL_W = 236, PAD = 6;

function layout(c: Comp) {
  const bases = c.models.filter((m) => !m.stacked);
  const stacks = c.models.filter((m) => m.stacked);
  const k = (t: number) => `t${t}`;
  const x1 = stacks.length ? 344 : 0, x2 = stacks.length ? 700 : 420;  // the stack and the final columns
  const nodes: Node[] = bases.map((m, i) => ({ key: k(m.trial), m, x: PAD, y: PAD + i * (NODE_H + GAP), w: BASE_W, h: NODE_H }));
  const at = new Map(nodes.map((n) => [n.key, n]));
  // a stacked model sits level with the trials it reads, below the one before it
  let floor = PAD;
  for (const m of stacks) {
    const ys = m.reads.map((t) => at.get(k(t))?.y).filter((y): y is number => y !== undefined);
    const want = ys.length ? (Math.min(...ys) + Math.max(...ys)) / 2 : floor;
    const y = Math.max(floor, want);
    const n = { key: k(m.trial), m, x: x1 + PAD, y, w: STACK_W, h: NODE_H };
    nodes.push(n);
    at.set(n.key, n);
    floor = y + NODE_H + GAP;
  }
  const bottom = Math.max(...nodes.map((n) => n.y + n.h));
  const final: Node = { key: "final", m: null, x: x2 + PAD, y: Math.max(PAD, (PAD + bottom) / 2 - 40), w: FINAL_W, h: 80 };
  nodes.push(final);
  const edges: Edge[] = [];
  for (const m of stacks) for (const t of m.reads) if (at.has(k(t))) edges.push({ from: k(t), to: k(m.trial), weight: null });
  for (const f of c.final) edges.push({ from: k(f.trial), to: "final", weight: f.weight });
  return { nodes, edges, at: new Map(nodes.map((n) => [n.key, n])), width: x2 + FINAL_W + 2 * PAD, height: Math.max(bottom, final.y + final.h) + PAD };
}

function NodeBox({ n, metric, final, state, onEnter, onLeave, onPick, pinned }: {
  n: Node; metric: string; final: { size: number; score: number | null };
  state: "on" | "off" | "plain"; onEnter: () => void; onLeave: () => void; onPick: () => void; pinned: boolean;
}) {
  const m = n.m;
  const name = METRIC_NAMES[metric] ?? metric;
  const lines = m
    ? [m.stacked ? family(m.family).label : `${family(m.family).label} · trial ${m.trial}`,
      m.stacked ? `${LEVEL2_SHORT[m.level2 ?? ""] ?? "level-2 model"} on ${m.reads.length} models${m.with_columns ? " + the columns" : ""}` : m.config,
      `${name} ${fmtMetric(metric, m.score)} (cross-validated)`]
    : ["The model you get", final.size === 1 ? "made of one stacked model" : `a blend of ${final.size} models`,
      final.score === null ? "" : `${name} ${fmtMetric(metric, final.score)} (cross-validated)`];
  const label = m
    ? `${who(m)}${m.stacked ? `: ${stackReads(m.level2, m.reads.length, m.with_columns)}` : ` (${m.config})`}. ${lines[2]}.`
      + (m.weight > 0 ? ` ${pct(m.weight)} of the final blend.` : " Read by a stacked model only.")
    : `${lines[0]}: ${lines[1]}. ${lines[2]}.`;
  const text = n.x + (m ? 30 : 14);
  return (
    <g className={`compo-node${m ? "" : " final"}`} data-state={state} tabIndex={0} role="button" aria-pressed={pinned} aria-label={label}
      onMouseEnter={onEnter} onMouseLeave={onLeave} onFocus={onEnter} onBlur={onLeave} onClick={onPick}
      onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(); } }}>
      <title>{label}</title>
      <rect x={n.x} y={n.y} width={n.w} height={n.h} rx={12} />
      {m && <Marker model={m.family} x={n.x + 16} y={n.y + 17} r={5} />}
      <text x={text} y={n.y + 21} className="compo-title">{fit(lines[0], m ? 30 : 26)}</text>
      <text x={m ? n.x + 14 : text} y={n.y + 39} className="compo-sub">{fit(lines[1], m ? 40 : 36)}</text>
      <text x={m ? n.x + 14 : text} y={n.y + (m ? 55 : 58)} className="compo-sub">{fit(lines[2], m ? 40 : 36)}</text>
    </g>
  );
}

/** The same graph in words: the final blend's members, each stacked one with the trials it reads. */
function InWords({ c, metric, byTrial }: { c: Comp; metric: string; byTrial: Map<number, CompositionModel> }) {
  const name = METRIC_NAMES[metric] ?? metric;
  const item = (m: CompositionModel) => <>{who(m)} <span className="muted">({m.stacked ? stackReads(m.level2, m.reads.length, m.with_columns) : m.config}; {name} {fmtMetric(metric, m.score)})</span></>;
  return (
    <ul className="compo-words">
      <li><strong>The model you get</strong>: {c.final.length === 1 ? "made of one stacked model" : `a blend of ${c.final.length} models`}{c.score !== null ? <>, {name} {fmtMetric(metric, c.score)} (cross-validated)</> : null}.
        <ul>
          {c.final.map((f) => {
            const m = byTrial.get(f.trial);
            if (!m) return null;
            return (
              <li key={f.trial}><strong>{pct(f.weight)}</strong> {item(m)}
                {m.stacked && m.reads.length > 0 && (
                  <ul>{m.reads.map((t) => { const b = byTrial.get(t); return b ? <li key={t}>reads {item(b)}</li> : null; })}</ul>
                )}
              </li>
            );
          })}
        </ul>
      </li>
    </ul>
  );
}

export default function Composition({ c, focus }: { c: Comp | null | undefined; focus?: { trial: number; n: number } | null }) {
  const [hover, setHover] = useState<string | null>(null);
  const [pinned, setPinned] = useState<string | null>(null);
  const [words, setWords] = useState(false);
  const ref = useRef<HTMLElement>(null);
  const g = useMemo(() => (c && c.kind !== "single" ? layout(c) : null), [c]);
  const byTrial = useMemo(() => new Map((c?.models ?? []).map((m) => [m.trial, m])), [c]);
  const seen = useRef(focus?.n);  // a request made before this diagram was shown (another plan's) is not for it
  useEffect(() => {  // a link from elsewhere on the page (the Rashomon card): mark that model and show the diagram
    if (!focus || focus.n === seen.current) return;
    seen.current = focus.n;
    setPinned(Number.isFinite(focus.trial) ? `t${focus.trial}` : null);
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    ref.current?.scrollIntoView({ block: "start", behavior: reduce ? "auto" : "smooth" });
  }, [focus]);
  if (!c) return null;
  const metric = c.metric;
  const name = METRIC_NAMES[metric] ?? metric;
  if (c.kind === "single" || !g) {
    const m = c.models[0];
    return (
      <section className="panel stack" id={COMPOSITION_ID} ref={ref} aria-label="How the final model is built">
        <h2>How the final model is built</h2>
        <p className="small">It is a single model, nothing is combined: {m ? <>{who(m)} ({m.config}), with a cross-validated {name} of {fmtMetric(metric, m.score)}.</> : "the best one the search found."}</p>
      </section>
    );
  }
  const active = hover ?? pinned;
  const near = new Set<string>();
  if (active) {
    near.add(active);
    for (const e of g.edges) {
      if (e.from === active) near.add(e.to);
      if (e.to === active) near.add(e.from);
    }
  }
  const stacks = c.models.filter((m) => m.stacked).length;
  const path = (e: Edge) => {
    const a = g.at.get(e.from)!, b = g.at.get(e.to)!;
    const x1 = a.x + a.w, y1 = a.y + a.h / 2, x2 = b.x, y2 = b.y + b.h / 2, dx = (x2 - x1) / 2;
    return { d: `M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`, x1, y1 };
  };
  return (
    <section className="panel stack" id={COMPOSITION_ID} ref={ref} aria-label="How the final model is built">
      <div className="spread">
        <h2>How the final model is built</h2>
        <button className="btn quiet compo-toggle" aria-expanded={words} onClick={() => setWords(!words)}>{words ? "Hide the list" : "Show as a list"}</button>
      </div>
      <p className="small">
        A <strong>blend</strong> averages the predictions of several models, each counted with the weight on its line.
        {stacks > 0 && <> A <strong>stacked model</strong> is a second model that learns how best to combine the predictions of the models it reads.</>}
        {" "}Scores are from the search's cross-validation on the training rows.
      </p>
      <figure className="compo" onKeyDown={(e) => { if (e.key === "Escape") setPinned(null); }}>
        <div className="compo-scroll">
          <svg className="compo-svg" viewBox={`0 0 ${g.width} ${g.height}`} style={{ maxWidth: g.width }} role="group"
            aria-label={`The final model: a blend of ${c.final.length} models${stacks ? `, ${stacks} of them stacked` : ""}. Each model is a button that marks its connections.`}>
            <g aria-hidden="true">
              {g.edges.map((e) => {
                const p = path(e);
                const on = active !== null && (e.from === active || e.to === active);
                return (
                  <g key={`${e.from}-${e.to}`} className={`compo-edge${e.weight === null ? " reads" : ""}`} data-state={active === null ? "plain" : on ? "on" : "off"}>
                    <path d={p.d} strokeWidth={e.weight === null ? 1.5 : 1.5 + 11 * e.weight} />
                    {e.weight !== null && <text x={p.x1 + 10} y={p.y1 - 6 - (4 + 11 * e.weight) / 2} className="compo-weight">{pct(e.weight)}</text>}
                  </g>
                );
              })}
            </g>
            {g.nodes.map((n) => (
              <NodeBox key={n.key} n={n} metric={metric} final={{ size: c.final.length, score: c.score }} pinned={pinned === n.key}
                state={active === null ? "plain" : near.has(n.key) ? "on" : "off"}
                onEnter={() => setHover(n.key)} onLeave={() => setHover(null)} onPick={() => setPinned(pinned === n.key ? null : n.key)} />
            ))}
          </svg>
        </div>
        <figcaption className="muted small">Hover over, tab to or tap a model to mark its lines. Line thickness and the percentage show each model's share of the blend{stacks ? "; thin grey lines show what a stacked model reads" : ""}.</figcaption>
      </figure>
      <div className={`compo-list${words ? "" : " closed"}`}>
        <InWords c={c} metric={metric} byTrial={byTrial} />
      </div>
    </section>
  );
}

/** "XGBoost #42, Logistic regression #17 and 6 more": the trials a stacked model reads, collapsed after a few. */
export function ReadsList({ reads, shown = 3 }: { reads: { trial: number; family: string }[]; shown?: number }) {
  const [all, setAll] = useState(false);
  const list = all ? reads : reads.slice(0, shown);
  return (
    <>
      {list.map((r, i) => (
        <Fragment key={r.trial}>{i > 0 ? (i === list.length - 1 && all ? " and " : ", ") : ""}{family(r.family).label} #{r.trial}</Fragment>
      ))}
      {reads.length > shown && (
        <>{all ? " " : " and "}<button className="linkish" aria-expanded={all} onClick={() => setAll(!all)}>{all ? "show fewer" : `${reads.length - shown} more`}</button></>
      )}
    </>
  );
}
