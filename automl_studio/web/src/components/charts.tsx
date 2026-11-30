import { useMemo, useRef, useState } from "react";
import type { TrialEvent } from "../types";
import { family, Marker, sortFamilies, Swatch } from "./families";
import { fmtMetric, fmtNumber, LOWER_IS_BETTER, METRIC_NAMES } from "./ui";

// Thin marks, recessive grid, hover tooltips on every mark. Text uses text tokens. Trials are coloured and
// shaped by model family (families.tsx); single-series charts use --series.

interface Tip {
  x: number;
  y: number;
  text: string;
}

function useTip() {
  const [tip, setTip] = useState<Tip | null>(null);
  const node = tip ? (
    <div className="tip" style={{ left: tip.x, top: tip.y }} role="status">
      {tip.text}
    </div>
  ) : null;
  return { tip: node, setTip };
}

function ticks(lo: number, hi: number, n = 4): number[] {
  if (!(hi > lo)) return [lo];
  const step = Math.pow(10, Math.floor(Math.log10((hi - lo) / n)));
  const nice = [1, 2, 2.5, 5, 10].map((m) => m * step).find((s) => (hi - lo) / s <= n) ?? step * 10;
  const out = [];
  for (let v = Math.ceil(lo / nice) * nice; v <= hi + 1e-9; v += nice) out.push(+v.toFixed(10));
  return out;
}

/** Score of every trial over time, with the best-so-far line. */
export function TrialChart({ trials, metric, budget }: { trials: TrialEvent[]; metric: string; budget: number }) {
  const ref = useRef<HTMLDivElement>(null);
  const { tip, setTip } = useTip();
  const [focus, setFocus] = useState<string | null>(null);
  const W = 720, H = 260, L = 52, R = 16, T = 14, B = 34;
  const lower = LOWER_IS_BETTER.has(metric);
  const data = trials.filter((t) => Number.isFinite(t.score));
  const { x, y, best, yt, xt } = useMemo(() => {
    const scores = data.map((d) => d.score);
    let lo = scores.length ? Math.min(...scores) : 0;
    let hi = scores.length ? Math.max(...scores) : 1;
    if (!lower && hi <= 1 && lo > 0.4) lo = Math.max(0.4, lo - 0.02);
    const pad = (hi - lo) * 0.08 || 0.01;
    lo -= pad;
    hi += pad;
    const xmax = Math.max(budget, ...data.map((d) => d.elapsed), 1);
    const x = (v: number) => L + (v / xmax) * (W - L - R);
    const y = (v: number) => T + (lower ? (v - lo) / (hi - lo) : (hi - v) / (hi - lo)) * (H - T - B);
    let run: number | null = null;
    const best: [number, number][] = [];
    for (const d of [...data].sort((a, b) => a.elapsed - b.elapsed)) {
      if (d.feasible && (run === null || (lower ? d.score < run : d.score > run))) {
        if (run !== null) best.push([d.elapsed, run]);
        run = d.score;
        best.push([d.elapsed, run]);
      }
    }
    if (run !== null) best.push([Math.max(...data.map((d) => d.elapsed)), run]);
    return { x, y, best, yt: ticks(lo, hi), xt: ticks(0, xmax) };
  }, [data, budget, lower]);

  const families = sortFamilies(data.map((d) => d.model));
  const counts: Record<string, number> = {};
  data.forEach((d) => { counts[d.model] = (counts[d.model] ?? 0) + 1; });

  const place = (e: React.MouseEvent, text: string) => {
    const box = ref.current!.getBoundingClientRect();
    setTip({ x: e.clientX - box.left, y: e.clientY - box.top, text });
  };

  return (
    <div className="chart" ref={ref} onMouseLeave={() => setTip(null)}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${METRIC_NAMES[metric] ?? metric} of each trial over time`}>
        <g className="grid">
          {yt.map((v) => <line key={v} x1={L} x2={W - R} y1={y(v)} y2={y(v)} />)}
        </g>
        <g className="axis">
          {yt.map((v) => <text key={v} x={L - 8} y={y(v) + 4} textAnchor="end">{fmtMetric(metric, v)}</text>)}
          {xt.map((v) => <text key={v} x={x(v)} y={H - 10} textAnchor="middle">{Math.round(v)} s</text>)}
        </g>
        {best.length > 1 && (
          <path d={best.map(([a, b], i) => `${i ? "L" : "M"}${x(a)},${y(b)}`).join("")} fill="none"
            stroke="var(--ink-2)" strokeWidth={2} strokeLinejoin="round" />
        )}
        {data.map((d) => (
          <g key={`${d.arm}-${d.split ?? 0}-${d.number}`}>
            <Marker model={d.model} x={x(d.elapsed)} y={y(d.score)} r={5} hollow={!d.feasible}
              opacity={focus && focus !== d.model ? 0.15 : d.feasible ? 0.95 : 0.85} />
            <circle cx={x(d.elapsed)} cy={y(d.score)} r={11} fill="transparent"
              onMouseMove={(e) => place(e, `#${d.number} ${family(d.model).label}: ${fmtMetric(metric, d.score)}${d.feasible ? "" : " (breaks a limit)"}`)} />
          </g>
        ))}
      </svg>
      <div className="legend" aria-label="Model families">
        {families.map((m) => (
          <button key={m} className="legend-item" aria-pressed={focus === m} onMouseEnter={() => setFocus(m)}
            onMouseLeave={() => setFocus(null)} onFocus={() => setFocus(m)} onBlur={() => setFocus(null)}>
            <Swatch model={m} />{family(m).label} <span className="muted">{counts[m]}</span>
          </button>
        ))}
        <span><svg width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="4.4" fill="none" stroke="var(--ink-3)" strokeWidth="1.6" /></svg>Hollow: breaks a size or speed limit</span>
        <span><svg width="18" height="12" aria-hidden="true"><path d="M1 6h16" stroke="var(--ink-2)" strokeWidth="2" /></svg>Best so far</span>
      </div>
      {tip}
    </div>
  );
}

/** Horizontal bars with direct value labels (HTML, so text stays readable on phones). */
export function BarList({ items, format, label }: { items: { name: string; value: number; note?: string }[];
  format: (v: number) => string; label: string }) {
  const max = Math.max(...items.map((i) => Math.max(i.value, 0)), 1e-12);
  return (
    <div className="bars" role="list" aria-label={label}>
      {items.map((it) => {
        const text = `${it.name}: ${format(it.value)}${it.note ? ` ${it.note}` : ""}`;
        return (
          <div key={it.name} role="listitem" title={text} style={{ display: "contents" }}>
            <span className="name">{it.name}</span>
            <span className="track">
              <span className="bar" style={{ width: `calc(${(100 * Math.max(it.value, 0)) / max}% - 64px)` }} />
              <span className="v">{format(it.value)}</span>
            </span>
          </div>
        );
      })}
    </div>
  );
}

/** Confusion matrix: one hue from light to dark, counts printed in every cell. */
export function Confusion({ matrix, classes }: { matrix: number[][]; classes: string[] }) {
  const ref = useRef<HTMLDivElement>(null);
  const { tip, setTip } = useTip();
  const n = classes.length;
  if (n > 12) return <p className="muted small">The confusion matrix is shown for up to 12 classes.</p>;
  const cell = Math.min(64, Math.floor(420 / n)), L = 120, T = 30;
  const max = Math.max(...matrix.flat(), 1);
  const W = L + n * cell + 4, H = T + n * cell + 34;
  return (
    <div className="chart" ref={ref} onMouseLeave={() => setTip(null)} style={{ maxWidth: W + 40 }}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Confusion matrix: rows are true outcomes, columns are predictions">
        <text className="lbl" x={L + (n * cell) / 2} y={14} textAnchor="middle">Predicted</text>
        {classes.map((c, j) => (
          <text key={`c${c}`} className="lbl" x={L + j * cell + cell / 2} y={T - 4} textAnchor="middle">{c.slice(0, 8)}</text>
        ))}
        {matrix.map((row, i) => (
          <g key={i}>
            <text className="lbl" x={L - 8} y={T + i * cell + cell / 2 + 4} textAnchor="end">{classes[i].slice(0, 14)}</text>
            {row.map((v, j) => {
              const t = v / max;
              return (
                <g key={j}>
                  <rect x={L + j * cell + 1} y={T + i * cell + 1} width={cell - 2} height={cell - 2} rx={4}
                    fill="var(--series)" fillOpacity={0.08 + 0.85 * t} />
                  <text x={L + j * cell + cell / 2} y={T + i * cell + cell / 2 + 4} textAnchor="middle"
                    className="val" style={{ fill: t > 0.55 ? "var(--chart-surface)" : "var(--ink)" }}>{v}</text>
                  <rect x={L + j * cell} y={T + i * cell} width={cell} height={cell} fill="transparent"
                    onMouseMove={(e) => {
                      const box = ref.current!.getBoundingClientRect();
                      setTip({ x: e.clientX - box.left, y: e.clientY - box.top, text: `True ${classes[i]}, predicted ${classes[j]}: ${v}` });
                    }} />
                </g>
              );
            })}
          </g>
        ))}
        <text className="lbl" x={L - 8} y={H - 8} textAnchor="end">True outcome ↓</text>
      </svg>
      {tip}
    </div>
  );
}

/** Test score of each plan with its 95% interval, on one shared axis. */
export function ArmCompare({ arms, metric }: { arms: { title: string; value: number; ci: [number | null, number | null] }[]; metric: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const { tip, setTip } = useTip();
  const vals = arms.flatMap((a) => [a.ci[0], a.ci[1], a.value]).filter((v): v is number => Number.isFinite(v));
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = (hi - lo) * 0.1 || 0.01;
  lo -= pad; hi += pad;
  const W = 640, L = 170, R = 20, rowH = 40, H = arms.length * rowH + 30;
  const x = (v: number) => L + ((v - lo) / (hi - lo)) * (W - L - R);
  return (
    <div className="chart" ref={ref} onMouseLeave={() => setTip(null)}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Test ${METRIC_NAMES[metric] ?? metric} of each plan with 95% intervals`}>
        <g className="grid">{ticks(lo, hi).map((v) => <line key={v} x1={x(v)} x2={x(v)} y1={4} y2={H - 26} />)}</g>
        <g className="axis">{ticks(lo, hi).map((v) => <text key={v} x={x(v)} y={H - 8} textAnchor="middle">{v.toFixed(3)}</text>)}</g>
        {arms.map((a, i) => {
          const y = i * rowH + 22;
          const [cLo, cHi] = a.ci;
          const hasCi = cLo != null && cHi != null;  // too few rows of a class for an interval
          return (
            <g key={i}>
              <text className="lbl" x={L - 12} y={y + 4} textAnchor="end">{a.title.slice(0, 24)}</text>
              {hasCi && <line x1={x(cLo)} x2={x(cHi)} y1={y} y2={y} stroke="var(--series)" strokeWidth={2} strokeLinecap="round" />}
              <circle cx={x(a.value)} cy={y} r={6} fill="var(--series)" stroke="var(--chart-surface)" strokeWidth={2} />
              <rect x={L} y={y - 14} width={W - L} height={28} fill="transparent"
                onMouseMove={(e) => {
                  const box = ref.current!.getBoundingClientRect();
                  setTip({ x: e.clientX - box.left, y: e.clientY - box.top,
                    text: `${a.title}: ${fmtMetric(metric, a.value)}` + (hasCi ? ` (95% CI ${fmtMetric(metric, cLo)}–${fmtMetric(metric, cHi)})` : " (no interval: too few rows of some class)") });
                }} />
            </g>
          );
        })}
      </svg>
      {tip}
    </div>
  );
}

/** How a numeric target's values are spread: one bar per bin, hover for the range and count. */
export function Histogram({ counts, edges, label }: { counts: number[]; edges: number[]; label: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const { tip, setTip } = useTip();
  const W = 640, H = 170, L = 8, R = 8, T = 8, B = 26;
  const max = Math.max(...counts, 1);
  const bw = (W - L - R) / counts.length;
  return (
    <div className="chart" ref={ref} onMouseLeave={() => setTip(null)}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
        {counts.map((c, i) => {
          const h = ((H - T - B) * c) / max;
          return (
            <g key={i}>
              <rect x={L + i * bw + 1} y={H - B - h} width={Math.max(1, bw - 2)} height={h} rx={2} fill="var(--series)" />
              <rect x={L + i * bw} y={T} width={bw} height={H - T - B} fill="transparent"
                onMouseMove={(e) => {
                  const box = ref.current!.getBoundingClientRect();
                  setTip({ x: e.clientX - box.left, y: e.clientY - box.top,
                    text: `${fmtNumber(edges[i])} to ${fmtNumber(edges[i + 1])}: ${c.toLocaleString()} rows` });
                }} />
            </g>
          );
        })}
        <line x1={L} x2={W - R} y1={H - B} y2={H - B} stroke="var(--hairline)" />
        <g className="axis">
          <text x={L} y={H - 8} textAnchor="start">{fmtNumber(edges[0])}</text>
          <text x={W / 2} y={H - 8} textAnchor="middle">{fmtNumber((edges[0] + edges[edges.length - 1]) / 2)}</text>
          <text x={W - R} y={H - 8} textAnchor="end">{fmtNumber(edges[edges.length - 1])}</text>
        </g>
      </svg>
      {tip}
    </div>
  );
}

/** Predicted against actual values on the test rows, with the line where they are equal. */
export function PredictedActual({ actual, predicted, target }: { actual: number[]; predicted: number[]; target: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const { tip, setTip } = useTip();
  const W = 520, H = 380, L = 64, R = 14, T = 12, B = 42;
  const { lo, hi, t } = useMemo(() => {
    const all = [...actual, ...predicted];
    let lo = Math.min(...all), hi = Math.max(...all);
    const pad = (hi - lo) * 0.04 || 1;
    lo -= pad;
    hi += pad;
    return { lo, hi, t: ticks(lo, hi, 4) };
  }, [actual, predicted]);
  const x = (v: number) => L + ((v - lo) / (hi - lo)) * (W - L - R);
  const y = (v: number) => T + ((hi - v) / (hi - lo)) * (H - T - B);
  return (
    <div className="chart" ref={ref} onMouseLeave={() => setTip(null)} style={{ maxWidth: W + 40 }}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img"
        aria-label={`Predicted against actual “${target}” for ${actual.length} test rows; points on the diagonal are exact`}>
        <g className="grid">
          {t.map((v) => <line key={`h${v}`} x1={L} x2={W - R} y1={y(v)} y2={y(v)} />)}
          {t.map((v) => <line key={`v${v}`} x1={x(v)} x2={x(v)} y1={T} y2={H - B} />)}
        </g>
        <g className="axis">
          {t.map((v) => <text key={`y${v}`} x={L - 8} y={y(v) + 4} textAnchor="end">{fmtNumber(v)}</text>)}
          {t.map((v) => <text key={`x${v}`} x={x(v)} y={H - B + 16} textAnchor="middle">{fmtNumber(v)}</text>)}
          <text x={L + (W - L - R) / 2} y={H - 6} textAnchor="middle">Actual</text>
          <text x={14} y={T + (H - T - B) / 2} textAnchor="middle" transform={`rotate(-90 14 ${T + (H - T - B) / 2})`}>Predicted</text>
        </g>
        <line x1={x(lo)} y1={y(lo)} x2={x(hi)} y2={y(hi)} stroke="var(--ink-3)" strokeDasharray="4 4" strokeWidth={1.5} />
        {actual.map((a, i) => (
          <circle key={i} cx={x(a)} cy={y(predicted[i])} r={3} fill="var(--series)" fillOpacity={0.45}
            onMouseMove={(e) => {
              const box = ref.current!.getBoundingClientRect();
              setTip({ x: e.clientX - box.left, y: e.clientY - box.top,
                text: `Actual ${fmtNumber(a)}, predicted ${fmtNumber(predicted[i])} (off by ${fmtNumber(Math.abs(predicted[i] - a))})` });
            }} />
        ))}
      </svg>
      <div className="legend">
        <span><svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4" fill="var(--series)" fillOpacity={0.6} /></svg>One test row</span>
        <span><svg width="18" height="12" aria-hidden="true"><path d="M1 6h16" stroke="var(--ink-3)" strokeWidth="1.5" strokeDasharray="4 3" /></svg>Exact predictions</span>
      </div>
      {tip}
    </div>
  );
}
