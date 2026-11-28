import { memo, useMemo } from "react";
import type { TrialEvent } from "../types";

// A loss landscape seen from above: contour lines around a few basins. During a run every trial lands on it
// as a point of light, nearer a basin's floor the better it scored. Decorative; hidden from assistive tech.

const W = 1600;
const H = 1000;
const BASINS = [
  { x: 1120, y: 360, rx: 1.0, ry: 0.62, rot: -0.35, rings: 11 },
  { x: 420, y: 700, rx: 0.8, ry: 0.55, rot: 0.5, rings: 8 },
  { x: 1320, y: 860, rx: 0.6, ry: 0.4, rot: 0.1, rings: 6 },
];

function ring(b: (typeof BASINS)[number], r: number, seed: number): string {
  const pts: string[] = [];
  const n = 72;
  for (let i = 0; i <= n; i++) {
    const t = (i / n) * Math.PI * 2;
    const wobble = 1 + 0.07 * Math.sin(3 * t + seed) + 0.04 * Math.sin(5 * t + seed * 1.7) + 0.02 * Math.cos(9 * t);
    const x0 = Math.cos(t) * r * b.rx * wobble;
    const y0 = Math.sin(t) * r * b.ry * wobble;
    const x = b.x + x0 * Math.cos(b.rot) - y0 * Math.sin(b.rot);
    const y = b.y + x0 * Math.sin(b.rot) + y0 * Math.cos(b.rot);
    pts.push(`${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`);
  }
  return pts.join("") + "Z";
}

function hash(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return (h >>> 0) / 4294967296;
}

interface Props {
  trials: TrialEvent[];
  better: "higher" | "lower";
}

function Backdrop({ trials, better }: Props) {
  const contours = useMemo(
    () =>
      BASINS.flatMap((b, bi) =>
        Array.from({ length: b.rings }, (_, k) => ({
          d: ring(b, 40 + k * 46 + k * k * 2.2, bi * 2.1 + k * 0.35),
          major: k % 4 === 3,
        })),
      ),
    [],
  );

  const points = useMemo(() => {
    if (!trials.length) return [];
    const scores = trials.map((t) => t.score).filter((s) => Number.isFinite(s));
    const lo = Math.min(...scores);
    const hi = Math.max(...scores);
    const span = hi - lo || 1;
    const main = BASINS[0];
    return trials.map((t, i) => {
      const quality = Number.isFinite(t.score) ? (better === "higher" ? t.score - lo : hi - t.score) / span : 0;
      const angle = hash(t.model) * Math.PI * 2 + hash(String(t.number)) * 0.9; // each model family has a slope
      const r = 30 + (1 - quality) * 420;
      const x0 = Math.cos(angle) * r * main.rx;
      const y0 = Math.sin(angle) * r * main.ry;
      return {
        key: `${t.arm}-${t.number}`,
        x: main.x + x0 * Math.cos(main.rot) - y0 * Math.sin(main.rot),
        y: main.y + x0 * Math.sin(main.rot) + y0 * Math.cos(main.rot),
        size: 3 + quality * 5,
        isNew: i >= trials.length - 3,
      };
    });
  }, [trials, better]);

  return (
    <div className="backdrop" aria-hidden="true">
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="xMidYMid slice">
        {contours.map((c, i) => (
          <path key={i} d={c.d} className={c.major ? "contour major" : "contour"} />
        ))}
        {points.map((p) => (
          <g key={p.key} transform={`translate(${p.x} ${p.y})`}>
            <circle r={p.size * 3} className="halo" />
            <circle r={p.size} className={p.isNew ? "trial new" : "trial"} style={{ transformOrigin: "0 0" }} />
          </g>
        ))}
      </svg>
    </div>
  );
}

export default memo(Backdrop);
