// Model families: one fixed colour + marker shape each (identity follows the family, never its rank).
// A scatter can only keep ~3 hues apart for colour-blind readers, so each shape group uses one of the
// palette's all-pairs-validated triples (light and dark): ● boosting, ■ other tree ensembles,
// ▲ linear / kernel / neighbours, ◆ neural network and stackers. Every family is a unique colour + shape,
// and the legend and tooltips name it, so identity never rests on colour alone.

export type Shape = "circle" | "square" | "triangle" | "diamond" | "plus" | "star" | "hexagon" | "cross" | "pentagon" | "chevron";

export const FAMILIES: Record<string, { label: string; shape: Shape; color: string }> = {
  lightgbm: { label: "LightGBM", shape: "circle", color: "var(--fam-blue)" },
  xgboost: { label: "XGBoost", shape: "circle", color: "var(--fam-orange)" },
  catboost: { label: "CatBoost", shape: "circle", color: "var(--fam-aqua)" },
  hist_gb: { label: "Histogram boosting", shape: "square", color: "var(--fam-yellow)" },
  random_forest: { label: "Random forest", shape: "square", color: "var(--fam-magenta)" },
  extra_trees: { label: "Extra trees", shape: "square", color: "var(--fam-violet)" },
  logreg: { label: "Logistic regression", shape: "triangle", color: "var(--fam-aqua)" },
  svm: { label: "SVM", shape: "triangle", color: "var(--fam-violet)" },  // SVR for regression
  knn: { label: "k-nearest neighbours", shape: "triangle", color: "var(--fam-red)" },
  mlp: { label: "Neural network", shape: "diamond", color: "var(--fam-blue)" },
  stack_logreg: { label: "Stack (logistic)", shape: "diamond", color: "var(--fam-magenta)" },
  stack_lgbm: { label: "Stack (LightGBM)", shape: "diamond", color: "var(--fam-green)" },
  // extra families (opt-in): four more shapes, each with one of the validated colour triples
  decision_tree: { label: "Decision tree", shape: "plus", color: "var(--fam-blue)" },
  adaboost: { label: "AdaBoost", shape: "plus", color: "var(--fam-orange)" },
  bagging: { label: "Bagged trees", shape: "plus", color: "var(--fam-aqua)" },
  lda: { label: "LDA", shape: "star", color: "var(--fam-yellow)" },
  qda: { label: "QDA", shape: "star", color: "var(--fam-magenta)" },
  naive_bayes: { label: "Naive Bayes", shape: "star", color: "var(--fam-violet)" },
  sgd: { label: "Linear (SGD)", shape: "hexagon", color: "var(--fam-aqua)" },
  linear_svc: { label: "Linear SVM", shape: "hexagon", color: "var(--fam-violet)" },
  ridge: { label: "Ridge", shape: "hexagon", color: "var(--fam-red)" },
  gaussian_process: { label: "Gaussian process", shape: "cross", color: "var(--fam-blue)" },
  nearest_centroid: { label: "Nearest centroid", shape: "cross", color: "var(--fam-magenta)" },
  dummy: { label: "Baseline", shape: "cross", color: "var(--fam-green)" },
  // regression-only families reuse the marks of classification-only ones: the two never share a chart
  lasso: { label: "Lasso", shape: "star", color: "var(--fam-yellow)" },
  elastic_net: { label: "Elastic net", shape: "star", color: "var(--fam-magenta)" },
  huber: { label: "Huber", shape: "star", color: "var(--fam-violet)" },
  linear_svr: { label: "Linear SVR", shape: "hexagon", color: "var(--fam-violet)" },
  stack_ridge: { label: "Stack (ridge)", shape: "diamond", color: "var(--fam-magenta)" },
  // neural networks in PyTorch (opt-in): two more shapes, each with a validated colour triple
  torch_mlp: { label: "MLP (PyTorch)", shape: "pentagon", color: "var(--fam-blue)" },
  resnet: { label: "ResNet", shape: "pentagon", color: "var(--fam-orange)" },
  ft_transformer: { label: "FT-Transformer", shape: "pentagon", color: "var(--fam-aqua)" },
  lstm: { label: "LSTM", shape: "chevron", color: "var(--fam-yellow)" },
  gru: { label: "GRU", shape: "chevron", color: "var(--fam-magenta)" },
  cnn1d: { label: "1-D CNN", shape: "chevron", color: "var(--fam-violet)" },
};

const ORDER = Object.keys(FAMILIES);

export function family(model: string) {
  return FAMILIES[model] ?? { label: model, shape: "circle" as Shape, color: "var(--ink-3)" };
}

export function sortFamilies(models: string[]): string[] {
  return [...new Set(models)].sort((a, b) => (ORDER.indexOf(a) + 1 || 99) - (ORDER.indexOf(b) + 1 || 99));
}

/** A marker of the family's shape, centred on (x, y), with a surface ring so overlapping marks stay apart. */
export function Marker({ model, x, y, r = 5, hollow = false, opacity = 1 }: {
  model: string; x: number; y: number; r?: number; hollow?: boolean; opacity?: number;
}) {
  const f = family(model);
  const paint = hollow
    ? { fill: "none", stroke: f.color, strokeWidth: 1.6 }
    : { fill: f.color, stroke: "var(--chart-surface)", strokeWidth: 1.5 };
  const common = { ...paint, opacity };
  if (f.shape === "square") {
    const s = r * 0.9;
    return <rect x={x - s} y={y - s} width={2 * s} height={2 * s} rx={1.5} {...common} />;
  }
  if (f.shape === "triangle") {
    const s = r * 1.25;
    return <path d={`M${x},${y - s} L${x + s * 0.94},${y + s * 0.62} L${x - s * 0.94},${y + s * 0.62} Z`} strokeLinejoin="round" {...common} />;
  }
  if (f.shape === "plus" || f.shape === "cross") {
    const s = r * 1.15, w = r * 0.42;  // a thick plus; the cross is the same shape turned 45 degrees
    const d = `M${x - w},${y - s} H${x + w} V${y - w} H${x + s} V${y + w} H${x + w} V${y + s} H${x - w} V${y + w} H${x - s} V${y - w} H${x - w} Z`;
    return <path d={d} transform={f.shape === "cross" ? `rotate(45 ${x} ${y})` : undefined} strokeLinejoin="round" {...common} />;
  }
  if (f.shape === "star" || f.shape === "hexagon") {
    const pts = f.shape === "star"
      ? Array.from({ length: 10 }, (_, i) => { const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? r * 0.6 : r * 1.35; return [x + rr * Math.cos(a), y + rr * Math.sin(a)]; })
      : Array.from({ length: 6 }, (_, i) => { const a = (i * Math.PI) / 3, rr = r * 1.1; return [x + rr * Math.cos(a), y + rr * Math.sin(a)]; });
    return <path d={`M${pts.map((p) => p.map((v) => v.toFixed(2)).join(",")).join(" L")} Z`} strokeLinejoin="round" {...common} />;
  }
  if (f.shape === "pentagon") {
    const pts = Array.from({ length: 5 }, (_, i) => { const a = -Math.PI / 2 + (i * 2 * Math.PI) / 5, rr = r * 1.15; return [x + rr * Math.cos(a), y + rr * Math.sin(a)]; });
    return <path d={`M${pts.map((p) => p.map((v) => v.toFixed(2)).join(",")).join(" L")} Z`} strokeLinejoin="round" {...common} />;
  }
  if (f.shape === "chevron") {  // a downward arrowhead: unlike the triangle, it points down and has a notch
    const s = r * 1.2;
    return <path d={`M${x - s},${y - s * 0.75} L${x},${y - s * 0.1} L${x + s},${y - s * 0.75} L${x},${y + s} Z`} strokeLinejoin="round" {...common} />;
  }
  if (f.shape === "diamond") {
    const s = r * 1.2;
    return <path d={`M${x},${y - s} L${x + s},${y} L${x},${y + s} L${x - s},${y} Z`} strokeLinejoin="round" {...common} />;
  }
  return <circle cx={x} cy={y} r={r} {...common} />;
}

/** Inline legend swatch: the family's marker in a 14 px box. */
export function Swatch({ model, hollow = false }: { model: string; hollow?: boolean }) {
  return (
    <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
      <Marker model={model} x={7} y={7.4} r={4.6} hollow={hollow} />
    </svg>
  );
}
