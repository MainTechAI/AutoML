export type Severity = "info" | "warning" | "critical";

export interface Workbook {
  needs_sheet: true;
  upload_id: string;
  filename: string;
  sheets: { name: string; n_rows: number; n_cols: number; columns: string[] }[];
  stackable: string[];
}

export interface Fix {
  action: "drop_column" | "convert_datetime" | "drop_rare_classes" | "text_categories";
  column: string;
  min_count?: number;
  model_id?: string;
}

export interface Taxonomy {
  groups: { id: string; name: string; description: string; subgroups: { id: string; name: string; description: string }[] }[];
  notes: string;
}

export interface TextLabel { text: string; subgroup_id: string; source: "ai" | "person" }

export interface TrainedCategories {
  id: string;
  column: string;
  agreement: { group: number; subgroup: number; n: number };
  n_labels: number;
  n_person: number;
  groups: { name: string; rows: number }[];
  output_columns: string[];
  review: { text: string; label: string; predicted: string; confidence: number }[];
  preview: { text: string; predicted: string; confidence: number }[];
}

export interface TextSettings { method: "tfidf" | "embedding" | "none"; embedder: string; categories: boolean }

export interface Check {
  id: string;
  severity: Severity;
  title: string;
  detail: string;
  column: string | null;
  fix: Fix | null;
}

export interface ColumnInfo {
  name: string;
  kind: string;
  missing: number;
  unique: number;
  unique_ratio: number;
  top?: { value: string; count: number }[];
}

export interface Profile {
  n_rows: number;
  n_cols: number;
  columns: ColumnInfo[];
  target: null | {
    name: string;
    task: "binary" | "multiclass" | "regression";
    classes: { value: string; count: number }[];
    n_classes: number;
    numeric?: boolean;
    suggested_task?: Task;
    stats?: { mean: number; std: number; min: number; q1: number; median: number; q3: number; max: number; skew: number;
      unique: number; histogram: { counts: number[]; edges: number[] } };
    minority_share?: number;
    missing: number;
  };
  checks: Check[];
}

export interface CatalogEntry {
  id: number | string;  // an OpenML dataset id, or a name for a dataset downloaded from its publisher
  name: string;
  task?: "classification" | "regression";
  source?: string;  // the publisher when not OpenML, e.g. "U.S. EIA"
  target: string;
  rows: number;
  features: number;
  classes: number;
  missing: number;
  suites: string[];
  runs: number;
  downloads: number;
  licence: string;
  summary: string;
  url: string;
  benchmark?: { task: number; metric: string; budget_s: number; systems: number; automl_v2: number | null;
    autogluon: number | null; best_system: string; best: number };
}

export interface DatasetMeta {
  id: string;
  name: string;
  n_rows: number;
  n_cols: number;
  columns: string[];
  created: number;
  source?: Record<string, string | null>;
  preview?: Record<string, unknown>[];
}

export type Task = "classification" | "regression";

export interface Plan {
  id?: string;
  task?: Task;
  title: string;
  summary?: string;
  time_budget: number;
  metric: string;
  models: string[] | null;
  imbalance: string | null;
  max_model_bytes: number | null;
  max_predict_ms: number | null;
  warm_start: { model: string; params: Record<string, unknown> }[];
  recommended?: boolean;
  text?: TextSettings;
}

export interface Risk {
  title: string;
  severity: Severity;
  explanation: string;
  evidence: string;
  fix: { action: string; column: string | null };
}

export interface Review {
  summary: string;
  risks: Risk[];
  metric: string;
  metric_reason: string;
  questions: string[];
}

export interface TrialEvent {
  type: "trial";
  arm: number;
  number: number;
  model: string;
  score: number;
  fit_seconds: number;
  feasible: boolean;
  source: string;
  elapsed: number;
  split?: number;
}

export interface ExperimentResult {
  kind: "experiment";
  arms: { title: string; plan: Plan; metric: string; mean: number | null; ci: [number | null, number | null]; std: number;
    scores: (number | null)[]; failures: number }[];
  comparisons: { arm: number; versus: number; difference: number | null; ci: [number, number] | null; p_value: number | null;
    p_holm: number | null; significant: boolean; better: boolean | null; wins: number; losses: number; n_pairs: number }[];
  prep_log: string[];
  n_rows: number;
  protocol: { repeats: number; folds: number; n_splits: number; test: string };
  best_arm: number;
}

export interface ArmResult {
  title: string;
  plan: Plan;
  metric: string;
  metrics: Record<string, number | null>;
  ci: [number | null, number | null];
  confusion: number[][] | null;
  classes: string[];
  /** Regression: predicted against actual test values (a sample) and the size of the errors. */
  fit?: { actual: number[]; predicted: number[]; errors: { median: number; p90: number; max: number; bias: number } } | null;
  /** The model against simple baselines on the same test rows; gain > 0 means the model is better. */
  baselines?: Baseline[];
  /** `std`: the spread between the rounds of shuffling; null when a slow model left time for one round only. */
  importance: { feature: string; importance: number; std: number | null }[] | null;
  leaderboard: { trial: number; model: string; score: number; fit_s: number; size_kb: number; latency_ms: number; feasible: boolean; ensemble_weight: number; source: string }[];
  ensemble: { model: string; weight: number }[];
  size_bytes: number;
  latency_ms: number;
  cv_score: number;
  threshold: number | null;
  threshold_note?: string | null;
  n_trials: number;
  fit_seconds: number;
  /** The models about as good as the best one (automl_v2 rashomon_report). Missing in results stored before it. */
  rashomon?: RashomonReport | null;
  /** What the final model is built from (automl_v2 composition). Missing in results stored before it. */
  composition?: Composition | null;
}

/** A model the final model uses: a trial, or a stacked model (a level-2 model on some trials' predictions). */
export interface CompositionModel {
  trial: number; source: string; family: string; config: string;
  /** Cross-validated score during the search, in the metric's own terms. */
  score: number;
  /** Its share of the final blend; 0 when only a stacked model reads it. */
  weight: number;
  stacked: boolean;
  /** A stacked model: the trials it reads. */
  reads: number[];
  /** A stacked model: the family of its level-2 model (logreg, ridge or lightgbm). */
  level2: string | null;
  /** A stacked model that also reads the table's own columns. */
  with_columns: boolean;
}

export interface Composition {
  task: Task; metric: string;
  /** "single": one trial, nothing to draw. */
  kind: "single" | "ensemble";
  score: number | null;
  final: { trial: number; weight: number }[];
  models: CompositionModel[];
}

/** One candidate of the search inside a Rashomon set (automl_v2.rashomon). Scores are in the metric's own terms. */
export interface RashomonMember {
  trial: number; source: string; family: string; config: string; score: number; error: number; gap_pct: number;
  fit_seconds: number; ensemble_weight: number; is_best: boolean; is_simple: boolean; has_predictions: boolean;
  /** A stacked model: the trials it reads. Missing in reports stored before it. */
  reads?: { trial: number; family: string }[];
}

/** A training row where the members' predicted probabilities differ most. ``table_row``: its row in the uploaded table. */
export interface RashomonClassRow {
  row: number; table_row?: number; actual?: string; class: string; low: number; high: number;
  best_probability: number; best_class: string; other_probability: number; other_class: string;
  other_trial: number; other_family: string;
}

export interface RashomonRegressionRow {
  row: number; table_row?: number; actual?: number; low: number; high: number; range_sd: number | null;
  best_prediction: number; other_prediction: number; other_trial: number; other_family: string;
}

export interface RashomonClassDisagreement {
  ambiguity: number; discrepancy: number; most_different: { trial: number; family: string; share: number };
  spread_median: number; spread_p90: number; rows: RashomonClassRow[];
}

export interface RashomonRegressionDisagreement {
  range_median: number; range_p90: number; target_std: number | null; range_median_sd: number | null;
  range_p90_sd: number | null; rows: RashomonRegressionRow[];
}

export interface RashomonTolerance {
  eps: number;
  threshold: { best_score: number; score: number; error: number; direction: "at least" | "at most" };
  candidates: number; set_size: number; members_with_predictions: number; families: number; family_list: string[];
  members: RashomonMember[]; fastest: RashomonMember | null; simplest: RashomonMember | null;
  disagreement: RashomonClassDisagreement | RashomonRegressionDisagreement | null;
}

export interface RashomonReport {
  task: Task; metric: string; higher_is_better: boolean; error: string; candidates: number; infeasible: number;
  classes?: string[]; tolerances: RashomonTolerance[];
}

export interface Baseline {
  id: "random" | "majority" | "mean" | "median" | "linear" | "tree";
  name: string;
  about: string;
  score: number;
  gain: number;
  ci: [number, number] | null;
  better: boolean;
  worse: boolean;
}

export interface Comparison {
  arm: number;
  versus: number;
  difference: number | null;
  ci: [number, number] | null;
  p_value: number;
  p_holm: number;
  significant: boolean;
  better: boolean | null;
}

export interface RunResult {
  task?: Task;
  arms: ArmResult[];
  /** Plans that produced no model; they are not in ``arms``. */
  failed?: { title: string; error: string }[];
  comparisons: Comparison[];
  prep_log: string[];
  n_train: number;
  n_test: number;
  features: string[];
  best_arm: number;
}

export interface RunInfo {
  spec: { id: string; dataset_id: string; dataset_name: string; target: string; arms: Plan[]; fixes: Fix[]; test_size: number;
    group?: string[]; group_targets?: string[] };
  status: { state: "queued" | "running" | "done" | "failed" | "cancelled"; error?: string; started?: number };
  result: RunResult | ExperimentResult | null;
}

export interface Paper {
  id: string;
  title: string;
  year: number | null;
  venue: string | null;
  citations: number | null;
  url: string;
  authors: string[];
}

export interface Research {
  report: {
    question: string;
    findings: { claim: string; papers: string[]; strength: "strong" | "moderate" | "weak" }[];
    methods: { name: string; why: string; papers: string[]; available_here: boolean; how_to_test: string }[];
    protocol: {
      hypotheses: string[];
      baselines: string[];
      validation: string;
      primary_metric: string;
      statistical_test: string;
      minimum_effect: string;
      threats_to_validity: string[];
    };
    gaps: string[];
  };
  papers: Paper[];
  sources_failed: string[];
  citations_removed: number;
}

export interface Settings {
  provider: string;
  models: Record<string, string>;
  ollama_url: string;
  lmstudio_url: string;
  share_samples: boolean;
  /** Ask GitHub for a newer version (and, in the desktop app, download it). Absent on older servers. */
  auto_update?: boolean;
  /** Providers that run on this computer (Ollama or LM Studio at a localhost address). Absent on older servers. */
  local_providers?: string[];
  keys: Record<string, string | null>;
  keychain: boolean;
  providers: ProviderInfo[];
}

export interface ProviderInfo {
  name: string;
  title: string;
  default_model: string;
  needs_key: boolean;
  /** "api" (a key), "local" (a model server), "cli" (a signed-in program such as agy, claude or codex). Absent on older servers. */
  kind?: "api" | "local" | "cli";
  /** CLI providers: what the user signs in with, the button's wording, the program, how to install it. */
  account?: string;
  sign_in_label?: string;
  binary?: string;
  env_var?: string;
  install?: { command: string | null; url: string | null };
}

/** GET /api/llm/cli: a CLI provider's program and sign-in, as the program reports them. */
export interface CliStatus {
  provider: string;
  installed: boolean;
  version: string | null;
  signed_in: boolean;
  account: string | null;
  login_running: boolean;
  login_url?: string | null;
  login_error?: string;
  error?: string;
}

export interface ClusterGroup {
  id: number;
  size: number;
  share: number;
  traits: { column: string; kind: "numeric" | "categorical"; effect: number; text: string }[];
  outcomes?: { value: string; share: number; overall: number }[];
  target_numbers?: { mean: number; median: number; overall_mean: number; overall_median: number };
}

export interface Clusters {
  k: number;
  chosen: "you" | "silhouette";
  rows: number;
  total_rows: number;
  columns: string[];
  skipped: string[];
  silhouette: number;
  separation: "clear" | "moderate" | "weak";
  scores: { k: number; silhouette: number }[];
  variance_shown: number;
  target: string | null;
  groups: ClusterGroup[];
  points: { x: number; y: number; c: number; t?: string | null }[];
}

/** A PyTorch build that can be downloaded in Settings > Runtime (automl_studio/runtimes.py). */
export interface RuntimeItem {
  id: string;
  title: string;
  kind: "cpu" | "cuda";
  description: string;
  note?: string;
  /** The version that would be downloaded now; null when the list could not be fetched. */
  version: string | null;
  size: number | null;
  installed: { version: string | null; size: number | null; device: string | null; cuda: boolean; mps: boolean; error: string | null; at: number } | null;
  active: boolean;
  recommended: boolean;
  /** Installed, and a newer version is offered. */
  update?: boolean;
}

export interface RuntimeJob {
  id: string;
  state: "starting" | "downloading" | "installing" | "checking" | "done" | "failed" | "cancelled";
  file: string | null;
  done: number;
  total: number;
  error: string | null;
  version: string;
}

export interface Runtimes {
  python: string;
  platform: string | null;
  /** PyTorch installed in the Python environment itself: then nothing is downloaded here. */
  environment: { version: string | null } | null;
  gpu: string | null;
  supported: boolean;
  reason: string | null;
  version: string | null;
  items: RuntimeItem[];
  active: string | null;
  job: RuntimeJob | null;
  error: string | null;
  /** This Python's builds: `base` plus a folder per Python version. */
  folder: string;
  /** The runtimes folder: the default one in the studio folder, or one the user chose (another disk, say). */
  base: string;
  default_base: string;
  custom_folder: boolean;
}

/** The app's own updates (automl_studio/updates.py). */
export interface UpdateStatus {
  state: "idle" | "checking" | "current" | "available" | "downloading" | "unpacking" | "ready" | "restarting";
  current: string;
  latest: string | null;
  notes_url: string | null;
  release_url: string;
  done: number;
  total: number;
  error: string | null;
  checked: number | null;
  auto: boolean;
  /** The desktop app can replace itself; false for a pip install (see `command`) or a folder it cannot write to. */
  can_install: boolean;
  problem: string | null;
  command: string | null;
  runs: number;
}
