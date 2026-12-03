import type { ReactNode } from "react";
import type { Severity } from "../types";

export const METRIC_NAMES: Record<string, string> = {
  roc_auc: "ROC AUC",
  log_loss: "Log loss",
  accuracy: "Accuracy",
  balanced_accuracy: "Balanced accuracy",
  f1: "F1",
  f1_macro: "F1 (macro)",
  mcc: "Matthews correlation",
  rmse: "RMSE",
  mae: "MAE",
  r2: "R²",
};
export const CLASSIFICATION_METRICS = ["roc_auc", "log_loss", "accuracy", "balanced_accuracy", "f1", "f1_macro", "mcc"];
export const REGRESSION_METRICS = ["rmse", "mae", "r2"];
export const LOWER_IS_BETTER = new Set(["log_loss", "rmse", "mae"]);

/** A number in the target's own units: four significant digits, thousands separated. */
/** A link from outside the app (a paper's address, a catalogue entry): only http(s) addresses become links. */
export function safeUrl(url: string | null | undefined): string | undefined {
  return typeof url === "string" && /^https?:\/\//i.test(url.trim()) ? url.trim() : undefined;
}

export function fmtNumber(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const a = Math.abs(v);
  if (a >= 1000) return Math.round(v).toLocaleString();
  if (a === 0) return "0";
  return (+v.toPrecision(4)).toLocaleString(undefined, { maximumSignificantDigits: 4 });
}

/** An AI model is usable: a key is set, or the provider runs locally and needs none (Ollama, LM Studio). */
export function aiReady(settings: { provider: string; keys: Record<string, string | null>; providers: { name: string; needs_key: boolean }[] } | null): boolean {
  if (!settings) return false;
  const p = settings.providers.find((x) => x.name === settings.provider);
  return !!settings.keys[settings.provider] || p?.needs_key === false;
}

export function fmtMetric(metric: string, v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  if (metric === "rmse" || metric === "mae") return fmtNumber(v);  // errors are in the target's units
  return v.toFixed(3);
}

export function fmtBytes(b: number | null | undefined): string {
  if (!b) return "—";
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(0)} KB`;
  if (b < 1024 ** 3) return `${(b / 1024 ** 2).toFixed(1)} MB`;
  return `${(b / 1024 ** 3).toFixed(2)} GB`;
}

export function fmtSeconds(s: number): string {
  if (s < 90) return `${Math.round(s)} s`;
  if (s < 5400) return `${Math.round(s / 60)} min`;
  return `${(s / 3600).toFixed(1)} h`;
}

const SEV_LABEL: Record<Severity, string> = { critical: "Fix first", warning: "Check", info: "Note" };

export function SeverityBadge({ severity }: { severity: Severity }) {
  return (
    <span className={`sev ${severity}`}>
      <SevIcon severity={severity} />
      {SEV_LABEL[severity]}
    </span>
  );
}

function SevIcon({ severity }: { severity: Severity }) {
  if (severity === "critical")
    return (
      <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M8 1.5 15 14H1z" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" />
        <path d="M8 6v3.6M8 11.6v.2" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
      </svg>
    );
  if (severity === "warning")
    return (
      <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
        <circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.8" />
        <path d="M8 4.6v4M8 11v.2" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
      </svg>
    );
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
      <circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.8" />
      <path d="M8 7.4v4M8 4.8v.2" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}

export function Button(props: {
  children: ReactNode;
  onClick?: () => void;
  kind?: "primary" | "quiet";
  busy?: boolean;
  disabled?: boolean;
  type?: "button" | "submit";
  title?: string;
}) {
  return (
    <button
      type={props.type ?? "button"}
      className={`btn ${props.kind ?? ""}`}
      onClick={props.onClick}
      disabled={props.disabled || props.busy}
      aria-busy={props.busy || undefined}
      title={props.title}
    >
      {props.busy && <span className="spin" aria-hidden="true" />}
      {props.children}
    </button>
  );
}

export function ErrorNote({ message }: { message: string | null }) {
  if (!message) return null;
  return (
    <div className="notice error" role="alert">
      <SevIcon severity="critical" />
      <span>{message}</span>
    </div>
  );
}

export function Head({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <header className="head">
      <h1>{title}</h1>
      {children && <p>{children}</p>}
    </header>
  );
}
