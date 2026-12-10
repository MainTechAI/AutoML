import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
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

/** An AI model is usable: a key is set, or the provider needs none (Ollama, LM Studio; a CLI, whose sign-in Settings checks). */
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

/** A command to type in a terminal (an install or the studio itself), as opposed to a name or a value in code. */
export const isCommand = (s: string) => /^(pip|pipx|uv|automl-studio) |^python -m pip /.test(s.trim());

/** A shell command in running text: looks like inline code, and a click opens a window it can be copied from. */
export function Command({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" className="cmd" aria-haspopup="dialog" aria-label={`Copy command: ${text}`} title="Show and copy the command"
        onClick={() => setOpen(true)}>
        <span className="cmd-text">{text}</span>
        <svg width="12" height="12" viewBox="0 0 16 16" aria-hidden="true">
          <rect x="5" y="5" width="9" height="9" rx="2" fill="none" stroke="currentColor" strokeWidth="1.6" />
          <path d="M11 2.5H4A1.5 1.5 0 0 0 2.5 4v7" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
        </svg>
      </button>
      {/* in <body>: a <dialog> may not sit inside a paragraph, and should not take the text's size or colour */}
      {open && createPortal(<CommandDialog text={text} done={() => setOpen(false)} />, document.body)}
    </>
  );
}

function CommandDialog({ text, done }: { text: string; done: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const box = useRef<HTMLElement>(null);
  const down = useRef(false);  // the press began on the backdrop (not a text selection dragged out of the box)
  const timer = useRef<number>(undefined);
  const [copied, setCopied] = useState<"" | "yes" | "select">("");
  const id = useId();
  useEffect(() => { ref.current?.showModal(); return () => clearTimeout(timer.current); }, []);
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);  // no clipboard (an old browser, a frame without permission): throws
      setCopied("yes");
      clearTimeout(timer.current);
      timer.current = window.setTimeout(() => setCopied(""), 1800);
    } catch {
      const r = document.createRange();
      r.selectNodeContents(box.current!);
      getSelection()?.removeAllRanges();
      getSelection()?.addRange(r);
      setCopied("select");
    }
  }
  return (
    // a click on the backdrop reaches the dialog itself (its content is in the padded inner box); React passes the
    // dialog's events on to where the Command is (a portal), so they stop here
    <dialog ref={ref} className="cmd-dialog" aria-labelledby={id} onClose={done}
      onPointerDown={(e) => { down.current = e.target === e.currentTarget; }}
      onClick={(e) => { e.stopPropagation(); if (down.current && e.target === e.currentTarget) ref.current?.close(); }}
      onKeyDown={(e) => e.stopPropagation()}>
      <div className="stack">
        <h2 id={id}>Run this command</h2>
        <p className="small muted">In a terminal: PowerShell or Command Prompt on Windows, Terminal on macOS or Linux.</p>
        <pre className="cmd-box"><code ref={box}>{text}</code></pre>
        <div className="row">
          <Button kind="primary" onClick={copy}>{copied === "yes" ? "Copied" : "Copy"}</Button>
          <Button kind="quiet" onClick={() => ref.current?.close()}>Close</Button>
          <span className="small muted" role="status">{copied === "yes" ? "Copied to the clipboard."
            : copied === "select" ? "This browser did not allow copying: the command is selected, press Ctrl+C (⌘C on a Mac)." : ""}</span>
        </div>
      </div>
    </dialog>
  );
}

/** Text with `code` spans (the model guide's prose): a shell command becomes a Command, anything else inline code.
 *  The brackets or punctuation a span touches stay on its line, so "(" never ends a line alone. */
export function WithCode({ text }: { text: string }) {
  return <>{text.split(/(\S*`[^`]+`\S*)/).map((s, i) => {
    const m = /^(\S*)`([^`]+)`(\S*)$/.exec(s);
    return !m ? s : <span key={i} className="nowrap">{m[1]}{isCommand(m[2]) ? <Command text={m[2]} /> : <code>{m[2]}</code>}{m[3]}</span>;
  })}</>;
}
