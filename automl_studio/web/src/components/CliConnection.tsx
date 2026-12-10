import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { CliStatus, ProviderInfo } from "../types";
import { Button, Command, ErrorNote, safeUrl } from "./ui";

// Settings > AI model for a provider used through its own program (agy, claude, codex), signed in with the user's
// subscription. The studio only runs the program: its sign-in opens the browser, and the account stays with it.
// The status runs the program on this computer, so it is asked for here, for the provider shown, and not polled
// except while a sign-in is under way.

const POLL_MS = 2500;

export default function CliConnection({ provider }: { provider: ProviderInfo }) {
  const [status, setStatus] = useState<CliStatus | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const live = useRef(true);
  const name = provider.name;

  const check = useCallback(async () => {
    try {
      const s = await api.get<CliStatus>(`/api/llm/cli?provider=${encodeURIComponent(name)}`);
      if (live.current) { setStatus(s); setError(null); }
    } catch (e) {
      if (live.current) setError((e as Error).message);
    }
  }, [name]);

  useEffect(() => {
    live.current = true;
    setStatus(null);
    setError(null);
    void check();
    return () => { live.current = false; };
  }, [check]);

  // while the browser sign-in runs, ask again until it ends
  useEffect(() => {
    if (!status?.login_running) return;
    const t = window.setTimeout(() => void check(), POLL_MS);
    return () => window.clearTimeout(t);
  }, [status, check]);

  async function act(what: "login" | "login/cancel" | "logout") {
    setBusy(what);
    setError(null);
    try {
      setStatus(await api.post<CliStatus>(`/api/llm/cli/${what}`, { provider: name }));
    } catch (e) { setError((e as Error).message); } finally { setBusy(null); }
  }

  async function again() {
    setBusy("check");
    await check();
    setBusy(null);
  }

  const program = <code>{provider.binary}</code>;
  const installUrl = safeUrl(provider.install?.url);

  return (
    <div className="stack" aria-live="polite">
      {!status && !error && <p className="small muted">Checking {program} on this computer…</p>}

      {status && !status.installed && (
        <div className="stack">
          <p className="small">
            {program} is not installed, or not where AutoML Studio looks for it. Install it with
            {provider.install?.command ? <> <Command text={provider.install.command} /></> : " its installer"}
            {installUrl && <> (<a href={installUrl} target="_blank" rel="noreferrer">install guide</a>)</>}, then check again.
          </p>
          {provider.env_var && (
            <p className="small muted">Installed somewhere else? Start AutoML Studio with <code>{provider.env_var}</code> set to the program's full path.</p>
          )}
          <div className="row"><Button onClick={again} busy={busy === "check"}>Check again</Button></div>
        </div>
      )}

      {status?.installed && !status.signed_in && (
        <div className="stack">
          {status.login_running ? (
            <>
              <p className="small" role="status">
                <span className="spin" aria-hidden="true" /> Finish signing in in your browser. This page updates by itself when you are done.
              </p>
              {safeUrl(status.login_url) && (
                <p className="small muted">No browser window? Open <a href={safeUrl(status.login_url)} target="_blank" rel="noreferrer">the sign-in page</a>.</p>
              )}
              <div className="row"><Button kind="quiet" onClick={() => act("login/cancel")} busy={busy === "login/cancel"}>Cancel</Button></div>
            </>
          ) : (
            <>
              <p className="small">
                {program}{status.version ? ` ${status.version}` : ""} is installed but not signed in. Sign in with your {provider.account}: the browser opens, and {program} keeps the sign-in (AutoML Studio never sees it).
              </p>
              <div className="row">
                <Button kind="primary" onClick={() => act("login")} busy={busy === "login"}>{provider.sign_in_label ?? "Sign in"}</Button>
                <Button kind="quiet" onClick={again} busy={busy === "check"}>Check again</Button>
              </div>
            </>
          )}
          <ErrorNote message={status.login_error ? `Sign-in did not finish: ${status.login_error}` : null} />
        </div>
      )}

      {status?.installed && status.signed_in && (
        <div className="stack">
          <p className="small" role="status">
            <span className="badge">Connected</span>{" "}
            {status.account ? <>Signed in as <strong>{status.account}</strong></> : <>Signed in</>}
            <span className="muted"> · {program}{status.version ? ` ${status.version}` : ""}</span>
          </p>
          <div className="row">
            <Button kind="quiet" onClick={again} busy={busy === "check"}>Check again</Button>
            <Button kind="quiet" onClick={() => act("logout")} busy={busy === "logout"}>Sign out</Button>
          </div>
        </div>
      )}

      <p className="small muted">
        Uses your subscription through {program}, with no API key. Prompts go to the vendor, as with any cloud model. Each request runs {program} in an empty temporary folder with its tools switched off.
      </p>
      <ErrorNote message={error ?? status?.error ?? null} />
    </div>
  );
}
