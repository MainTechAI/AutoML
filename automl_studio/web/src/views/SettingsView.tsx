import { useEffect, useState } from "react";
import { api, memory, mode } from "../api";
import CliConnection from "../components/CliConnection";
import RuntimePanel from "../components/Runtimes";
import { UpdatePanel, type UpdateHandle } from "../components/Updates";
import { Button, ErrorNote, Head } from "../components/ui";
import type { Settings } from "../types";

const KEY_HELP: Record<string, string> = {
  anthropic: "Create a key at console.anthropic.com. A Claude.ai subscription can't be used by other apps.",
  openai: "Create a key at platform.openai.com.",
  gemini: "Create a key in Google AI Studio.",
  openrouter: "One key for models from many vendors. Create a key at openrouter.ai; model names look like anthropic/claude-opus-5.5. Only models with structured output are listed.",
  ollama: "Runs models on this computer for free. Install Ollama and pull a model first.",
  lmstudio: "Runs models on this computer for free. In LM Studio, download a model and start the local server (Developer tab).",
  antigravity: "Uses a Google AI subscription through Google's Antigravity CLI (agy), signed in with your Google account. No API key.",
  claude_code: "Uses a Claude subscription (Pro or Max) through Claude Code (claude), signed in with your Claude account. No API key.",
  codex: "Uses a ChatGPT subscription through OpenAI's Codex CLI (codex), signed in with your ChatGPT account. No API key.",
};

export default function SettingsView({ settings, onChange, update, section }: {
  settings: Settings | null; onChange: (s: Settings) => void; update: UpdateHandle;
  /** The part another view sent the user to ("runtime", "updates"): scrolled into view. */
  section: string | null;
}) {
  const [key, setKey] = useState("");
  const [models, setModels] = useState<string[] | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [ok, setOk] = useState<string | null>(null);
  const [theme, setTheme] = useState(document.documentElement.dataset.theme ?? "auto");
  const [glass, setGlass] = useState(document.documentElement.dataset.glass ?? "auto");
  const loaded = !!settings;
  useEffect(() => {
    if (section && loaded) document.getElementById(section)?.scrollIntoView({ block: "start" });
  }, [section, loaded]);
  if (!settings) return <p className="muted">Loading settings…</p>;
  const prov = settings.providers.find((p) => p.name === settings.provider)!;
  const model = settings.models[settings.provider] || prov.default_model;

  async function save(patch: Partial<Settings>) {
    setError(null);
    try { onChange(await api.put<Settings>("/api/settings", patch)); } catch (e) { setError((e as Error).message); }
  }

  async function saveKey(value: string | null) {
    setBusy("key");
    setError(null);
    try {
      onChange(await api.put<Settings>("/api/settings/key", { provider: settings!.provider, key: value }));
      setKey("");
      setOk(value ? "Key saved." : "Key removed.");
    } catch (e) { setError((e as Error).message); } finally { setBusy(null); }
  }

  async function loadModels() {
    setBusy("models");
    setError(null);
    setOk(null);
    try {
      const r = await api.get<{ models: string[] }>(`/api/llm/models?provider=${settings!.provider}`);
      setModels(r.models);
      setOk(`Connected: ${r.models.length} models available.`);
    } catch (e) { setError((e as Error).message); setModels(null); } finally { setBusy(null); }
  }

  const applyLook = (kind: "theme" | "glass", value: string) => {
    const root = document.documentElement;
    if (value === "auto") delete root.dataset[kind]; else root.dataset[kind] = value;
    memory.set(kind, value === "auto" ? null : value);
    (kind === "theme" ? setTheme : setGlass)(value);
  };

  return (
    <>
      <Head title="Settings">AI features and the PyTorch runtime are optional. Everything else works without them.</Head>

      <section className="panel stack">
        <h2>AI model</h2>
        <div className="chips" role="radiogroup" aria-label="AI provider">
          {settings.providers.map((p) => (
            <button key={p.name} className="chip" role="radio" aria-checked={p.name === settings.provider} aria-pressed={p.name === settings.provider}
              onClick={() => { setModels(null); setOk(null); save({ provider: p.name }); }}>
              {p.title}{settings.keys[p.name] ? " ✓" : ""}
            </button>
          ))}
        </div>
        <p className="muted small">{KEY_HELP[settings.provider]}</p>

        {prov.kind === "cli" ? (
          <CliConnection key={prov.name} provider={prov} />
        ) : prov.needs_key ? (
          <div className="stack">
            <label className="field">
              API key {settings.keys[settings.provider] ? `(saved, ending ${settings.keys[settings.provider]})` : "(not set)"}
              <input className="input" type="password" autoComplete="off" value={key} placeholder="Paste a new key"
                onChange={(e) => setKey(e.target.value)} />
            </label>
            <div className="row">
              <Button kind="primary" onClick={() => saveKey(key)} disabled={key.trim().length < 10} busy={busy === "key"}>Save key</Button>
              {settings.keys[settings.provider] && <Button kind="quiet" onClick={() => saveKey(null)}>Remove key</Button>}
            </div>
            <p className="small muted">
              {settings.keychain ? "Keys are stored in your operating system's keychain." : "Keys are stored in a file only your user account can read (install the keyring package to use the system keychain)."}
              {" "}They are never shown again, logged, or saved with your runs.
            </p>
          </div>
        ) : (
          <label className="field">
            {prov.title.replace(" (local)", "")} address
            {settings.provider === "lmstudio"
              ? <input className="input" key="lmstudio" defaultValue={settings.lmstudio_url} onBlur={(e) => save({ lmstudio_url: e.target.value })} />
              : <input className="input" key="ollama" defaultValue={settings.ollama_url} onBlur={(e) => save({ ollama_url: e.target.value })} />}
          </label>
        )}

        <div className="grid2">
          <label className="field">
            Model
            {models ? (
              <select className="input" value={model} onChange={(e) => save({ models: { [settings.provider]: e.target.value } })}>
                {prov.kind === "cli" && <option value="">The CLI's default</option>}
                {!models.includes(model) && model && <option value={model}>{model}</option>}
                {models.map((m) => <option key={m} value={m}>{m}</option>)}
              </select>
            ) : (
              <input className="input" defaultValue={model} key={settings.provider} placeholder={prov.kind === "cli" ? "Empty: the CLI's default" : "Model name"}
                onBlur={(e) => save({ models: { [settings.provider]: e.target.value } })} />
            )}
          </label>
          <div className="row" style={{ alignSelf: "end" }}>
            <Button onClick={loadModels} busy={busy === "models"}>Test connection</Button>
          </div>
        </div>
        {ok && <p className="small" role="status">{ok}</p>}
        <ErrorNote message={error} />
      </section>

      <section className="panel stack">
        <h2>Privacy</h2>
        <label className="toggle">
          <input type="checkbox" checked={settings.share_samples} onChange={(e) => save({ share_samples: e.target.checked })} />
          <span>
            Let the AI see sample rows: the first five rows and the most common values of each column
            <span className="small muted" style={{ display: "block" }}>Off by default. Your data stays on your computer: without this, a cloud AI gets only a summary of the table (column names and types, missing and distinct counts, numeric summaries, the outcome's categories), never rows. A local model (Ollama, LM Studio) keeps everything on your computer either way, except Ollama's cloud models (names ending in “cloud”), which run on Ollama's servers; a signed-in CLI (Antigravity, Claude Code, Codex) is a cloud model. Every request and answer is kept in the studio's llm_log folder.</span>
          </span>
        </label>
      </section>

      {mode() !== "demo" && <RuntimePanel />}

      {mode() !== "demo" && <UpdatePanel update={update} auto={settings.auto_update !== false}
        setAuto={async (on) => { await save({ auto_update: on }); update.refresh(); }} />}

      <section className="panel stack">
        <h2>Appearance</h2>
        <div className="grid2">
          <label className="field">
            Theme
            <select className="input" value={theme} onChange={(e) => applyLook("theme", e.target.value)}>
              <option value="auto">Follow the system</option><option value="light">Light</option><option value="dark">Dark</option>
            </select>
          </label>
          <label className="field">
            Glass effect
            <select className="input" value={glass} onChange={(e) => applyLook("glass", e.target.value)}>
              <option value="auto">Follow the system</option><option value="on">On</option><option value="off">Off (solid panels)</option>
            </select>
          </label>
        </div>
      </section>
    </>
  );
}
