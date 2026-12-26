import { useEffect, useState } from "react";
import { api, ApiError, isLocal, memory, mode, session } from "../api";
import { aiReady, Button, ErrorNote, Head } from "../components/ui";
import type { Settings } from "../types";

// Feedback goes to the project's feedback service (a function on automl-lab.vercel.app with private storage).
// Anonymous messages are first rewritten by the user's own AI model so their writing style can't identify them;
// only the rewritten text, which they see and can edit, is sent. The local server enforces that order.
// The original goes to that AI model, which is on this computer only if the user chose a local one.

memory.set("feedback-admin", null);  // earlier versions kept the maintainer token in localStorage: remove that copy

/** Where the original of an anonymous message goes for the rewrite; says "this computer" only when that is certain. */
function originalGoes(settings: Settings | null): string {
  const prov = settings?.providers.find((p) => p.name === settings.provider);
  if (!settings || !prov) return "the original goes only to that AI model, never to us";
  if (prov.kind === "cli") return `the original goes to ${prov.title} for the rewrite (a cloud service, through your signed-in ${prov.binary ?? "CLI"}), never to us`;
  if (prov.needs_key) return `the original goes to ${prov.title} for the rewrite (a cloud service, with your key), never to us`;
  const address = settings.provider === "lmstudio" ? settings.lmstudio_url : settings.ollama_url;
  const cloudModel = /cloud/i.test(settings.models[settings.provider] ?? "");  // Ollama can pass a model on to its cloud
  return isLocal(address) && !cloudModel ? "the model runs on this computer, so the original never leaves it"
    : "the original goes only to that AI model, never to us";
}

const CATEGORIES: [string, string][] = [["idea", "Idea"], ["bug", "Something broke"], ["praise", "Praise"],
  ["question", "Question"], ["other", "Other"]];
const LABEL = Object.fromEntries(CATEGORIES);

interface Published { id: string; created: string; category: string; rating: number | null; message: string; author: string | null }
interface AdminItem extends Published { anonymous: boolean; name: string | null; email: string | null; publish: boolean;
  status: "new" | "approved" | "hidden"; app: { version: string | null; source: string | null; os: string | null } }

/** The local studio forwards to the service; the hosted demo has no studio and talks to the service directly. */
const service = {
  async send(body: Record<string, unknown>): Promise<{ id: string }> {
    if (mode() !== "demo") return api.post("/api/feedback", body);
    return direct("POST", "/api/feedback", { ...body, app: { version: null, source: "hosted", os: null } });
  },
  published: (): Promise<{ items: Published[] }> => (mode() !== "demo" ? api.get("/api/feedback/published") : direct("GET", "/api/feedback")),
  adminList: (token: string): Promise<{ items: AdminItem[] }> => (mode() !== "demo"
    ? api.with({ "x-admin-token": token }).get("/api/feedback/admin") : direct("GET", "/api/feedback-admin", undefined, token)),
  adminSet: (token: string, id: string, status: string) => (mode() !== "demo"
    ? api.with({ "x-admin-token": token }).post("/api/feedback/admin", { id, status })
    : direct("POST", "/api/feedback-admin", { id, status }, token)),
};

async function direct<T>(method: string, path: string, body?: unknown, token?: string): Promise<T> {
  const res = await fetch(path, { method, body: body === undefined ? undefined : JSON.stringify(body),
    headers: { ...(body === undefined ? {} : { "content-type": "application/json" }), ...(token ? { "x-admin-token": token } : {}) } });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new ApiError(data.error ?? `${res.status} ${res.statusText}`);
  return data as T;
}

function Stars({ value, onChange }: { value: number | null; onChange: (v: number | null) => void }) {
  return (
    <div className="row" role="radiogroup" aria-label="Rating (optional)" style={{ gap: 4 }}>
      {[1, 2, 3, 4, 5].map((n) => (
        <button key={n} type="button" role="radio" aria-checked={value === n} className="star"
          aria-label={`${n} of 5`} onClick={() => onChange(value === n ? null : n)}>{value !== null && n <= value ? "★" : "☆"}</button>
      ))}
    </div>
  );
}

function Maintainer() {
  const [token, setToken] = useState<string>(() => session.get("feedback-admin") ?? "");  // for this tab only
  const [items, setItems] = useState<AdminItem[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  async function load() {
    setError(null);
    try {
      setItems((await service.adminList(token)).items);
      session.set("feedback-admin", token);
    } catch (e) {
      setError((e as Error).message);
    }
  }
  async function set(id: string, status: string) {
    try {
      await service.adminSet(token, id, status);
      setItems((xs) => xs && xs.map((x) => (x.id === id ? { ...x, status: status as AdminItem["status"] } : x)));
    } catch (e) {
      setError((e as Error).message);
    }
  }
  return (
    <details className="panel">
      <summary><strong>For the maintainer</strong> <span className="muted small">review messages and choose which to publish</span></summary>
      <div className="stack" style={{ marginTop: 12 }}>
        <div className="row">
          <input className="input" type="password" placeholder="Maintainer token" value={token} aria-label="Maintainer token"
            onChange={(e) => setToken(e.target.value)} style={{ maxWidth: 360 }} />
          <Button onClick={load} disabled={!token}>Show messages</Button>
        </div>
        <ErrorNote message={error} />
        {items && <p className="small muted">{items.length} message{items.length === 1 ? "" : "s"}; {items.filter((i) => i.status === "new").length} new.</p>}
        {items?.map((i) => (
          <article key={i.id} className="feedback-item">
            <div className="spread small">
              <span><span className="badge">{LABEL[i.category] ?? i.category}</span> {i.rating ? "★".repeat(i.rating) : ""} {i.created.slice(0, 16).replace("T", " ")}</span>
              <span className="muted">{i.anonymous ? "anonymous" : [i.name, i.email].filter(Boolean).join(" · ") || "no name"}{i.app.version ? ` · v${i.app.version}` : ""}{i.app.source ? ` · ${i.app.source}` : ""}</span>
            </div>
            <p style={{ whiteSpace: "pre-wrap", margin: "6px 0" }}>{i.message}</p>
            <div className="row small">
              <span className={i.status === "approved" ? "" : "muted"}>{i.status === "approved" ? "Published" : i.status === "hidden" ? "Hidden" : "New"}</span>
              {!i.publish && <span className="muted">· the author asked not to publish it</span>}
              {i.status !== "approved" && i.publish && <Button onClick={() => set(i.id, "approved")}>Publish</Button>}
              {i.status !== "hidden" && <Button kind="quiet" onClick={() => set(i.id, "hidden")}>Hide</Button>}
            </div>
          </article>
        ))}
      </div>
    </details>
  );
}

export default function FeedbackView({ settings, goSettings }: { settings: Settings | null; goSettings: () => void }) {
  const [category, setCategory] = useState("idea");
  const [rating, setRating] = useState<number | null>(null);
  const [message, setMessage] = useState<string>(() => memory.get("feedback-draft") ?? "");
  const [anonymous, setAnonymous] = useState(false);
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [publish, setPublish] = useState(true);
  const [website, setWebsite] = useState("");
  const [rewrite, setRewrite] = useState<{ rewrite_id: string; text: string; removed: string[] } | null>(null);
  const [busy, setBusy] = useState<"rewrite" | "send" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sent, setSent] = useState<string | null>(null);
  const [published, setPublished] = useState<Published[] | null>(null);
  const demo = mode() === "demo";
  const canAnonymise = !demo && aiReady(settings);

  // A draft is kept for the next visit, but not the original of an anonymous message: that stays off the disk.
  useEffect(() => { memory.set("feedback-draft", anonymous ? null : message || null); }, [message, anonymous]);
  useEffect(() => { service.published().then((r) => setPublished(r.items)).catch(() => setPublished([])); }, [sent]);
  useEffect(() => { setRewrite(null); }, [message, anonymous]);  // a changed message needs a new rewrite

  async function prepare() {
    setBusy("rewrite");
    setError(null);
    try {
      setRewrite(await api.post("/api/feedback/rewrite", { message }));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }

  async function send() {
    setBusy("send");
    setError(null);
    try {
      const r = await service.send({
        category, rating, publish, website,
        ...(anonymous ? { anonymous: true, rewrite_id: rewrite!.rewrite_id, message: rewrite!.text }
          : { anonymous: false, message, name: name || null, email: email || null }),
      });
      setSent(r.id);
      setMessage("");
      setRewrite(null);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }

  const ready = anonymous ? !!rewrite?.text.trim() : message.trim().length >= 3;
  return (
    <>
      <Head title="Feedback">
        Tell us what works, what doesn't and what you'd like next. You can sign it, or send it anonymously.
      </Head>

      {sent ? (
        <section className="panel stack">
          <h2>Thank you</h2>
          <p>Your message arrived{publish ? "; if it's published, it will appear below" : " and won't be published"}.</p>
          <div className="row"><Button onClick={() => setSent(null)}>Write another</Button></div>
        </section>
      ) : (
        <section className="panel stack" aria-label="Write feedback">
          <div className="chips" role="group" aria-label="Kind of feedback">
            {CATEGORIES.map(([k, v]) => <button key={k} className="chip" aria-pressed={category === k} onClick={() => setCategory(k)}>{v}</button>)}
          </div>
          <label className="field">How was it overall? <span className="muted small">(optional)</span>
            <Stars value={rating} onChange={setRating} /></label>
          <label className="field">Your message
            <textarea className="input" rows={7} value={message} maxLength={5000} onChange={(e) => setMessage(e.target.value)}
              placeholder="What happened, what you expected, or what you'd like to see" /></label>
          <input type="text" tabIndex={-1} autoComplete="off" aria-hidden="true" className="hp" value={website}
            onChange={(e) => setWebsite(e.target.value)} />

          <div className="stack" role="radiogroup" aria-label="Who is writing" style={{ gap: 8 }}>
            <label className="toggle"><input type="radio" name="who" checked={!anonymous} onChange={() => setAnonymous(false)} />
              <span>With my name or email <span className="small muted" style={{ display: "block" }}>Both optional. Leave an email if you'd like a reply.</span></span></label>
            <label className="toggle"><input type="radio" name="who" checked={anonymous} onChange={() => setAnonymous(true)} disabled={demo} />
              <span>Anonymous <span className="small muted" style={{ display: "block" }}>
                {demo ? "Needs AutoML Studio on your computer: your own AI model rewrites the message first."
                  : `Your own AI model (from Settings) rewrites the message in neutral English so your writing style can't identify you, and removes names and other personal details. You see the result before anything is sent to us; ${originalGoes(settings)}. No name, email or system details are sent.`}
              </span></span></label>
          </div>

          {!anonymous && (
            <div className="grid2">
              <label className="field">Name <span className="muted small">(optional)</span>
                <input className="input" value={name} maxLength={80} onChange={(e) => setName(e.target.value)} /></label>
              <label className="field">Email <span className="muted small">(optional, never published)</span>
                <input className="input" type="email" value={email} maxLength={254} onChange={(e) => setEmail(e.target.value)} /></label>
            </div>
          )}

          {anonymous && !canAnonymise && !demo && (
            <div className="notice info small"><span>Connect an AI model first (a local one such as Ollama works and keeps everything on your computer).</span>
              <Button onClick={goSettings}>Open Settings</Button></div>
          )}
          {anonymous && canAnonymise && (
            <div className="stack" style={{ gap: 8 }}>
              <div className="row"><Button onClick={prepare} busy={busy === "rewrite"} disabled={message.trim().length < 3}>
                {rewrite ? "Rewrite again" : "Prepare the anonymous version"}</Button></div>
              {rewrite && (
                <label className="field">What will be sent (you can edit it)
                  <textarea className="input" rows={6} value={rewrite.text} maxLength={5000}
                    onChange={(e) => setRewrite({ ...rewrite, text: e.target.value })} />
                  {rewrite.removed.length > 0 && <span className="small muted">Removed: {rewrite.removed.join("; ")}.</span>}
                </label>
              )}
            </div>
          )}

          <label className="toggle">
            <input type="checkbox" checked={publish} onChange={(e) => setPublish(e.target.checked)} />
            <span>AutoML Studio may publish this message
              <span className="small muted" style={{ display: "block" }}>
                {anonymous ? "Published as anonymous." : name ? `Published with the name “${name}”, never with your email.` : "Published without a name; never with your email."}
                {" "}Untick to keep it private: only the maintainer reads it.</span></span>
          </label>

          <ErrorNote message={error} />
          <div className="row">
            <Button kind="primary" onClick={send} busy={busy === "send"} disabled={!ready}>Send feedback</Button>
            <span className="muted small">Stored privately on the project's server (Vercel, Frankfurt).</span>
          </div>
        </section>
      )}

      <section className="stack" aria-label="What others said">
        <h2>What others said</h2>
        {published === null ? <p className="muted small">Loading…</p>
          : published.length === 0 ? <p className="muted small">Nothing published yet.</p>
            : published.map((p) => (
              <article key={p.id} className="feedback-item">
                <div className="spread small"><span><span className="badge">{LABEL[p.category] ?? p.category}</span> {p.rating ? "★".repeat(p.rating) : ""}</span>
                  <span className="muted">{p.author ?? "Anonymous"} · {p.created}</span></div>
                <p style={{ whiteSpace: "pre-wrap", margin: "6px 0 0" }}>{p.message}</p>
              </article>
            ))}
      </section>

      <Maintainer />
    </>
  );
}
