// Thin client for the studio's JSON API.
//
// Three ways to run the same UI:
// * local: served by the studio server itself, which embeds the per-session token in the page;
// * hosted: the Vercel build (`npm run build:hosted`) talking to the studio server on the user's computer. The link the
//   server opens (`python -m automl_studio --hosted`) carries `#connect=<local URL>&token=<token>` in the fragment,
//   which never reaches Vercel; it is kept for this tab only (sessionStorage) and removed from the address bar;
// * demo: the hosted build with no local server: recorded responses (demo.ts), nothing leaves the browser.

export const HOSTED = __HOSTED__;
const KEY = "studio.connection";

interface Connection { base: string; token: string }

function readConnection(): Connection | null {
  const meta = document.querySelector<HTMLMetaElement>('meta[name="studio-token"]')?.content;
  if (!HOSTED) return { base: "", token: meta ?? "" };
  const link = new URLSearchParams(location.hash.slice(1));
  const base = link.get("connect"), tok = link.get("token");
  if (base && tok && isLocal(base)) {
    link.delete("connect");
    link.delete("token");
    history.replaceState(null, "", `${location.pathname}${location.search}${link.toString() ? `#${link}` : ""}`);
    save({ base: base.replace(/\/$/, ""), token: tok });
  }
  try {
    const saved = sessionStorage.getItem(KEY);
    return saved ? (JSON.parse(saved) as Connection) : null;
  } catch {
    return null;
  }
}

/** Only this computer: the hosted page must never be pointed at another machine. */
export function isLocal(url: string): boolean {
  try {
    const u = new URL(url);
    return u.protocol === "http:" && (u.hostname === "127.0.0.1" || u.hostname === "localhost");
  } catch {
    return false;
  }
}

function save(c: Connection | null) {
  try {
    if (c) sessionStorage.setItem(KEY, JSON.stringify(c));
    else sessionStorage.removeItem(KEY);
  } catch {
    /* storage unavailable: the connection lasts until reload */
  }
}

let connection = readConnection();
let demo = false;

// Heartbeat: tells the studio that this page is open, so its tray icon can show "connected". No data, errors ignored.
setInterval(() => {
  if (demo || !connection) return;
  fetch(`${connection.base}/api/ping`, { headers: { "x-studio-token": connection.token } }).catch(() => undefined);
}, 20_000);

export const mode = () => (demo ? "demo" : connection ? (HOSTED ? "hosted" : "local") : "none");

/** Pair with a local studio from a pasted link (the one `--hosted` prints). Returns an error message or null. */
export async function connectWith(link: string): Promise<string | null> {
  const hash = link.includes("#") ? link.slice(link.indexOf("#") + 1) : link;
  const p = new URLSearchParams(hash);
  const base = (p.get("connect") ?? "").replace(/\/$/, ""), tok = p.get("token") ?? "";
  if (!isLocal(base) || !tok) return "Paste the whole link that AutoML Studio printed (it starts with this page's address).";
  try {
    const r = await fetch(`${base}/api/health`, { headers: { "x-studio-token": tok } });
    if (!r.ok) return r.status === 401 ? "The link is from an earlier session; start AutoML Studio again and use the new link." : `The studio answered ${r.status}.`;
  } catch {
    return "No AutoML Studio is answering on this computer, or the browser blocked the connection (allow it if asked).";
  }
  connection = { base, token: tok };
  save(connection);
  demo = false;
  return null;
}

export function startDemo() {
  demo = true;
}

export function disconnect() {
  connection = null;
  demo = false;
  save(null);
}

export class ApiError extends Error {}

async function request<T>(method: string, path: string, body?: unknown, headers?: Record<string, string>): Promise<T> {
  if (__HOSTED__ && demo) {
    const { demoRequest } = await import("./demo");
    return demoRequest<T>(method, path, body);
  }
  const token = connection?.token ?? "";
  const base = connection?.base ?? "";
  const init: RequestInit = { method, headers: { ...headers, "x-studio-token": token } };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.body = JSON.stringify(body);
    (init.headers as Record<string, string>)["content-type"] = "application/json";
  }
  let res: Response;
  try {
    res = await fetch(`${base}${path}`, init);
  } catch {
    throw new ApiError("The studio server is not responding. Is it still running?");
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const j = await res.json();
      if (j.detail) detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(detail);
  }
  const type = res.headers.get("content-type") ?? "";
  return (type.includes("application/json") ? res.json() : res.text()) as Promise<T>;
}

export const api = {
  get: <T>(path: string) => request<T>("GET", path),
  post: <T>(path: string, body?: unknown) => request<T>("POST", path, body),
  put: <T>(path: string, body?: unknown) => request<T>("PUT", path, body),
  /** With extra request headers (e.g. the feedback maintainer token). */
  with: (headers: Record<string, string>) => ({
    get: <T>(path: string) => request<T>("GET", path, undefined, headers),
    post: <T>(path: string, body?: unknown) => request<T>("POST", path, body, headers),
  }),
};

export function withToken(path: string): string {
  if (__HOSTED__ && demo) return "";  // the demo has no files to fetch (ResultsView explains instead)
  const token = connection?.token ?? "";
  return `${connection?.base ?? ""}${path}${path.includes("?") ? "&" : "?"}token=${encodeURIComponent(token)}`;
}

export function events(runId: string, onEvent: (e: any) => void, onEnd: (status: any) => void): () => void {
  if (__HOSTED__ && demo) {
    let stop = () => {};
    import("./demo").then(({ demoEvents }) => { stop = demoEvents(runId, onEvent, onEnd); });
    return () => stop();
  }
  const src = new EventSource(withToken(`/api/runs/${runId}/events`));
  src.onmessage = (m) => onEvent(JSON.parse(m.data));
  src.addEventListener("end", (m) => {
    onEnd(JSON.parse((m as MessageEvent).data));
    src.close();
  });
  return () => src.close();
}

// localStorage is a convenience only: it can be unavailable (private windows, blocked storage).
export const memory = {
  get(key: string): string | null {
    try {
      return localStorage.getItem(`studio.${key}`);
    } catch {
      return null;
    }
  },
  set(key: string, value: string | null) {
    try {
      if (value === null) localStorage.removeItem(`studio.${key}`);
      else localStorage.setItem(`studio.${key}`, value);
    } catch {
      /* ignore */
    }
  },
};
