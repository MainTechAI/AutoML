// Thin client for the studio's JSON API. The per-session token is embedded in the page by the server.
const token = document.querySelector<HTMLMetaElement>('meta[name="studio-token"]')?.content ?? "";

export class ApiError extends Error {}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method, headers: { "x-studio-token": token } };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.body = JSON.stringify(body);
    (init.headers as Record<string, string>)["content-type"] = "application/json";
  }
  let res: Response;
  try {
    res = await fetch(path, init);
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
};

export function withToken(path: string): string {
  return `${path}${path.includes("?") ? "&" : "?"}token=${encodeURIComponent(token)}`;
}

export function events(runId: string, onEvent: (e: any) => void, onEnd: (status: any) => void): () => void {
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
