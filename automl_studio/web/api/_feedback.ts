// Shared by the feedback functions (files starting with "_" are not routes).
//
// Storage: the private Vercel Blob store "automl-feedback" (fra1). Each message is one JSON file,
// feedback/<environment>/items/<id>.json, readable only by these functions. Approved messages that their
// authors allowed to be published are copied, without email and without the author's name unless they gave
// one for publishing, into feedback/<environment>/published.json, which the public list reads.
import { get, list, put } from "@vercel/blob";

export const CATEGORIES = ["bug", "idea", "praise", "question", "other"] as const;
export type Category = (typeof CATEGORIES)[number];
export type Status = "new" | "approved" | "hidden";

export interface Item {
  id: string;
  created: string;
  category: Category;
  rating: number | null;
  message: string;
  anonymous: boolean;          // rewritten by the author's own AI before sending; no name, email or system details
  name: string | null;         // shown when published only if the author gave it
  email: string | null;        // never published
  publish: boolean;            // the author allows publishing
  status: Status;
  app: { version: string | null; source: string | null; os: string | null };
}

const ENV = process.env.VERCEL_ENV ?? "development";
const ROOT = `feedback/${ENV}`;
const itemPath = (id: string) => `${ROOT}/items/${id}.json`;

export function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status, headers: { "content-type": "application/json", "cache-control": "no-store" },
  });
}

async function readJson<T>(path: string): Promise<T | null> {
  const r = await get(path, { access: "private", useCache: false });
  if (!r || r.statusCode !== 200) return null;
  return JSON.parse(await new Response(r.stream).text()) as T;
}

async function writeJson(path: string, body: unknown): Promise<void> {
  await put(path, JSON.stringify(body), {
    access: "private", contentType: "application/json", addRandomSuffix: false, allowOverwrite: true,
  });
}

export const saveItem = (item: Item) => writeJson(itemPath(item.id), item);
export const readItem = (id: string) => readJson<Item>(itemPath(id));

export async function allItems(): Promise<Item[]> {
  const out: Item[] = [];
  let cursor: string | undefined;
  do {
    const page = await list({ prefix: `${ROOT}/items/`, cursor, limit: 1000 });
    const items = await Promise.all(page.blobs.map((b) => readJson<Item>(b.pathname)));
    out.push(...items.filter((x): x is Item => !!x));
    cursor = page.hasMore ? page.cursor : undefined;
  } while (cursor);
  return out.sort((a, b) => b.created.localeCompare(a.created));
}

/** What the public may see of an approved, publishable message. */
export function publicView(i: Item) {
  return { id: i.id, created: i.created.slice(0, 10), category: i.category, rating: i.rating, message: i.message,
    author: i.anonymous ? null : i.name };
}

export async function rebuildPublished(): Promise<number> {
  const shown = (await allItems()).filter((i) => i.status === "approved" && i.publish).map(publicView);
  await writeJson(`${ROOT}/published.json`, { updated: new Date().toISOString(), items: shown });
  return shown.length;
}

export async function published() {
  return (await readJson<{ updated: string; items: ReturnType<typeof publicView>[] }>(`${ROOT}/published.json`))
    ?? { updated: null, items: [] };
}

/** Constant-time comparison of the maintainer token. */
export function authorised(request: Request): boolean {
  const expected = process.env.FEEDBACK_ADMIN_TOKEN ?? "";
  const given = request.headers.get("x-admin-token") ?? "";
  if (!expected || given.length !== expected.length) return false;
  let diff = 0;
  for (let i = 0; i < expected.length; i++) diff |= expected.charCodeAt(i) ^ given.charCodeAt(i);
  return diff === 0;
}
