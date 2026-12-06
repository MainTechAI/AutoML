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
// An id is part of a storage path, so only the form made here is ever one ("../published" is not).
const ITEM_ID = /^\d{14}-[0-9a-f]{8}$/;
export const isItemId = (v: unknown): v is string => typeof v === "string" && ITEM_ID.test(v);
export const newItemId = () =>
  `${new Date().toISOString().replace(/[-:.TZ]/g, "").slice(0, 14)}-${crypto.randomUUID().slice(0, 8)}`;
const itemPath = (id: string) => {
  if (!isItemId(id)) throw new Error("not a feedback id");
  return `${ROOT}/items/${id}.json`;
};

// Best effort, per instance: a few messages per address per hour. Both the number of addresses remembered and the
// list kept for each are bounded, so requests can't grow the memory of an instance.
export const PER_HOUR = 8;
export const MAX_ADDRESSES = 5000;
export const recent = new Map<string, number[]>();

export function limited(address: string, now = Date.now()): boolean {
  const times = (recent.get(address) ?? []).filter((t) => now - t < 3_600_000);
  const over = times.length >= PER_HOUR;
  if (!over) times.push(now);
  recent.delete(address);  // set() below puts it last: the Map lists addresses from the least recently seen
  recent.set(address, times);
  if (recent.size > MAX_ADDRESSES) recent.delete(recent.keys().next().value as string);
  return over;
}

/** Collapse an IPv6 address to its /64 prefix (one home or server gets a whole /64, so rotating host addresses
 *  must not bypass per-address limits). IPv4-mapped IPv6 addresses keep their IPv4 host. */
function ipv6Prefix64(addr: string): string {
  const clean = addr.replace(/^\[([^\]]+)\](?::\d+)?$/, "$1").split("%")[0].toLowerCase();
  const mapped = /^::ffff:(\d{1,3}(?:\.\d{1,3}){3})$/.exec(clean);
  if (mapped) return mapped[1];
  const tail = clean.replace(/(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/, (m, a, b, c, d) => {
    const n = [a, b, c, d].map(Number);
    if (n.some((x) => x > 255)) return m;
    return `${((n[0] << 8) | n[1]).toString(16)}:${((n[2] << 8) | n[3]).toString(16)}`;
  });
  const halves = tail.split("::");
  if (halves.length > 2) return clean;
  const left = halves[0] ? halves[0].split(":") : [];
  const right = halves[1] ? halves[1].split(":") : [];
  const missing = halves.length === 2 ? 8 - left.length - right.length : 0;
  if (missing < 0 || (halves.length === 1 && left.length !== 8)) return clean;
  const groups = [...left, ...Array<string>(missing).fill("0"), ...right];
  if (groups.some((g) => !/^[0-9a-f]{1,4}$/.test(g))) return clean;
  const nums = groups.map((g) => parseInt(g, 16));
  if (nums[0] === 0 && nums[1] === 0 && nums[2] === 0 && nums[3] === 0 && nums[4] === 0 && nums[5] === 0xffff) {
    return `${nums[6] >> 8}.${nums[6] & 0xff}.${nums[7] >> 8}.${nums[7] & 0xff}`;
  }
  return `${nums.slice(0, 4).map((n) => n.toString(16)).join(":")}::/64`;
}

/** The address Vercel saw the request come from. Vercel sets these headers itself (it overwrites x-forwarded-for, so
 *  a client can't choose its value); x-real-ip is what its own ipAddress() helper reads, and x-vercel-forwarded-for
 *  also survives a proxy in front of Vercel. IPv6 addresses are grouped by /64 prefix; IPv4 is kept as is. */
export function clientAddress(request: Request): string {
  const h = request.headers;
  const seen = h.get("x-real-ip") ?? h.get("x-vercel-forwarded-for") ?? h.get("x-forwarded-for") ?? "";
  const raw = seen.split(",")[0].trim().slice(0, 64);
  if (!raw) return "unknown";
  return raw.includes(":") ? ipv6Prefix64(raw) : raw;
}

/** True for a browser page on another website. A request with no Origin is not from a page (the studio's local
 *  server forwards feedback that way), and the hosted interface posts from this site's own origin. */
export function foreignOrigin(request: Request): boolean {
  const origin = request.headers.get("origin");
  if (origin === null) return false;
  const own = [new URL(request.url).host, request.headers.get("x-forwarded-host"), request.headers.get("host")];
  try {
    return !own.includes(new URL(origin).host);
  } catch {
    return true;  // "null" (a sandboxed frame, a file) or not a URL
  }
}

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
