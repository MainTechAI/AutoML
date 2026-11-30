// POST /api/feedback: store one message (from the desktop app, a pip install through its local server, or the
// hosted site). GET /api/feedback: the messages approved for publishing.
import { CATEGORIES, type Category, type Item, json, published, saveItem } from "./_feedback.js";

const MAX_MESSAGE = 5000;
const EMAIL = /^[^\s@]{1,64}@[^\s@]{1,190}\.[^\s@]{2,24}$/;
const recent = new Map<string, number[]>();  // best effort, per instance: a few messages per address per hour

function limited(ip: string): boolean {
  const now = Date.now();
  const times = (recent.get(ip) ?? []).filter((t) => now - t < 3_600_000);
  times.push(now);
  recent.set(ip, times);
  return times.length > 8;
}

const text = (v: unknown, max: number): string | null => {
  if (typeof v !== "string") return null;
  const t = v.replace(/\u0000/g, "").trim();
  return t ? t.slice(0, max) : null;
};

export async function GET(): Promise<Response> {
  return json(await published());
}

export async function POST(request: Request): Promise<Response> {
  let body: Record<string, unknown>;
  try {
    body = await request.json();
  } catch {
    return json({ error: "Send JSON." }, 400);
  }
  if (body.website) return json({ ok: true });  // a form field people never fill in: bots do
  const ip = request.headers.get("x-forwarded-for")?.split(",")[0]?.trim() ?? "unknown";
  if (limited(ip)) return json({ error: "Too many messages from here in the last hour. Please try again later." }, 429);

  const message = text(body.message, MAX_MESSAGE);
  if (!message || message.length < 3) return json({ error: "The message is empty." }, 400);
  const category = (CATEGORIES as readonly string[]).includes(String(body.category)) ? (body.category as Category) : "other";
  const rating = Number.isInteger(body.rating) && (body.rating as number) >= 1 && (body.rating as number) <= 5 ? (body.rating as number) : null;
  const anonymous = body.anonymous === true;
  const email = anonymous ? null : text(body.email, 254);
  if (email && !EMAIL.test(email)) return json({ error: "That email address doesn't look right." }, 400);
  const app = (body.app && typeof body.app === "object" ? body.app : {}) as Record<string, unknown>;
  const item: Item = {
    id: `${new Date().toISOString().replace(/[-:.TZ]/g, "").slice(0, 14)}-${crypto.randomUUID().slice(0, 8)}`,
    created: new Date().toISOString(),
    category, rating, message, anonymous,
    name: anonymous ? null : text(body.name, 80),
    email,
    publish: body.publish !== false,
    status: "new",
    app: { version: text(app.version, 20), source: text(app.source, 20), os: anonymous ? null : text(app.os, 40) },
  };
  await saveItem(item);
  return json({ ok: true, id: item.id });
}
