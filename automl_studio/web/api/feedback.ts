// POST /api/feedback: store one message (from the desktop app, a pip install through its local server, or the
// hosted site). GET /api/feedback: the messages approved for publishing.
import { CATEGORIES, type Category, type Item, clientAddress, foreignOrigin, json, limited, newItemId, published,
  saveItem } from "./_feedback.js";

const MAX_BODY = 16000;
const MAX_MESSAGE = 5000;
const EMAIL = /^[^\s@]{1,64}@[^\s@]{1,190}\.[^\s@]{2,24}$/;

const text = (v: unknown, max: number): string | null => {
  if (typeof v !== "string") return null;
  const t = v.replace(/\u0000/g, "").trim();
  return t ? t.slice(0, max) : null;
};

export async function GET(): Promise<Response> {
  return json(await published());
}

export async function POST(request: Request): Promise<Response> {
  // Only JSON: a page on another website can post text/plain or a form without the browser asking first (no CORS
  // preflight), but not application/json. And a page that says where it is from must be this site.
  const type = (request.headers.get("content-type") ?? "").split(";")[0].trim().toLowerCase();
  if (type !== "application/json") return json({ error: "Send JSON (Content-Type: application/json)." }, 415);
  if (foreignOrigin(request)) return json({ error: "Feedback is sent from the app or from this site." }, 403);
  const length = Number(request.headers.get("content-length"));
  if (Number.isFinite(length) && length > MAX_BODY) return json({ error: "The message is too large." }, 413);
  let body: Record<string, unknown>;
  try {
    const raw = await request.text();
    // content-length is absent when the body is sent in chunks: what counts is what arrived
    if (new TextEncoder().encode(raw).length > MAX_BODY) return json({ error: "The message is too large." }, 413);
    body = JSON.parse(raw);
  } catch {
    return json({ error: "Send JSON." }, 400);
  }
  if (!body || typeof body !== "object") return json({ error: "Send a JSON object." }, 400);
  if (body.website) return json({ ok: true });  // a form field people never fill in: bots do
  if (limited(clientAddress(request))) return json({ error: "Too many messages from here in the last hour. Please try again later." }, 429);

  const message = text(body.message, MAX_MESSAGE);
  if (!message || message.length < 3) return json({ error: "The message is empty." }, 400);
  const category = (CATEGORIES as readonly string[]).includes(String(body.category)) ? (body.category as Category) : "other";
  const rating = Number.isInteger(body.rating) && (body.rating as number) >= 1 && (body.rating as number) <= 5 ? (body.rating as number) : null;
  const anonymous = body.anonymous === true;
  const email = anonymous ? null : text(body.email, 254);
  if (email && !EMAIL.test(email)) return json({ error: "That email address doesn't look right." }, 400);
  const app = (body.app && typeof body.app === "object" ? body.app : {}) as Record<string, unknown>;
  const item: Item = {
    id: newItemId(),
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
