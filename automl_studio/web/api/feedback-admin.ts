// The maintainer's view of the feedback (header x-admin-token: FEEDBACK_ADMIN_TOKEN).
// GET: every message. POST {id, status: "approved" | "hidden" | "new"}: approve for publishing (only messages
// whose author allowed it) or hide; the public list is rebuilt after every change.
import { allItems, authorised, isItemId, json, readItem, rebuildPublished, saveItem,
  type Status } from "./_feedback.js";

export async function GET(request: Request): Promise<Response> {
  if (!authorised(request)) return json({ error: "Not authorised." }, 401);
  return json({ items: await allItems() });
}

export async function POST(request: Request): Promise<Response> {
  if (!authorised(request)) return json({ error: "Not authorised." }, 401);
  const body = ((await request.json().catch(() => null)) ?? {}) as { id?: unknown; status?: unknown };
  const status = body.status as Status;
  if (!isItemId(body.id) || !["approved", "hidden", "new"].includes(status))  // the id becomes a storage path
    return json({ error: "Send {id, status: approved | hidden | new}." }, 400);
  const item = await readItem(body.id);
  if (!item) return json({ error: "No such message." }, 404);
  if (status === "approved" && !item.publish) return json({ error: "Its author asked not to publish it." }, 409);
  await saveItem({ ...item, status });
  return json({ ok: true, published: await rebuildPublished() });
}
