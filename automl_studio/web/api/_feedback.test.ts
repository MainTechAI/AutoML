// Tests of the feedback functions. Run from automl_studio/web: node --test api/_feedback.test.ts
// (Node 22.18 or newer runs TypeScript as it is; the name starts with "_", so this is not a route.)
// Storage is replaced by a Map in memory: nothing is sent anywhere.
import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { beforeEach, test } from "node:test";

const blobs = new Map<string, string>();
const reads: string[] = [];
Object.assign(globalThis, { __blobs: blobs, __reads: reads });
const BLOB_STUB = "data:text/javascript," + encodeURIComponent(`
  const blobs = globalThis.__blobs, reads = globalThis.__reads;
  export async function put(path, body) { blobs.set(path, body); }
  export async function get(path) {
    reads.push(path);
    return blobs.has(path) ? { statusCode: 200, stream: new Response(blobs.get(path)).body } : null;
  }
  export async function list({ prefix }) {
    const found = [...blobs.keys()].filter((k) => k.startsWith(prefix));
    return { blobs: found.map((pathname) => ({ pathname })), hasMore: false };
  }
`);
registerHooks({
  resolve(specifier, context, next) {
    if (specifier === "@vercel/blob") return { url: BLOB_STUB, shortCircuit: true };
    // The functions import "./_feedback.js", which is what Vercel's build expects; on disk it is a .ts file.
    const local = specifier.startsWith("./") && specifier.endsWith(".js");
    return next(local ? specifier.replace(/\.js$/, ".ts") : specifier, context);
  },
});
process.env.FEEDBACK_ADMIN_TOKEN = "maintainer-token";
const shared = await import("./_feedback.js");
const feedback = await import("./feedback.js");
const admin = await import("./feedback-admin.js");

const SITE = "https://automl-lab.vercel.app";
const JSON_TYPE = { "content-type": "application/json" };
const post = (headers: Record<string, string>, body: unknown) => feedback.POST(new Request(`${SITE}/api/feedback`, {
  method: "POST", headers, body: typeof body === "string" ? body : JSON.stringify(body) }));
const adminPost = (body: unknown) => admin.POST(new Request(`${SITE}/api/feedback-admin`, {
  method: "POST", headers: { ...JSON_TYPE, "x-admin-token": "maintainer-token" }, body: JSON.stringify(body) }));
const stored = () => [...blobs.keys()].filter((k) => k.includes("/items/"));

beforeEach(() => {
  blobs.clear();
  reads.length = 0;
  shared.recent.clear();
});

test("the hosted page and the studio's local server can still send feedback", async () => {
  // The hosted page: a same-origin fetch, which carries the site's own Origin.
  const page = await post({ ...JSON_TYPE, origin: SITE }, { message: "From the hosted page", category: "idea" });
  assert.equal(page.status, 200);
  // The local server (httpx in server.py): JSON, no Origin, its own charset parameter is fine too.
  const local = await post({ "content-type": "application/json; charset=utf-8" }, { message: "From a local studio" });
  assert.equal(local.status, 200);
  assert.equal(stored().length, 2);
  assert.ok(shared.isItemId((await page.json()).id));
});

test("only JSON is accepted", async () => {
  // text/plain and forms are what a page on another website can post without a CORS preflight.
  for (const type of ["text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", ""]) {
    const r = await post(type ? { "content-type": type } : {}, { message: "Sent as something else" });
    assert.equal(r.status, 415, type);
  }
  assert.equal((await post(JSON_TYPE, "null")).status, 400);
  assert.equal((await post(JSON_TYPE, "{not json")).status, 400);
  assert.equal(stored().length, 0);
});

test("a page on another website is refused", async () => {
  for (const origin of ["https://evil.example", "https://automl-lab.vercel.app.evil.example", "null", "junk"]) {
    const r = await post({ ...JSON_TYPE, origin }, { message: "From another website" });
    assert.equal(r.status, 403, origin);
  }
  assert.equal(stored().length, 0);
  // A preview deployment or `vercel dev` is its own origin: whatever host the request came to.
  const preview = await feedback.POST(new Request("https://auto-ml-git-x.vercel.app/api/feedback", {
    method: "POST", headers: { ...JSON_TYPE, origin: "https://auto-ml-git-x.vercel.app" },
    body: JSON.stringify({ message: "From a preview" }) }));
  assert.equal(preview.status, 200);
});

test("the limit goes by the address Vercel reports, not by a header a proxy or client can vary", async () => {
  const from = (i: number) => ({ ...JSON_TYPE, "x-real-ip": "203.0.113.7", "x-forwarded-for": `198.51.100.${i}` });
  for (let i = 0; i < shared.PER_HOUR; i++)
    assert.equal((await post(from(i), { message: `Message ${i}` })).status, 200);
  assert.equal((await post(from(99), { message: "One too many" })).status, 429);
  assert.equal((await post({ ...JSON_TYPE, "x-real-ip": "203.0.113.8" }, { message: "Someone else" })).status, 200);
  assert.equal(shared.clientAddress(new Request(SITE, { headers: { "x-vercel-forwarded-for": "203.0.113.9" } })),
    "203.0.113.9");
  assert.equal(shared.clientAddress(new Request(SITE, { headers: { "x-forwarded-for": "203.0.113.5, 10.0.0.1" } })),
    "203.0.113.5");
  assert.equal(shared.clientAddress(new Request(SITE)), "unknown");
});

test("IPv6 addresses share a /64 limit while IPv4 stays per address", async () => {
  assert.equal(shared.clientAddress(new Request(SITE, { headers: { "x-real-ip": "2001:0db8:85a3:0001::1" } })),
    "2001:db8:85a3:1::/64");
  assert.equal(shared.clientAddress(new Request(SITE, { headers: { "x-real-ip": "2001:DB8:85a3:1:abcd::9" } })),
    "2001:db8:85a3:1::/64");
  assert.equal(shared.clientAddress(new Request(SITE, { headers: { "x-real-ip": "::ffff:203.0.113.7" } })),
    "203.0.113.7");
  for (let i = 0; i < shared.PER_HOUR; i++) {
    const r = await post({ ...JSON_TYPE, "x-real-ip": `2001:db8:1:2::${i + 1}` }, { message: `v6 ${i}` });
    assert.equal(r.status, 200);
  }
  assert.equal((await post({ ...JSON_TYPE, "x-real-ip": "2001:db8:1:2::ffff" }, { message: "Over limit" })).status, 429);
  assert.equal((await post({ ...JSON_TYPE, "x-real-ip": "2001:db8:1:3::1" }, { message: "Other /64" })).status, 200);
});

test("oversized bodies are refused with 413 before reading", async () => {
  let read = false;
  const req = new Request(`${SITE}/api/feedback`, {
    method: "POST",
    headers: { ...JSON_TYPE, "content-length": "16001" },
    body: JSON.stringify({ message: "Too large" }),
  });
  req.json = async () => { read = true; return {}; };
  const r = await feedback.POST(req);
  assert.equal(r.status, 413);
  assert.equal(read, false);
  assert.equal(req.bodyUsed, false);
  assert.equal(stored().length, 0);
});

test("the limiter's memory is bounded", () => {
  const now = Date.now();
  for (let i = 0; i < 1000; i++) shared.limited("one address", now + i);
  assert.equal(shared.recent.get("one address")?.length, shared.PER_HOUR);  // refused attempts are not kept
  for (let i = 0; i < shared.MAX_ADDRESSES + 500; i++) shared.limited(`address ${i}`, now);
  assert.equal(shared.recent.size, shared.MAX_ADDRESSES);
  assert.ok(!shared.recent.has("one address") && shared.recent.has(`address ${shared.MAX_ADDRESSES + 499}`));
  assert.equal(shared.limited("one address", now + 3_600_000 + 1000), false);  // an hour later it may send again
});

test("the maintainer's function takes only ids the service makes", async () => {
  const id = (await (await post(JSON_TYPE, { message: "Please approve me" })).json()).id as string;
  blobs.set("feedback/development/published.json", JSON.stringify({ updated: "x", items: [] }));
  reads.length = 0;
  for (const bad of ["../published", `../items/${id}`, `${id}/../../published`, `${id}.json`, id.toUpperCase() + "X",
    "", 123, null, [id], { id }]) {
    const r = await adminPost({ id: bad, status: "hidden" });
    assert.equal(r.status, 400, JSON.stringify(bad));
  }
  assert.deepEqual(reads, []);  // none of them reached the storage
  assert.throws(() => shared.readItem("../published"));  // nor would a caller that forgot to check

  const ok = await adminPost({ id, status: "approved" });
  assert.deepEqual(await ok.json(), { ok: true, published: 1 });
  const list = await (await feedback.GET()).json();
  assert.deepEqual(list.items.map((i: { id: string }) => i.id), [id]);
  assert.equal((await adminPost({ id: "20260101000000-0123abcd", status: "hidden" })).status, 404);
});
