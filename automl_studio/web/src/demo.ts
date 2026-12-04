// The demo backend of the hosted build: recorded responses of a real run (scripts/record_demo.py), so visitors
// can click through Data -> Check -> Plan -> Run -> Results without installing anything. Nothing is sent anywhere.
import fixtures from "./demo/fixtures.json";
import { ApiError, runClock } from "./api";

const fx = fixtures as any;
const DS = fx.dataset.id as string;
const RUN = fx.run.spec.id as string;
export const DEMO_START = { ds: DS, target: fx.target as string };
export const DEMO_NOTE = "Not available in the demo. Install AutoML Studio (desktop app or pip) to use your own data and AI models.";

function json<T>(v: unknown): T {
  return JSON.parse(JSON.stringify(v)) as T;  // a copy: views may mutate what they get
}

export async function demoRequest<T>(method: string, path: string, _body?: unknown): Promise<T> {
  const url = new URL(path, "http://demo");
  const p = url.pathname;
  await new Promise((r) => setTimeout(r, 120));  // a little latency, so loading states are visible
  if (method === "GET") {
    if (p === "/api/health") return json(fx.health);
    if (p === "/api/settings") return json(fx.settings);
    if (p === "/api/connectors") return json(fx.connectors);
    if (p === "/api/datasets") return json([{ ...fx.dataset, preview: undefined }]);
    if (p === `/api/datasets/${DS}`) return json(fx.dataset);
    if (p === `/api/datasets/${DS}/profile`) {
      if (url.searchParams.get("target") !== fx.target)
        throw new ApiError(`The demo is recorded for predicting “${fx.target}”. Choose that column, or install AutoML Studio to try others.`);
      return json(fx.profile);
    }
    if (p === `/api/datasets/${DS}/clusters` && fx.clusters) return json(fx.clusters);
    if (p === "/api/presets") return json(fx.presets);
    if (p === "/api/catalog") return json((await import("../../catalog.json")).default);  // the list works; importing needs the app
    if (p === "/api/runs") return json(fx.runs);
    if (p === `/api/runs/${RUN}`) return json(fx.run);
    if (p.startsWith(`/api/runs/${RUN}/script/`)) return fx.script as T;
  }
  if (method === "POST" && p === "/api/runs") return json({ id: RUN, notes: ["The demo replays a recorded run of the Balanced plan against the Quick look preset."] });
  throw new ApiError(DEMO_NOTE);
}

/** How much faster than it ran the demo replays the recorded run; the Run page says so. */
export const DEMO_SPEED = 3;

/** Replay the recorded progress events, DEMO_SPEED times faster than they happened; then report the final state.
 *  The run's clock (api.runClock) runs as fast while the replay lasts: an event's time and every time the Run page
 *  shows are those of the recording, so the page never shows a trial before its time. Nothing is added or left out. */
export function demoEvents(runId: string, onEvent: (e: any) => void, onEnd: (status: any) => void): () => void {
  if (runId !== RUN) {
    onEnd({ state: "failed", error: DEMO_NOTE });
    return () => {};
  }
  const speed = DEMO_SPEED;
  const start = Date.now() / 1000;  // the recording's second 0
  runClock.speed = speed;
  runClock.now = () => start + (Date.now() / 1000 - start) * speed;
  const timers = (fx.events as any[]).map((e) => setTimeout(() => onEvent({ ...e, t: start + e.t }), (e.t / speed) * 1000));
  const last = Math.max(...(fx.events as any[]).map((e) => e.t)) / speed;
  timers.push(setTimeout(() => onEnd(fx.run.status), last * 1000 + 600));
  return () => {
    timers.forEach(clearTimeout);
    runClock.speed = 1;  // the page has left the replay: back to this computer's clock
    runClock.now = () => Date.now() / 1000;
  };
}
