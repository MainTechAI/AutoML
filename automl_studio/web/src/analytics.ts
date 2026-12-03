// Site statistics for the hosted interface only (Vercel Web Analytics and Speed Insights). This module is loaded
// only when __HOSTED__ is true, so the local app and the desktop app contain none of it (CI checks the bundle).
//
// What leaves the browser, and what does not (the page says the same under "Privacy", see ConnectView):
// * a page view and page-speed measurements, both for the bare address of the site ("/"): `page` below removes
//   everything after it, so the place in the app, dataset ids, column names and above all the pairing link
//   (#connect=...&token=...) can never be part of what is sent;
// * no events of our own: what a visitor does on the page is not counted;
// * no cookies and nothing stored in the browser; Vercel counts visitors from a hash of the request that changes
//   every day and is not kept;
// * nothing at all when the browser asks not to be tracked (Do Not Track or Global Privacy Control).
import { inject } from "@vercel/analytics";
import { injectSpeedInsights } from "@vercel/speed-insights";
import { optedOut } from "./privacy";

const page = () => `${location.origin}/`;

let on = false;

export function start(): void {
  if (on || optedOut()) return;
  on = true;
  inject({ beforeSend: (event) => ({ ...event, url: page() }) });
  injectSpeedInsights({ route: "/", beforeSend: (event) => ({ ...event, url: page() }) });
}
