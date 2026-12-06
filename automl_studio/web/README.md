# AutoML Studio web UI

React 19 + TypeScript + Vite. One code base, two builds:

| Build | Command | Output | Talks to |
|---|---|---|---|
| **Local** (default) | `npm run build` | `../static` (committed) | the studio server that serves it; the server embeds the session token in the page |
| **Hosted** (online interface) | `npm run build:hosted` | `dist-hosted/` | AutoML Studio on the visitor's computer, or a recorded demo |

Development: run `python -m automl_studio --no-browser` and `npm run dev` (Vite on :5173 proxies `/api`).

## The hosted interface (Vercel)

The hosted page is only the interface: models train on the visitor's own computer, and data never leaves it.

1. **Install and start** AutoML Studio: the desktop app, or `pip install -r requirements-v2.txt -r requirements-studio.txt`.
2. **Pair:** `python -m automl_studio --hosted` opens the hosted page with `#connect=http://127.0.0.1:<port>&token=<token>`.
   - The fragment (`#…`) is never sent to the website's server.
   - The page keeps the connection for the tab only (`sessionStorage`) and removes it from the address bar.
   - Pasting the printed link into the page works too.
3. **The page calls the local server directly.** The server accepts it because:
   - it answers CORS only for allowed origins (`HOSTED_ORIGINS` in `server.py`: the official deployment, plus any listed in `AUTOML_STUDIO_ORIGINS`);
   - it answers Chrome's private-network preflight;
   - it still requires the token.

   Requests from any other website are refused. Chrome, Edge and Firefox allow an HTTPS page to call `http://127.0.0.1`; Safari may block it.
4. **Without a local studio,** *Try the demo* replays a recorded real session (`src/demo/fixtures.json`, about 200 KB): checks, groups of similar rows, two plans compared, live trials (three times faster than they ran, with the clock running as fast, as the Run page says), results, how the final model is built, and the models about as good as the best. Nothing is sent anywhere. Uploads and AI features say that they need the installed app.

The demo code and fixtures are only in the hosted build: `__HOSTED__` is a build-time literal, so the local bundle drops them. CI checks this.

## Privacy

**The installed app (desktop or pip) has no statistics of any kind.** The analytics code is only in the hosted build, and CI checks that the local bundle doesn't contain it.

**The hosted website counts visits and measures its own speed** with [Vercel Web Analytics](https://vercel.com/docs/analytics) and [Speed Insights](https://vercel.com/docs/speed-insights). The page says so itself, under *Privacy: what this website records*. What is recorded:

| Recorded | Not recorded |
| --- | --- |
| That the page was opened, with the site's bare address (`https://automl-lab.vercel.app/`) | The pairing link, the token, the path or anything after `#` or `?` |
| The site that linked here, the country, and the kind of device, browser and operating system | IP addresses, cookies, accounts, fingerprints |
| How fast the page loaded and reacted (Core Web Vitals), and the connection's rough class (for example `4g`) | Tables, column names, models, results, file names, or what you do in the app (the site sends no events of its own) |

How it is enforced (`src/analytics.ts`, `src/privacy.ts`):

- `beforeSend` replaces the address of every event with the site's origin, so nothing else can be sent even by mistake.
- Nothing is loaded or sent when the browser sends *Do Not Track* or *Global Privacy Control*.
- The scripts come from the site itself (`/_vercel/insights`, `/_vercel/speed-insights`), so the CSP still allows no third-party host.
- Checked with Vercel's own scripts against a recording server: a visit sends `{"o": "<site>/", "r": "<referrer>"}` plus the script versions, and Speed Insights sends the metric values with `"href": "<site>/"` and `"route": "/"`.
- Vercel uses no cookies; it counts visitors with a hash of the request that changes every day and is not kept ([Vercel's description](https://vercel.com/docs/analytics/privacy-policy)).

Feedback is stored only when a visitor sends it, and holds what the form shows.

The site sends no custom events (Vercel shows them only on paid plans, so they would be collected for nothing). If one is ever added, list it here and on the page first, and never pass properties taken from data.

**Deploying (Vercel Hobby, free for non-commercial and academic use):**
1. In Vercel, choose *Add New → Project*, import `MainTechAI/AutoML`, and set **Root Directory** to `automl_studio/web`. `vercel.json` sets the build command, the output folder and strict security headers: the CSP allows connections only to the site itself and to `127.0.0.1`/`localhost`, no framing, and no referrer.
2. The official deployment is `https://automl-lab.vercel.app` (Vercel project `auto-ml`; the auto-assigned `auto-ml-six.vercel.app` redirects there). **If the production URL changes,** put the new one in `DEFAULT_HOSTED_ORIGIN` in `automl_studio/server.py`. (`automl-studio.vercel.app` belongs to an unrelated site, so it must never be an allowed origin.) Users can also allow it locally with `AUTOML_STUDIO_ORIGINS=https://your-url python -m automl_studio --hosted https://your-url`.
3. Every push to `master` redeploys; pull requests get preview URLs. Previews aren't allowed origins unless listed in `AUTOML_STUDIO_ORIGINS`.

**Updating the demo:** start a studio with an empty `AUTOML_STUDIO_HOME`, then run `python automl_studio/web/scripts/record_demo.py data.csv TARGET "<launch link>"` using the link the studio printed (synthetic or public data only: the fixtures are published). The demo's own table comes from `python automl_studio/web/scripts/demo_data.py customer_churn.csv` (3,000 made-up customers, seed 0; target `churned`).
