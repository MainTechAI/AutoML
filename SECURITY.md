# Security

## Reporting a problem

Please report a vulnerability privately: on GitHub, open the repository's **Security** tab and choose
**Report a vulnerability**. Do not open a public issue for it. You will get an answer within a week. This is an
academic, non-commercial project maintained in spare time; there is no bounty.

Supported: the latest release (`pip install automl-studio`, the desktop apps on the Releases page) and `master`.

## What AutoML Studio is, and what it protects

AutoML Studio is a **local, single-user** app. A small web server runs on your computer and your browser (or the
desktop window) shows its page. Your data, models, run history and API keys stay in `~/.automl_studio`.

| Threat | Protection |
|---|---|
| Another device on the network calls the server | It listens on `127.0.0.1` only. |
| Another user of the same computer opens the studio's address | The page that carries the token is served only to a browser that was let in: by the link printed in your terminal, or by the one-time code the studio gives the browser it opens (a browser's command line can be read by other users, so it never gets the token; the code works once, for two minutes). The browser then holds an `HttpOnly` session cookie for that port, which only gets it the page: `/api/` calls still need the token. Another user can still connect to the port, and gets a page that says so (403) and 401 from `/api/`. Not covered: a user who watches the process list at the moment the studio opens the browser and uses the code first (your browser is then not let in), and `--hosted`, whose link carries the token in the browser's command line. |
| A website you visit calls the server from your browser | Every API call needs a random token made at start. The token is only in the page the server itself serves (and the page cookie alone never authorises `/api/`). Requests with another site's `Origin` are refused, and so are requests under any host name but `127.0.0.1` and `localhost` (DNS rebinding). |
| A website shows the studio in a hidden frame to steal clicks | `frame-ancestors 'none'` and `X-Frame-Options: DENY` on every response. |
| A table, a column name or a model's answer carries markup or script | The UI renders text, never HTML. A Content-Security-Policy allows scripts only from the server itself and connections only to it. Names from your data are written into the downloadable prediction script as quoted literals. |
| A file path in a request leaves the studio folder | Identifiers are checked against a fixed pattern; static files are resolved and must stay inside the app's folder. |
| A database import changes the database | One `SELECT` only, checked on the query's code after comments and strings are removed; the database's own read-only mode where it has one; SQLite files are opened read-only. |
| API keys leak | Keys go to the operating system's keychain (or a file only you can read), are never sent to the browser in full, and are not written to logs or run files. |
| Another user on the same computer reads your studio folder | On Linux and macOS, `~/.automl_studio` is readable only by its owner (`0700`), and `secrets.json` is created with mode `0600`. |
| A tampered app update | Updates come only from this project's GitHub releases (`api.github.com/repos/MainTechAI/AutoML`); the update endpoints accept no URL. The downloaded archive must match the SHA-256 GitHub publishes for it (or the release's `SHA256SUMS.txt`) before it is unpacked, and nothing is installed until you choose *Restart and update*. Not covered yet: the update is not checked against a code-signing certificate, so someone who can publish a release in this repository can ship an update. |
| A tampered PyTorch download | The runtime is installed by pip from PyTorch's index (`download.pytorch.org`) only, over HTTPS, wheels only (no package is built or run during the install). The endpoints take a build id from the studio's own list, not a URL or package name. |
| Data goes to an AI provider without you knowing | Off by default. The assistant sees column statistics; sample rows only if you switch that on. Text sent for AI categories needs your confirmation unless the model runs on your computer. Rows of the prediction target are never sent; its name and summary (class names and counts, or a number's range) are part of the statistics the assistant sees. |

### The online interface (`automl-lab.vercel.app`)

The site is only the interface. It talks to the studio on your computer, and your data is not uploaded.

- The local server answers the site's origin for `/api/` only, and still requires the token. The token reaches the
  page in the part of the link after `#`, which browsers do not send to any server; the page keeps it for the open
  tab and removes it from the address bar.
- The site sends a strict Content-Security-Policy: scripts from the site only, connections only to the site and to
  `127.0.0.1`/`localhost`, no framing, no referrer.
- **What you trust:** while a tab of the site is connected, the site's code can do what you can do in the app. That
  code is this repository's `automl_studio/web`, built by Vercel from `master`. If you prefer not to rely on a
  hosted page, use the desktop app or `python -m automl_studio`: they are the same interface, served locally.
- Site statistics: see [the privacy note](automl_studio/web/README.md#privacy).

### Feedback

Feedback you send is stored privately on the site's storage. Anonymous feedback is first rewritten by your own AI
model and carries no name, email or system details. Nothing is published without the maintainer's approval and
your consent.

## What it does not protect against

- **Model files are Python pickles** (`.joblib`). Loading one runs code. Only load models you made or trust.
- **Other programs running as you** can read `~/.automl_studio` and call the local server.
- **Very large or malformed files** can use a lot of memory while they are read (uploads are limited to 500 MB).
- **A database account with write access** is still an account with write access: give the studio a read-only one.

## For maintainers

- CI tokens are read-only except where a job publishes a release; actions are pinned to commit hashes and updated
  by Dependabot; CodeQL scans the Python, TypeScript and workflow code.
- PyPI releases use trusted publishing (no stored token). Release files come with `SHA256SUMS.txt`.
- The feedback functions accept JSON only, refuse other sites' origins, limit messages per address, and the
  maintainer token is compared in constant time.
