# AutoML Studio

A local web app for building classification and regression models without writing code, on top of the
`automl_v2` core. Your data stays on your computer: training, models and results never leave it. The optional AI
assistant gets a summary of the table (column names, types and statistics), never your rows, unless you allow
sample rows in Settings; with a local model (Ollama, LM Studio) nothing leaves your computer at all.

```bash
pip install -r requirements-v2.txt -r requirements-studio.txt
python -m automl_studio          # opens your browser automatically (or open the link it prints)
python -m automl_studio --hosted # or: the online interface, connected to this computer
```

The online interface (Vercel) is the same UI served from the web; it talks to the studio on your computer, and
has a recorded demo for visitors without an install. See [web/README.md](web/README.md#the-hosted-interface-vercel).

## The flow

1. **Data.** Drop in a CSV, Excel, Parquet or JSON file, or import from a connector (below), then pick the column to predict.
2. **Check.** Automatic checks find:
   - target leakage (a single column that predicts the outcome almost perfectly, or a column whose blank/filled pattern reveals it);
   - ID-like, constant and mostly empty columns;
   - dates, class imbalance, rare classes, duplicates, small data, and continuous targets.

   Each check explains the risk in plain language and offers a one-click fix. Critical fixes are on by default.
3. **Plan.** Choose a preset, or edit the settings: search time, metric, rare-outcome handling, model size and speed limits, model families. Presets: Quick look, Balanced, Best quality, and Small and fast model.
4. **Run.** The search runs in its own process. Each trial appears live on the chart and as a point of light on the landscape behind the panels.
5. **Results.**
   - The test score from rows held out before the search, with a 95% bootstrap interval, and all other metrics.
   - The size and single-row latency of the saved model, a confusion matrix, permutation importance and a leaderboard.
   - Models about as good as the best: how many of the search's models are within 1%, 2%, 5% or 10% of the best one, which they are (score, gap, fit time, share of the final model, the fastest and the simplest marked), and where they disagree: the share of rows on which one of them predicts another class (for a number: how far their predictions spread) and the rows of your table where they differ most. Read-only; old results without it still open. See the Guide article "Rashomon sets".
   - Model download and a Python snippet for predicting new rows.

**Comparing plans.** A run can compare up to 4 plans on the same training and test rows, for example an AI plan against the suggested preset. Each plan is tested against the first with a paired bootstrap, and p-values are Holm-corrected. The app says plainly when a difference is within chance.

**Experiments.** For a reliable verdict, choose "Experiment: repeated cross-validation" when comparing.
- Every plan is searched and tested on R × K stratified splits (default 3 × 5), all with the same metric.
- Plans are compared with the first by the corrected resampled t-test (Nadeau & Bengio, 2003), Holm-corrected. CV splits share training rows, so the plain paired t-test is overconfident; the correction widens the interval by the test/train size ratio.
- The result shows each plan's mean with a 95% interval, every split's score, and a plain-language verdict.
- A column the leakage checks propose to drop is checked again on each split's training rows and dropped for that split only if it gives the target away there. The test rows of a split never decide which columns its models get.
- The 20% of rows a single run tests on take no part in an experiment. One click trains the winner in a single run, and its test rows had no say in which plan won.
- In Research, "Set up this experiment" carries the protocol's metric and design into the Plan step.

## Data connectors

| Connector | What it reads | Needs |
|---|---|---|
| Link to a file | CSV, Excel, Parquet or JSON at an http(s) URL | nothing extra |
| Google Sheets | a sheet shared as "Anyone with the link can view" (the open tab) | nothing extra |
| Database | a table, or one read-only `SELECT`, through SQLAlchemy | `sqlalchemy` plus a driver (`psycopg`, `pymysql`, …) |
| Cloud storage | a file at `s3://`, `gs://` or `az://` | `fsspec` plus `s3fs`, `gcsfs` or `adlfs` |

**Database safety:**
- only a single `SELECT`/`WITH` statement is accepted;
- PostgreSQL sessions are set read-only;
- SQLite files are opened read-only;
- imports are capped at a million rows.

**Credentials** are used for the import only. They are not stored, and the source recorded with the dataset has passwords removed.

**Adding a connector:** subclass `automl_studio.connectors.Connector` (declare `fields`, implement `read`, and optionally `tables`) and add it to `CONNECTORS`; the UI form is generated from the fields.

## AI features (optional)

Settings supports these providers:
- **Anthropic** (Claude, default `claude-opus-5-5`)
- **OpenAI**
- **Google Gemini**
- **OpenRouter** (one key for models from many vendors, e.g. `anthropic/claude-opus-5.5`; only models with structured output are listed)
- **Ollama** and **LM Studio** (local models, free and private)
- **Google Antigravity**, **Claude Code** and **Codex**: your subscription (Google AI, Claude Pro/Max, ChatGPT) through
  the vendor's own command-line program (`agy`, `claude`, `codex`), signed in from Settings. No API key.

Anthropic, OpenAI and Gemini use their own SDKs; OpenRouter uses the OpenAI SDK and is asked to route only to hosts that support structured output (`require_parameters`); Ollama and LM Studio are called over their local HTTP APIs. The API providers need an API key; a subscription is used through the CLI providers below.

**CLI providers (subscription, no API key).** Install the program, then choose it in Settings > AI model and press
*Sign in*: the program opens your browser and keeps the sign-in itself; the studio never reads or stores it.

| Provider | Program | Install | Signs in with |
|---|---|---|---|
| Google Antigravity | `agy` | `irm https://antigravity.google/cli/install.ps1 \| iex` (Windows), `curl -fsSL https://antigravity.google/cli/install.sh \| bash` | Google account |
| Claude Code | `claude` | `irm https://claude.ai/install.ps1 \| iex` (Windows), `curl -fsSL https://claude.ai/install.sh \| bash` | Claude subscription |
| Codex | `codex` | `npm install -g @openai/codex` | ChatGPT account |

- The program is looked for on PATH and in the usual install folders; elsewhere, set `AUTOML_STUDIO_AGY`,
  `AUTOML_STUDIO_CLAUDE` or `AUTOML_STUDIO_CODEX` to its full path. The path cannot be set from the app or its API.
- These programs are agents, and a prompt carries text from your data, so each request runs the program once in a
  new empty temporary folder (removed afterwards) with its tools switched off: `claude --tools ""` with no settings
  files, MCP servers or saved session; `agy` with a custom agent whose only tool returns the answer, plus deny rules
  for commands, files, URLs and MCP tools; `codex exec` in its read-only sandbox with the shell, web search, browser,
  apps, plugins and hooks off. Never a flag that approves tools on its own. The prompt goes on stdin, never on the
  command line. A request is stopped after 15 minutes.
- `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY` and similar variables are not passed to the program, so a
  key in the environment never turns subscription use into API billing.
- `agy` keeps a history of conversations; the studio deletes the one each request created.
- Prompts go to the vendor, exactly as with its API: for privacy these count as cloud providers.

| Feature | What the model sees | What is checked |
|---|---|---|
| **Review my problem** | the data profile | fixes may only use allowed actions on existing columns |
| **Propose a plan** | the profile, the model registry, your goal | models, metric, budget and limits are validated; warm-start hyperparameters are validated by building the estimator; nothing is executed as code |
| **Research** | abstracts from OpenAlex and arXiv, plus the profile | citations to papers that were not retrieved are removed; the report is a pre-registered protocol with hypotheses, baselines, validation, statistical test and minimum effect |

Every answer must match a JSON schema, using the provider's structured-output mode. A failed validation is sent back once for correction. Every prompt and answer is stored in `~/.automl_studio/llm_log/`.

**Privacy and security**
- Your data stays on your computer. A cloud AI provider receives a summary of the table (column names, types, missing and distinct counts, numeric summaries, the outcome's categories, the data checks), never rows; rows are sent only if you allow sample rows in Settings, and then without the column you predict. With a local model nothing leaves the computer.
- Keys go to the OS keychain when `keyring` is installed, otherwise to a file only your user can read. They are never sent back to the browser in full.
- The studio folder (`~/.automl_studio`: data, models, runs, the log of AI calls) is readable only by your user (Linux and macOS).
- The server listens on 127.0.0.1 only and rejects non-localhost Host headers (DNS rebinding).
- Every API call needs a per-session token, and the page that carries it is served only to a browser the studio opened itself or one opened with the link it prints: another user of the same computer gets nothing. See [SECURITY.md](../SECURITY.md).
- Updates (desktop app) come only from this project's GitHub releases: the archive is checked against the SHA-256 the release publishes before it is unpacked, and the update endpoints take no URL from the browser. The archive is not yet checked against a code-signing certificate. A pip install is never changed; Settings shows the command.
- The PyTorch runtime (Settings > Runtime) is installed by pip from PyTorch's own index (`download.pytorch.org`) only, wheels only, into `runtimes/` in the studio folder or a folder the user chose (**Change folder**, e.g. on another disk; kept in `runtime_folder.json`). The endpoints take a build id from the list, not a URL or package name; the folder is changed only while no build is downloaded, and a folder that already holds builds is refused, so nothing the studio did not download and check is put on `sys.path`.

## Development

```bash
cd automl_studio/web && npm install
npm run dev          # Vite on :5173, proxies /api to a studio server started with `python -m automl_studio`
npm run build        # type-checks and writes the bundle to automl_studio/static (committed)
python -m pytest -q tests/test_studio.py
```

Data lives in `AUTOML_STUDIO_HOME` (default `~/.automl_studio`): `datasets/`, `runs/<id>/` (spec, events, result, models), `llm_log/`, `settings.json`, `runtimes/` (downloaded PyTorch builds, unless another folder was chosen), `updates/` (downloaded app updates) and `window.json` (the desktop window's place).

**Design.** "Liquid Glass" panels: translucent, blurred and with a specular rim, over a loss-landscape backdrop. Bricolage Grotesque headings and Atkinson Hyperlegible Next text. Light and dark themes. A solid-panel mode follows `prefers-reduced-transparency` or the Settings toggle, and `prefers-reduced-motion` is respected. The layout works at phone widths.

**Not in this MVP:**
- OAuth sign-in for private Google Sheets, OneDrive and warehouses, scheduled re-imports, and writing predictions back to the source (#76);
- regression and time series;
- generating the plans for each hypothesis automatically (#75; plans are chosen by hand for now);
- editing hyperparameter ranges;
- the PyQt GUI, which stays as it is.
