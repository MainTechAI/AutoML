<p align="center"><img src="docs/images/logo.svg" alt="" width="88"></p>

<h1 align="center">AutoML Studio</h1>

<p align="center">
  <b>Build classification and regression models you can trust, from a spreadsheet, without writing code.</b><br>
  A local web app and Python library: data checks that catch leakage, an AutoML search with honest test results,
  rigorous experiments, data connectors, and an optional AI assistant that works with Claude, GPT, Gemini, OpenRouter, local models, or your Claude, ChatGPT or Google AI subscription through Claude Code, Codex or Antigravity.
</p>

<p align="center">
  <a href="https://github.com/MainTechAI/AutoML/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/MainTechAI/AutoML/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://github.com/MainTechAI/AutoML/actions/workflows/studio.yml"><img alt="studio" src="https://github.com/MainTechAI/AutoML/actions/workflows/studio.yml/badge.svg"></a>
  <a href="https://pypi.org/project/automl-studio/"><img alt="PyPI" src="https://img.shields.io/pypi/v/automl-studio?color=3776ab"></a>
  <img alt="python" src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776ab">
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-GPL--3.0-0e6e73"></a>
  <a href="https://buymeacoffee.com/maintechai"><img alt="Buy Me a Coffee" src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-support-FFDD00?logo=buymeacoffee&logoColor=black"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#what-you-can-do">Features</a> ·
  <a href="#screenshots">Screenshots</a> ·
  <a href="#how-it-compares">Benchmark</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="#project-layout">Layout</a>
</p>

<p align="center">
  <img src="docs/images/hero.webp" alt="AutoML Studio results: test ROC AUC with a 95% interval, two plans compared on the same test rows, all test scores and the saved model's size and latency" width="900">
</p>

## Key results

- **Second of 14 systems** on 55 AutoML Benchmark tasks at a 5-minute budget, behind AutoGluon, and **significantly better than every other system tested** (FLAML, LightAutoML, H2O, auto-sklearn, mljar, TPOT, and TabPFN and TabICL on CPU), Holm-corrected. Second of three at 30 minutes, significantly ahead of FLAML. [Details](#how-it-compares).
- **Each improvement was measured before it became the default:** stacking, a zero-shot portfolio learned on 100 OpenML datasets outside the benchmark suite (seven turned out to be related to five of its tasks; [the result holds without those tasks](benchmarks/RESULTS.md#automl_v2-improvements-stacking-parallel-trials-learned-portfolio)), parallel trials and time-aware search were each benchmarked against the previous version on the same tasks, folds and seeds. A meta-learning warm start that showed no benefit was kept experimental.
- **A no-code app built around trustworthy evaluation:** leakage checks before training, a held-out test with confidence intervals, repeated cross-validation experiments with the corrected resampled t-test, and limits on model size and prediction time.
- **Runs on a laptop or a supercomputer:** a desktop app for Windows, macOS and Linux, and Slurm scripts used on CSC Roihu (384-core nodes).

## Why this project

- **Honest numbers.** Every score comes from rows the search never saw, with a 95% confidence interval. Comparisons use paired tests and say plainly when a difference is just noise.
- **Problems are caught before training.** Target leakage, ID columns, constant or mostly empty columns, class imbalance, rare classes and duplicates are found automatically and fixed in one click.
- **No code, no black box.** The whole flow runs in the browser, and every step shows what was tried and why.
- **Your data stays on your computer.** Everything is trained and stored locally; nothing is uploaded. The AI assistant is optional, and with a local model (Ollama, LM Studio) nothing leaves your computer at all. A cloud AI you connect gets a summary of the table, never your rows, unless you turn that on in Settings.

## Quick start

**Desktop app**

Download *AutoML Studio* for Windows, macOS or Linux from the [latest release](https://github.com/MainTechAI/AutoML/releases/latest), unzip it and start it. It opens in its own window (Windows and macOS; on Linux in your browser), and everything stays on your computer. A tray icon shows the connection, the runs in progress and CPU, RAM and GPU use, and quits the app. The builds are not code-signed yet: on Windows choose *More info → Run anyway*; on macOS right-click the app and choose *Open*. See [desktop/README.md](desktop/README.md).

**From PyPI** ([automl-studio](https://pypi.org/project/automl-studio/))

```bash
pip install "automl-studio[studio]"     # the library and the web app
automl-studio                           # opens your browser automatically (or use the link it prints)
pip install "automl-studio[desktop]"    # the same, in its own window with a tray icon: automl-studio --desktop
pip install "automl-studio[torch]"      # adds the PyTorch neural networks (CPU, or GPU: see below)
pip install automl-studio               # only the Python library (automl_v2)
```

For the neural networks on an NVIDIA GPU, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first (for example `pip install torch --index-url https://download.pytorch.org/whl/cu128`). The GPU is then used automatically, as is Apple's GPU on M-series Macs. The desktop apps don't include PyTorch, because it would more than double their size: download it in the app, under Settings > Runtime (CPU, or a CUDA build for an NVIDIA GPU). That page works for pip installs too, as an alternative to `automl-studio[torch]`.

**From a clone**

```bash
git clone https://github.com/MainTechAI/AutoML.git && cd AutoML
pip install -r requirements-v2.txt -r requirements-studio.txt
python -m automl_studio            # opens your browser (or use the link it prints); --desktop for the window (pip install pywebview pystray)
```

**Python API**

```python
from automl_v2 import AutoMLClassifier, AutoMLRegressor

clf = AutoMLClassifier(time_budget=300, metric="roc_auc",            # or accuracy, balanced_accuracy, f1, log_loss, ...
                       max_model_bytes=5_000_000, max_predict_ms=50)  # limits the saved model must meet
clf.fit(X_train, y_train)          # pandas DataFrame or numpy array; categoricals and missing values are handled
clf.predict_proba(X_test)
clf.leaderboard_                   # every trial with its score, size, latency and ensemble weight
clf.rashomon_report()              # the models about as good as the best one, and where they disagree
clf.save("model.joblib")           # the fitted predictor only; joblib.load() it anywhere

reg = AutoMLRegressor(time_budget=300, metric="rmse")                # or mae, r2: a number instead of a class
reg.fit(X_train, prices).predict(X_test)
```

**The original 2020 PyQt GUI (legacy)**

```bash
conda env create --name automl --file=requirements.yml && conda activate automl
cd auto_ml && python gui.py
```

## What you can do

The app is five steps, plus Research and Settings:

| Step | What happens |
|---|---|
| **1 Data** | A file or a connector becomes a table; you pick the column to predict, or several: each gets its own model, trained one after another, and the other columns to predict are never used as its inputs. Categories are classification; numbers (prices, amounts, durations) are regression. |
| **2 Check** | Automatic data checks, each explained, with one-click fixes, and groups of similar rows to explore. |
| **3 Plan** | Presets, an AI-proposed plan, or your own settings and limits. The Model guide explains every model family. |
| **4 Run** | A live search; every trial is plotted as it finishes. |
| **5 Results** | Test scores with intervals, how much better the model is than guessing and than simple models, the model, what it relies on, and a download. |

### 1. Bring your data

| Source | What it reads | Status |
|---|---|---|
| File on this computer | CSV, Excel, Parquet, JSON (up to 500 MB). Workbooks with several sheets: pick one, stack sheets that share columns, or import each | ✅ |
| Link to a file | the same formats at any http(s) URL | ✅ |
| Scientific datasets | 139 well-known datasets, most used first: 101 for classification from [OpenML](https://www.openml.org) (OpenML-CC18, the AutoML Benchmark tasks, classics such as iris and Titanic) and 38 for regression (the OpenML-CTR23 suite). A **Residential energy** collection adds the heating load of homes and appliance energy use (OpenML), the U.S. EIA's [RECS 2020](https://www.eia.gov/consumption/residential/data/2020/) survey of 18,496 homes (annual electricity use) and NREL's [ResStock](https://resstock.nrel.gov/datasets) simulation of 33,791 New York homes (annual site energy); the last two download from their publishers, checked against a checksum, with energy amounts, costs, weights and imputation flags left out so they can't give the answer away. Each opens with its usual target and task. The 55 benchmark tasks show our published scores, and their results page compares your run with them (`benchmarks/build_studio_catalog.py` builds the list; a weekly workflow checks that every download link still works) | ✅ |
| Google Sheets | a sheet shared "Anyone with the link can view" | ✅ |
| Database | a table or one read-only `SELECT` through SQLAlchemy (PostgreSQL, MySQL, SQL Server, SQLite, …) | ✅ |
| Cloud storage | `s3://`, `gs://`, `az://` files through fsspec | ✅ |
| Private Sheets and OneDrive (OAuth), warehouses, scheduled re-imports, writing predictions back | | 🗺️ [#76](https://github.com/MainTechAI/AutoML/issues/76) |

**Connector safety:**
- Database queries are checked to be a single `SELECT`, PostgreSQL sessions are read-only, and SQLite files open read-only.
- Imports are capped at a million rows.
- Credentials are used once for the import, never stored, and stripped from the recorded source.
- New connectors are a small plugin class; the form is generated from its fields.

### 2. Catch problems before they become a model

Before any model is trained, deterministic checks look for:
- **Target leakage:** a column that predicts the outcome almost perfectly on its own, or whose *blank vs filled* pattern reveals it, like a cancellation date that only exists for customers who left.
- **Columns that teach the wrong thing:** ID-like, constant, mostly empty.
- **Free text and many-valued categories,** which get their own treatment instead of being treated as plain categories (see below).
- **Dates:** split into year, month, weekday and hour in one click.
- **Target problems:** imbalance with metric advice, rare classes, missing labels; for a number, its distribution (histogram, quartiles) and strong skew, with advice on RMSE or MAE.
- **Category or number:** a numeric target with many values is predicted as a number (regression), one with a few values (ratings, counts) as categories; one click switches.
- **Dataset problems:** duplicate rows and very small data.

Critical fixes are on by default; everything else is your call. The AI assistant can add a second opinion (below).

**Groups in your data (clustering).** To explore a table before modelling, the Check step can split the rows into groups of similar rows:
- **Found without the target:** k-means on the usable columns. Numbers are standardised, categories one-hot encoded, and IDs, free text and dates left out. The other columns to predict and the columns your fixes drop are left out too.
- **The number of groups** is the one with the best silhouette score (2 to 8), or your choice. The app says plainly whether the groups are clearly apart or overlap.
- **What you see:**
  - a map of the rows (PCA);
  - for each group, what sets it apart, in words: “tenure” lower: 8.2 on average vs 32.4;
  - how often each outcome occurs in each group, or for a number its average and median there, against the whole table.
- **Exploration only:** the models never use the groups.

### Free text, with AI categories you review

Comment, description and ticket columns carry real signal, and every distinct sentence used to be its own category.
- **Text features, fitted inside each fold:** word and character patterns (TF-IDF reduced by SVD), or the meaning of each text from a **pretrained multilingual embedding model that runs on your computer** (fastembed/ONNX, no PyTorch: MiniLM, Qwen3-Embedding or static Model2Vec vectors; or an embedding model in Ollama or LM Studio).
- **AI categories in two levels:** an AI proposes groups and subgroups from a sample of texts and labels a few hundred of them.
  - You edit the scheme and correct labels in a review table that shows where a trained model disagrees.
  - A small local classifier learns from your reviewed labels and sorts every row. It is saved inside the model, so **prediction never calls an AI**.
  - The outcome you predict is never shown to the AI. Texts stay on your computer with Ollama or LM Studio, and go to a cloud provider only after you confirm it.
- **Many-valued categories** (store, product or postcode IDs) get frequency and cross-fitted target encoding instead of arbitrary codes. It was better in 13 of 14 model and dataset pairs we measured (Amazon_employee_access: logistic regression AUC 0.743 to 0.828; KDDCup09_appetency: histogram boosting 0.749 to 0.807).
- **Does it help?** Compare plans with and without text or categories in an experiment.

<p align="center"><img src="docs/images/text-categories.webp" alt="Review table of AI-labelled texts with the category, who labelled it, and what the trained model says" width="720"></p>

### 3. Plan the search

- **Presets** chosen from your data:
  - **Quick look** (1 min)
  - **Balanced** (5 min)
  - **Best quality** (30 min)
  - **Small and fast model** (under 2 MB and 50 ms per prediction)
- **Plain-language controls:** search time, the metric to optimise (for a number: RMSE, MAE or R², each explained), how to treat rare outcomes (class weights, threshold tuning, over- or under-sampling, SMOTE), model size and prediction-time limits, and model families.
- **Model families:** LightGBM, XGBoost, CatBoost, scikit-learn histogram boosting, random forest, extra trees, logistic regression, SVM, k-nearest neighbours, neural network (MLP). **12 more, opt-in** (the classic models of the original auto_ml; not part of the benchmarked default): linear and quadratic discriminant analysis, Gaussian naive Bayes, decision tree, AdaBoost, bagged trees, Gaussian process, SGD linear model, linear SVM, ridge, nearest centroid, and a class-frequency baseline.
- **Guide (a small wiki):** in the app (Guide in the sidebar) and in [docs/wiki](docs/wiki/README.md).
  - **Model families** ([docs/models.md](docs/models.md)): every family explained: how it works, strengths and weaknesses, when to use it, what the search tunes, and how to choose a metric.
  - **Meta-learning for AutoML** ([docs/wiki/meta-learning.md](docs/wiki/meta-learning.md)): warm starts, portfolios, transfer for Bayesian optimisation, learned optimisers, LLMs and tabular foundation models, with 94 cited papers and what this project measured.
  - **Tabular foundation models** ([docs/wiki/foundation-models.md](docs/wiki/foundation-models.md)): TabPFN, TabICL and related models paper by paper, what each was trained on, and whether that data overlaps the benchmark's test data (for TabPFN v2 it does, on six tasks, and the effect was measured).
  - **Rashomon sets** ([docs/wiki/rashomon-sets.md](docs/wiki/rashomon-sets.md)): the many models that are about as good as the best one, how they differ and how to find them, with 32 cited papers, and how many such models there were among the benchmark's 14 systems and inside automl_v2 searches.
- **Neural networks in PyTorch, on CPU or GPU** (opt-in, with `automl-studio[torch]`): an MLP, the ResNet and FT-Transformer baselines for tables (Gorishniy et al. 2021), and LSTM, GRU and 1-D CNN networks that read the columns as a sequence (offered for comparison and ordered columns, since a table's column order is arbitrary). They are tuned like any family (width, depth, dropout, learning rate, weight decay, batch size) and trained with early stopping. Inputs are clipped at 5 standard deviations, so an outlier can't throw a prediction far off. They run on an NVIDIA (CUDA) or Apple (MPS) GPU when present; GPU work is queued, so parallel trials share it safely; and saved models load on any machine with PyTorch, GPU or not.
- **Regression families:** the same boosting, forest, SVM, kNN and MLP families as regressors, with ridge regression in place of logistic regression; opt-in: lasso, elastic net, Huber (robust to outliers), decision tree, AdaBoost, bagged trees, Gaussian process, SGD, linear SVR and a mean baseline.

### 4. Search: the `automl_v2` core

- **Leak-free pipelines:** encoding, imputation, scaling and resampling are fitted inside each cross-validation fold.
- **Stratified, shuffled k-fold** with out-of-fold predictions (for regression, stratified on quantile bins of the target, so every fold sees the whole range). The returned model is the bag of fold models that was validated.
- **Text and high-cardinality columns:** text features (TF-IDF + SVD, or local sentence embeddings) and frequency + target encoding, all inside the folds; trusted feature steps such as reviewed AI categories travel inside the saved model.
- **Zero-shot portfolio, then Optuna TPE** over conditional search spaces. From a 15-minute budget up, the portfolio is 25 configurations learned on 100 OpenML datasets outside the benchmark suite; below that, each family's library defaults. Warm-start configurations are accepted (`warm_start=`).
- **Parallel trials** when single trials are cheap (TPE with a constant liar), one trial with all cores on big data.
- **Level-2 stacking:** logistic regression on the best models' logits and LightGBM on the columns plus logits (regression: ridge on the best models' predictions, and LightGBM on the columns plus predictions), cross-fitted on the same folds and offered to ensemble selection as ordinary candidates.
- **Real constraints:** model size and single-row latency are feasibility constraints, checked again on the object that is saved.
- **Greedy ensemble selection** (Caruana 2004) over out-of-fold predictions, within the size and latency limits.
- **Threshold tuning** for binary label metrics.
- **Time-aware:** configurations that can't finish in time are skipped, and trials stop at the deadline once a model exists, so a fit always returns one.
- **Robustness:** memory budgeting (oversized trials are stopped, kept models are pruned and freed memory goes back to the OS) and BLAS/OpenMP thread caps, so it is safe on 384-core HPC nodes.

### 5. Results you can act on

- **Test score from rows held out before the search**, with a 95% bootstrap interval, plus accuracy, balanced accuracy, ROC AUC, log loss, F1 and MCC.
- **Better than guessing?** The model is scored against random guessing, always giving the same answer (the most common class, or the mean and median of a number), and two simple models fitted on the same training rows (logistic or ridge regression, and a depth-3 decision tree). Each comparison has a 95% paired-bootstrap interval, and a plain verdict says whether the search beat them or whether a simple model would do (`automl_v2.baselines` in Python).
- **The model you get:** which models it combines, the saved file size, and the time for one prediction, each against your limits.
- **Labels that make sense on imbalanced data:** for two-outcome problems the decision threshold is chosen to maximise F1 on the search's validation predictions (like H2O), so a rare outcome such as churn is actually predicted. It is saved with the model.
- **What the model relies on:** permutation importance, a confusion matrix, and a leaderboard of the best trials.
- **Models about as good as the best:** how many models the search found within 1, 2, 5 or 10% of the best one (a Rashomon set), which ones, the fastest and the simplest of them, and the rows where they predict differently (`rashomon_report()` in Python; [the idea](docs/wiki/rashomon-sets.md)).
- **Use it:** download the model and a Python script that applies the same column fixes and predicts new rows.

### Feedback

**Feedback** in the sidebar sends a message to the project: an idea, a bug, praise or a question, with an optional rating.
- **Signed or anonymous.** Name and email are optional; the email is never published.
- **Anonymous means anonymous.** Your own AI model (the one in Settings; a local model works) rewrites the message in neutral English and removes names and other personal details, so your writing style can't identify you. You see and can edit the result before anything is sent, and the original never leaves your computer: the app refuses to send an anonymous message that didn't come from that rewrite. No name, email or system details are sent with it.
- **Publishing is your choice.** Messages may be published (anonymous ones as anonymous, signed ones with the name only if you gave one); untick the box to keep a message private. Nothing is published before the maintainer approves it.
- **Where it goes:** a function on [automl-lab.vercel.app](https://automl-lab.vercel.app) stores each message as a private file in a Vercel Blob store in Frankfurt (`automl_studio/web/api/`). Published messages appear under *What others said*.

### 6. Compare plans, or run a real experiment

- **Quick comparison:** up to 4 plans trained on the same rows and scored on the same test rows. Paired bootstrap, Holm correction, and a plain verdict ("within what chance alone produces").
- **Experiment mode:** every plan is searched and tested on *R × K* repeated stratified cross-validation splits. Plans are compared with the **corrected resampled t-test** (Nadeau & Bengio 2003), because CV splits share training rows and the plain t-test is overconfident. A plan that fails on a split is shown, not hidden. Nothing that looks at the target is decided outside a split: a column the leakage checks propose to drop is checked again on each split's training rows. One click then trains the winner in a single run, tested on rows that took no part in the experiment.

### 7. Optional AI assistant

The assistant works with **Anthropic Claude**, **OpenAI**, **Google Gemini**, **OpenRouter** (one key for models from many vendors), **Ollama** or **LM Studio** (local and free), and a subscription through **Claude Code**, **Codex** or **Google Antigravity** (signed in from Settings, no API key), behind one structured-output layer with schema validation and a corrective retry.

| Feature | What it does | Guard-rails |
|---|---|---|
| **Review my problem** | Explains risks in plain language: leakage, label timing, sampling, metric choice. | Fixes may only use allowed actions on existing columns. |
| **Propose a plan** | Model families, budget, metric, imbalance handling, limits and starting hyperparameters for *this* data. | Validated against the model registry; hyperparameters are checked by building the estimator; nothing is executed as code. Run it against the preset in an experiment to see if it really helps. |
| **Text categories** | Proposes two-level categories for a free-text column and labels a sample of texts; you review both, and a local classifier learns from your labels. | The target is never shown; texts leave your computer only for a cloud provider you confirm; no AI at prediction time. |
| **Research** | Searches OpenAlex and arXiv, summarises the evidence with citations, and writes a pre-registered experiment protocol (hypotheses, baselines, validation, test, minimum effect). | Citations to papers that were not retrieved are removed; "Set up this experiment" carries the protocol into the Plan step. |

**Privacy:**
- **Your data stays on your computer.** Training, models and results never leave it, and the AI assistant is off until you connect one.
- **With a local model** (Ollama, LM Studio), nothing leaves your computer at all.
- **With a cloud provider** (Claude, OpenAI, Gemini, OpenRouter, or a subscription through Claude Code, Codex or Antigravity), the AI gets a summary of the table, not the table:
  - column names and types;
  - missing and distinct counts and numeric summaries (minimum, maximum, mean, spread);
  - the outcome's categories and how often each occurs;
  - the data checks.
- **No rows are ever sent** unless you turn on *Let the AI see sample rows* in Settings. Then it also gets the first five rows and each column's most common values.
- **AI text categories** are the one feature that needs actual texts: it sends a sample of the text column you chose, and asks you to confirm before using a cloud provider.
- Every prompt and answer is logged locally.
- API keys live in the OS keychain (or a user-only file) and never reach the browser in full.
- Calling Claude directly needs an API key. A Claude subscription is used only through Claude Code, Anthropic's own signed-in CLI; the same goes for ChatGPT through Codex and Google AI through Antigravity.

### 8. Built to be safe and fast to use

- **Local by default:** the server listens on 127.0.0.1 only, rejects foreign Host headers (DNS rebinding), and every API call needs a per-session token. The page that carries the token is served only to a browser the studio opened itself or one opened with the link it prints, so another user of the same computer gets nothing; the studio folder is readable only by you. The page may load scripts only from the app itself and cannot be framed by another site. The threat model is in [SECURITY.md](SECURITY.md).
- **Responsive:** runs execute in their own process with live progress over server-sent events, so the UI never freezes. A search can be paused (it is frozen, and its time budget waits) and resumed, and a stopped search can be started again.
- **Liquid Glass design:** translucent, blurred panels over a loss landscape where each trial lands as a point of light.
- **Accessible:** light and dark themes, a solid-panel mode (`prefers-reduced-transparency`), reduced motion respected, and keyboard focus visible. Works on phones.
- **Shareable state:** links keep their place (the URL restores the step, dataset, target and run).
- **No statistics in the app.** The installed app reports nothing to anyone. It makes two kinds of outside requests that carry nothing about you or your data: a check for a newer version on GitHub (at start and every six hours; switch it off in Settings), and, only when you ask for it, the PyTorch download from download.pytorch.org. Only the website ([automl-lab.vercel.app](https://automl-lab.vercel.app)) counts visits and measures its loading speed, without cookies and without anything from your data or the pairing link; see [what it records](automl_studio/web/README.md#privacy).

### 9. A reproducible benchmark

[`benchmarks/`](benchmarks/README.md) runs 14 AutoML systems on the AutoML Benchmark tasks:
- one JSON result per run: test metrics, real fit time, saved-model size and latency;
- Slurm scripts for HPC clusters (tested on CSC Roihu);
- one container spec per framework;
- AMLB-style aggregation with ranks, intervals and Wilcoxon tests.

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="docs/images/data.webp" alt="Data step with a table preview and the column to predict"><br><sub><b>Data.</b> Drop a file and preview it.</sub></td>
    <td width="50%"><img src="docs/images/connectors.webp" alt="Database connector form"><br><sub><b>Connectors.</b> Links, Google Sheets, databases and cloud storage.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/images/check.webp" alt="Data checks: leakage, ID column, constant column, dates"><br><sub><b>Check.</b> The leaking cancellation date and the ID column are caught before training.</sub></td>
    <td><img src="docs/images/plan.webp" alt="Plan step with presets, settings and the experiment option"><br><sub><b>Plan.</b> Presets, limits, model families, and quick or rigorous comparison.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/images/run.webp" alt="Live search with the score of every trial"><br><sub><b>Run.</b> Every trial as it finishes, coloured and shaped by model family, with the best so far.</sub></td>
    <td><img src="docs/images/experiment.webp" alt="Experiment result with means, intervals and per-split scores"><br><sub><b>Experiment.</b> Repeated cross-validation with the corrected t-test.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/images/dark.webp" alt="Results in dark mode"><br><sub><b>Dark mode.</b></sub></td>
    <td><img src="docs/images/settings.webp" alt="Settings with four AI providers and privacy options"><br><sub><b>Settings.</b> Four AI providers, privacy and appearance.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/images/research.webp" alt="Research step"><br><sub><b>Research.</b> Literature search to an experiment protocol.</sub></td>
    <td align="center"><img src="docs/images/mobile.webp" alt="Data checks on a phone" width="260"><br><sub><b>On a phone.</b></sub></td>
  </tr>
</table>

## How it compares

55 classification tasks from the AutoML Benchmark (OpenML suite 271), 8 cores and 16 GB per run, on the CSC Roihu supercomputer. Each system is compared with automl_v2 task by task (Wilcoxon signed-rank test, Holm-corrected). Full tables, protocol and raw results: [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

**5-minute budget, 14 systems**

| System | Mean rank (lower is better) | Best of all systems on | Head-to-head with automl_v2 (tasks won / lost) |
|---|---|---|---|
| AutoGluon 1.6 (best quality) | **2.75** | 14 tasks | AutoGluon wins, 40 / 15 (significant) |
| **automl_v2 (this project)** | **4.21** | 5 tasks | *reference* |
| FLAML 2.8 | 6.20 | 0 | automl_v2 wins, 41 / 14 (significant) |
| LightAutoML 0.4 | 6.35 | 3 | automl_v2 wins, 39 / 16 (significant) |
| H2O AutoML 3.46 | 6.64 | 2 | automl_v2 wins, 46 / 9 (significant) |
| auto-sklearn 0.15 | 6.68 | 3 | automl_v2 wins, 39 / 16 (significant) |
| mljar-supervised 1.3 | 6.79 | 0 | automl_v2 wins, 41 / 14 (significant) |
| CatBoost (defaults, no tuning) | 7.18 | 2 | automl_v2 wins, 44 / 11 (significant) |
| TabICL v2 (foundation model, CPU) | 7.25 | **18** | automl_v2 wins, 29 / 26 (significant) |
| TabPFN v2 (foundation model, CPU) | 7.53 | 6 | automl_v2 wins, 34 / 21 (significant) |
| LightGBM and random forest defaults, TPOT 1.1 | 9.87–11.17 | 0–1 | automl_v2 wins, 52–53 / 2–3 (significant) |
| original `auto_ml` (2020) | 11.82 | 0 | automl_v2 wins, 53 / 2 (significant) |

**30-minute budget:** AutoGluon 1.40, **automl_v2 2.08**, FLAML 2.52 (mean rank among three). automl_v2 beats FLAML on 39 of 55 tasks and loses to AutoGluon on 42; both differences are significant.

**How to read it:**
- **AutoGluon is clearly ahead,** with larger and slower models: at 5 minutes, 364 MB and 0.5 s per row, against 173 MB and 0.35 s for automl_v2.
- **automl_v2 is second, and significantly better than every other system,** including the other open-source AutoML frameworks.
- **The foundation models are the surprise.** On CPU with 16 GB, TabICL ran out of memory on 72 of its 165 runs, yet it had the single best score on 18 tasks, more than any other system. **On a GPU it finishes every run in seconds and ranks first of the 14 systems** (mean rank 2.87, against 3.03 for AutoGluon and 4.57 for automl_v2; best score on 30 tasks). It used a GPU and the others did not, so this shows the headroom, not a like-for-like result: see [the GPU run](benchmarks/RESULTS.md#foundation-models-on-a-gpu-gh200-55-tasks).
- **What automl_v2 adds is what the app is built around:** limits on the deployed model, leak checks and honest evaluation.

## Architecture

```mermaid
flowchart LR
  subgraph Browser
    UI["React UI<br/>no code"]
  end
  subgraph Local server
    API["FastAPI<br/>localhost,<br/>session token"]
    PROF["Data checks<br/>leakage, IDs,<br/>imbalance"]
    CONN["Connectors<br/>files, Sheets,<br/>SQL, cloud"]
    AI["AI assistant<br/>Claude, GPT,<br/>Gemini, local"]
    LIT["OpenAlex<br/>+ arXiv"]
    RUN["Run process<br/>held-out test<br/>or repeated CV"]
  end
  CORE["automl_v2<br/>leak-free CV,<br/>portfolio + TPE,<br/>ensembles"]
  UI <-->|HTTP| API
  API --> PROF & CONN & AI & RUN
  AI --> LIT
  RUN --> CORE
  RUN -.->|progress events, SSE| API
```

## Roadmap

| Area | Status | Tracking |
|---|---|---|
| Web app, no-code flow, Liquid Glass design, desktop app (Windows, macOS, Linux) | ✅ shipped; 🗺️ code signing, auto-update | [#73](https://github.com/MainTechAI/AutoML/issues/73) |
| AI assistant (review, plan) across four vendors | ✅ shipped | [#74](https://github.com/MainTechAI/AutoML/issues/74) |
| Research agent and rigorous experiments | ✅ literature search, protocols, repeated-CV experiments; 🗺️ automatic plans per hypothesis | [#75](https://github.com/MainTechAI/AutoML/issues/75) |
| Data connectors | ✅ files, links, Google Sheets, SQL, cloud storage; 🗺️ OAuth, warehouses, scheduled re-imports, write-back | [#76](https://github.com/MainTechAI/AutoML/issues/76) |
| Stacking, parallel trials, time-aware search | ✅ shipped, benchmarked on CSC | [#79](https://github.com/MainTechAI/AutoML/issues/79) |
| Faster prediction (refit on all data, distillation, ONNX), hard trial deadlines | 🗺️ planned | [#79](https://github.com/MainTechAI/AutoML/issues/79) |
| Spark, Ray, Dask, Slurm, Kubernetes, warehouses | 🗺️ planned | [#77](https://github.com/MainTechAI/AutoML/issues/77) |
| More HPO samplers through Optuna/OptunaHub, and a benchmark of HPO algorithms (TPE, CMA-ES, GP-BO, SMAC, HEBO, BOHB/DEHB) | 🗺️ planned | [#78](https://github.com/MainTechAI/AutoML/issues/78), [#104](https://github.com/MainTechAI/AutoML/issues/104) |
| AutoGluon as an optional engine in Studio | 🗺️ planned | [#103](https://github.com/MainTechAI/AutoML/issues/103) |
| Meta-learning: literature review and a state-of-the-art approach | 🚧 in progress | |
| Benchmark: foundation models on GPU (TabPFN, TabICL), 1-hour budgets, regression tasks | 🚧 14 systems and the GPU runs done; 1-hour budgets and regression next | [#80](https://github.com/MainTechAI/AutoML/issues/80) |
| Portfolio learned across datasets (replacing meta-learning) | ✅ shipped, used from 15-minute budgets | [benchmarks/RESULTS.md](benchmarks/RESULTS.md) |
| pip packaging: `pyproject.toml`, optional extras, `automl-studio` command | ✅ on [PyPI](https://pypi.org/project/automl-studio/); conda-forge in review | [#94](https://github.com/MainTechAI/AutoML/issues/94) |
| Neural networks in PyTorch (MLP, ResNet, FT-Transformer, LSTM, GRU, 1-D CNN) on CPU or GPU | ✅ opt-in, not yet benchmarked | |
| Time-aware and grouped validation splits (dates, repeated customer IDs) | 🗺️ planned | [#95](https://github.com/MainTechAI/AutoML/issues/95) |
| Text columns, AI categories with review, high-cardinality encodings | ✅ shipped; 🗺️ native categoricals in GBDTs | [#96](https://github.com/MainTechAI/AutoML/issues/96) |
| Misuse guardrails for local models, EU AI Act support | 🗺️ planned | [#98](https://github.com/MainTechAI/AutoML/issues/98) |
| Regression: `AutoMLRegressor` and every studio step (checks, plans, runs, experiments, results with predicted against actual) | ✅ not yet benchmarked like classification | [#81](https://github.com/MainTechAI/AutoML/issues/81) |
| Time series, explainability and model cards, MLflow, deployment | 🗺️ planned | [#81](https://github.com/MainTechAI/AutoML/issues/81) |

✅ available · 🚧 in progress · 🗺️ planned. Ideas and pull requests are welcome; open an issue first for larger changes.

## Project layout

| Path | What it is |
|---|---|
| [`automl_studio/`](automl_studio/README.md) | The web app: FastAPI backend (`server.py`, `runner.py`, `profiling.py`, `connectors.py`, `assistant.py`, `llm.py`) and the React UI (`web/`, built into `static/`). |
| [`automl_v2/`](automl_v2/README.md) | The search core and Python API (`AutoMLClassifier`, `AutoMLRegressor`). |
| [`benchmarks/`](benchmarks/README.md) | Benchmark runner, Slurm scripts, container specs, aggregation and [results](benchmarks/RESULTS.md). |
| `auto_ml/` | The original 2020 engine and PyQt desktop GUI. |
| `meta_learning/` | OpenML meta-features and evaluation parsers for the legacy warm start (experimental). |
| `tests/` | `pytest` suites for everything above; CI runs them on Python 3.11–3.13. |

## Development

```bash
pip install -r requirements-ci.txt -r requirements-studio.txt
python -m pytest -q tests                      # all suites

cd automl_studio/web && npm install
npm run dev                                    # Vite on :5173, proxies /api to `python -m automl_studio`
npm run build                                  # type-checks and writes automl_studio/static (committed)
```

Dependabot keeps dependencies current, and a weekly CI run catches breaking upstream releases.

## History

- **2019–2020:** started as a bachelor's thesis, a PyQt desktop AutoML app with hyperopt TPE over scikit-learn models, model-size and prediction-time limits, and top-N model export ([thesis](http://omega.sp.susu.ru/publications/bachelorthesis/2019_403_shchukinma.pdf), [slides](http://omega.sp.susu.ru/publications/bachelorthesis/2019_403_shchukinma_slides.pdf), [presentation](presentation_RU.pdf), in Russian).
- **LUT special assignment:** added a Dataset2Vec-style meta-learning warm start over 512 OpenML datasets, bagging and voting ensembles, and imbalanced-data resampling. The meta-learning is now marked **experimental**: on 52 held-out datasets it showed no measurable benefit over defaults ([details](benchmarks/RESULTS.md)).
- **2026:**
  - correctness fixes to the original engine;
  - the `automl_v2` core;
  - AutoML Studio;
  - the benchmark.

<details>
<summary>The original desktop GUI</summary>

![GUI](https://user-images.githubusercontent.com/52529117/196767944-3cf55608-d093-4b75-bccd-8d2ed4d20398.png)
![GUI settings](https://user-images.githubusercontent.com/52529117/196767946-f5ef7d41-5e00-4878-8639-af99a369ac6e.png)
![GUI results](https://user-images.githubusercontent.com/52529117/196767947-fa5e26ec-e7dc-4377-b429-09d52c7cf895.png)

Upload a dataset and a column-description file, choose algorithms, a metric, and time and size limits, then click Start. The best N models are saved to the results folder. Meta-learning, ensembling and resampling are available through `ModelSelection` keyword arguments ([examples](auto_ml/examples)).
</details>

## License

[GPL-3.0](LICENSE)
