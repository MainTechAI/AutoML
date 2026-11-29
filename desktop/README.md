# AutoML Studio desktop app

The same AutoML Studio, in its own window. The app starts the local server (listening on 127.0.0.1 only) and shows it in the system web view: Edge WebView2 on Windows, WebKit on macOS. The Linux build opens your default browser. Datasets, runs, models and API keys stay in `~/.automl_studio`, exactly as with `python -m automl_studio`.

## Install
1. Download the archive for your system from the [releases page](https://github.com/MainTechAI/AutoML/releases).
2. Unzip it anywhere, then start **AutoML Studio** (`AutoML Studio.exe` on Windows, `AutoML Studio.app` on macOS).

The builds are not code-signed yet, so the first start shows a warning:
- **Windows:** "Windows protected your PC". Choose *More info*, then *Run anyway*.
- **macOS:** "cannot be opened because the developer cannot be verified". Right-click the app, choose *Open*, then *Open* again. Or run `xattr -dr com.apple.quarantine "AutoML Studio.app"`.

WebView2 ships with Windows 10 and 11. If it is missing, the app opens your browser instead.

**Optional parts**
- **Text embeddings** download their model (0.2–1.1 GB) the first time a plan uses them. Models live in `~/.cache/automl_v2/embeddings`.
- **Local LLMs:** install [Ollama](https://ollama.com) or [LM Studio](https://lmstudio.ai) separately, then choose it in Settings.

## Build it yourself
```bash
pip install -r requirements-v2.txt -r requirements-studio.txt pyinstaller pywebview
pyinstaller desktop/automl_studio.spec --noconfirm
"dist/AutoML Studio/AutoML Studio" --self-test   # macOS: "dist/AutoML Studio.app/Contents/MacOS/AutoML Studio" --self-test
```

`--self-test` starts the server without a window, imports a small table, trains for 10 seconds in a separate process, and checks the test score. It writes the result to `selftest.log` in the studio folder. CI (`.github/workflows/desktop.yml`) builds and self-tests all three platforms on every change to the desktop files. Pushing a `v*` tag attaches the archives to a GitHub release.

Other options: `--browser` opens the default browser instead of a window, `--port` picks the port, and `--debug` enables the web inspector. Server warnings go to `desktop.log` in the studio folder.

## Not yet
- **Code signing and notarisation:** needs an Apple Developer ID and a Windows certificate.
- **Installers** (MSI or DMG) and **automatic updates.**
- **A smaller download:** the archive bundles Python, scikit-learn, LightGBM, XGBoost, CatBoost and the web UI.
