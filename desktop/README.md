# AutoML Studio desktop app

The same AutoML Studio, in its own window. The app starts the local server (listening on 127.0.0.1 only) and shows it in the system web view: Edge WebView2 on Windows, WebKit on macOS. The Linux build opens your default browser. Datasets, runs, models and API keys stay in `~/.automl_studio`, exactly as with `python -m automl_studio`.

## Install
1. Download the archive for your system from the [releases page](https://github.com/MainTechAI/AutoML/releases).
2. Unzip it anywhere, then start **AutoML Studio** (`AutoML Studio.exe` on Windows, `AutoML Studio.app` on macOS).

The builds are not code-signed yet, so the first start shows a warning:
- **Windows:** "Windows protected your PC". Choose *More info*, then *Run anyway*.
- **macOS:** "cannot be opened because the developer cannot be verified". Right-click the app, choose *Open*, then *Open* again. Or run `xattr -dr com.apple.quarantine "AutoML Studio.app"`.

WebView2 ships with Windows 10 and 11. If it is missing, the app opens your browser instead.

## Tray icon
AutoML Studio puts an icon in the system tray (on Windows, it may be under the ^ arrow next to the clock; drag it
onto the taskbar to keep it visible). It gets a green dot while runs are in progress. Its menu shows:
- **Connection:** whether the app window, a browser tab or the [online interface](../automl_studio/web/README.md)
  is open and talking to the studio. Open pages check in every 20 seconds.
- **Runs in progress,** each with elapsed time and planned search time (paused runs say so; paused time does not count).
- **CPU and RAM** of the computer, plus the RAM the studio and its runs use. **GPU** use and memory if there is
  an NVIDIA GPU (read with `nvidia-smi`, which comes with the driver). Training itself runs on the CPU.
- **Open AutoML Studio**, **Open online interface** (already connected to this computer), **Stop all runs**, and
  **Quit AutoML Studio**, which stops the runs and closes the app.

Closing the window also quits the app. The exception is when runs are in progress: then the window hides, the
runs carry on, and the tray icon says so. Click the icon to bring the window back.

The window opens where it was closed: position, size and whether it was maximised are kept in `window.json` in the
studio folder. If that place is no longer on any screen (a monitor was unplugged), it opens centred instead.

## Updates
The app asks GitHub for the latest release when it starts and then every six hours (one request to GitHub's public
API, with nothing about you or your data). When there is a newer version it downloads the archive for your system
into `updates` in the studio folder, checks its SHA-256 against the one the release publishes, and unpacks it.
Settings > Updates then offers **Restart and update**: the app closes, the new version replaces the program files
(the executable and `_internal`, or the `.app` on macOS) and starts. Your datasets, runs and settings are not
touched. If the swap fails, the old files are put back and the old version starts; `update.log` in the studio
folder says what happened. Switch off *Check for updates automatically* in Settings to stop the checks. If the
app's folder cannot be written, Settings links to the download instead.

The update is checked against the release's checksum, not yet against a code-signing certificate.

## Runtime (PyTorch)
The neural-network families (MLP, ResNet, FT-Transformer, LSTM, GRU, 1-D CNN) need PyTorch, which the app does not
include. Settings > Runtime lists the builds that fit your computer: CPU (about 0.1 GB download), and one per CUDA
version for an NVIDIA GPU (over 2 GB). **Download** installs the chosen build from PyTorch's own package index
(`download.pytorch.org`, wheels only) into `runtimes` in the studio folder (or a folder you choose with **Change folder**, say on a disk with more room), then checks it in a separate process by
training a tiny network, on the GPU too when there is one. Only a build that passes is used. You can switch between
installed builds or remove them there. If PyTorch is already installed in the Python environment (pip installs),
that one is used and nothing is downloaded.

**Optional parts**
- **Text embeddings** download their model (0.2–1.1 GB) the first time a plan uses them. Models live in `~/.cache/automl_v2/embeddings`.
- **Local LLMs:** install [Ollama](https://ollama.com) or [LM Studio](https://lmstudio.ai) separately, then choose it in Settings.

## Build it yourself
```bash
pip install -r requirements-v2.txt -r requirements-studio.txt pyinstaller pywebview pystray pillow
pyinstaller desktop/automl_studio.spec --noconfirm
"dist/AutoML Studio/AutoML Studio" --self-test   # macOS: "dist/AutoML Studio.app/Contents/MacOS/AutoML Studio" --self-test
```

`--self-test` starts the server without a window, imports a small table, trains for 10 seconds in a separate process, and checks the test score. The packaged app also checks that the tray icon can be built, that the bundled pip (used to download PyTorch) runs, and, on Windows, that the native window's .NET parts load even after the files were marked as downloaded. It writes the result to `selftest.log` in the studio folder. CI (`.github/workflows/desktop.yml`) builds and self-tests all three platforms on every change to the desktop files. Pushing a `v*` tag attaches the archives to a GitHub release.

Release signing (macOS Developer ID + notarisation, Windows SignPath) is wired into the workflow and stays off until secrets are configured; see [SIGNING.md](SIGNING.md).

Other options: `--browser` opens the default browser instead of a window, `--port` picks the port, and `--debug` enables the web inspector. Server warnings go to `desktop.log` in the studio folder.

## Not yet
- **Code signing and notarisation:** needs an Apple Developer ID and a Windows certificate.
- **Installers** (MSI or DMG).
- **A smaller download:** the archive bundles Python, scikit-learn, LightGBM, XGBoost, CatBoost and the web UI.
