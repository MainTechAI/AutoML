# PyInstaller spec for the AutoML Studio desktop app:  pyinstaller desktop/automl_studio.spec --noconfirm
# Builds a folder app (faster start than one file): dist/AutoML Studio/ (Windows, Linux) or AutoML Studio.app (macOS).
import os
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).parent  # noqa: F821 (SPECPATH is set by PyInstaller)
NAME = "AutoML Studio"
# the package's version, read from its source: nothing is imported, and the bundle cannot lag behind a release
VERSION = re.search(r'^__version__ = "([^"]+)"', (ROOT / "automl_studio" / "__init__.py").read_text(encoding="utf-8"),
                    re.MULTILINE).group(1)
optional = ["lightgbm", "xgboost", "catboost", "fastembed", "onnxruntime", "tokenizers", "openpyxl", "pyarrow",
            "sqlalchemy", "anthropic", "openai", "google.genai", "keyring", "webview", "fsspec", "pystray", "PIL",
            "psutil"]


def have(mod):
    try:
        __import__(mod)
        return True
    except Exception as e:  # noqa: BLE001 - say why: a library that is installed but cannot load is left out
        print(f"automl_studio.spec: leaving out {mod}: {type(e).__name__}: {e}")
        return False


datas = [(str(ROOT / "automl_studio" / "static"), "automl_studio/static"),
         (str(ROOT / "automl_v2" / "portfolio.json"), "automl_v2"),
         (str(ROOT / "automl_studio" / "catalog.json"), "automl_studio"),  # scientific datasets
         (str(ROOT / "LICENSE"), "."), (str(ROOT / "LICENSES"), "LICENSES"),  # ours and the web UI's bundles
         (str(ROOT / "desktop" / "icon.png"), "desktop")]  # the tray icon
binaries = []
hidden = collect_submodules("automl_studio") + collect_submodules("automl_v2") + collect_submodules("uvicorn") + [
    "imblearn", "optuna", "httpx", "multipart"]
bundled = [m for m in optional if have(m)]
print("automl_studio.spec: optional libraries bundled:", ", ".join(bundled))
for mod in ["optuna", "imblearn", "sklearn"] + bundled:
    datas += collect_data_files(mod)
    binaries += collect_dynamic_libs(mod)
    hidden.append(mod)
if have("pystray"):
    hidden += collect_submodules("pystray")  # the platform backend is imported by name at run time

a = Analysis(  # noqa: F821
    [str(ROOT / "desktop" / "launcher.py")],
    pathex=[str(ROOT)],
    datas=datas,
    binaries=binaries,
    hiddenimports=hidden,
    excludes=["tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "matplotlib", "IPython", "notebook", "torch",
              "tensorflow", "auto_ml", "meta_learning", "pytest",
              # never used by the app: uvicorn[standard] extras (the app runs asyncio + h11, no WebSocket, no
              # reload), CatBoost's optional plotting, and NVIDIA libraries for multi-GPU XGBoost
              "uvloop", "httptools", "websockets", "watchfiles", "plotly", "nvidia"],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821
icon = str(ROOT / "desktop" / ("icon.icns" if sys.platform == "darwin" else "icon.ico"))
# macOS Developer ID signing: COLLECT and BUNDLE inherit codesign_identity and entitlements_file from EXE,
# and PyInstaller enables hardened runtime (--options=runtime) and timestamps whenever an identity is set.
# Without MACOS_SIGN_IDENTITY, both stay None and the build matches an unsigned local build.
codesign_identity = (os.environ.get("MACOS_SIGN_IDENTITY") or None) if sys.platform == "darwin" else None
entitlements_file = str(ROOT / "desktop" / "entitlements.plist") if codesign_identity else None
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name=NAME, console=False, icon=icon,  # noqa: F821
          disable_windowed_traceback=False, codesign_identity=codesign_identity,
          entitlements_file=entitlements_file)
coll = COLLECT(exe, a.binaries, a.datas, name=NAME)  # noqa: F821
if sys.platform == "darwin":
    app = BUNDLE(coll, name=f"{NAME}.app", icon=icon, bundle_identifier="org.maintechai.automlstudio",  # noqa: F821
                 info_plist={"NSHighResolutionCapable": True, "CFBundleShortVersionString": VERSION,
                             "LSMinimumSystemVersion": "12.0"})
