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

# Settings > Runtime downloads PyTorch into the studio folder (automl_studio/runtimes.py). The app runs pip for
# that, so pip comes along whole, with its certificates and launcher templates.
if have("pip"):
    hidden += collect_submodules("pip")
    datas += collect_data_files("pip")
# PyTorch is loaded from outside the app and imports what the app itself never does. A package the app carries
# only in part would hide the rest of it from PyTorch (the app's copy is found first), so these come whole:
for mod in ["numpy", "fsspec", "filelock", "jinja2", "markupsafe", "packaging"]:
    if have(mod):
        hidden += collect_submodules(mod)


def stdlib_modules():
    """Every module of the standard library that this platform has, found on disk (nothing is imported). The
    analysis would keep only the modules the app imports; PyTorch needs others (unittest.mock, timeit, pdb...)."""
    left_out = {"tkinter", "turtle", "turtledemo", "idlelib", "test", "lib2to3", "ensurepip", "venv", "antigravity",
                "this", "pydoc_data"}
    skip_parts = {"test", "tests", "idle_test", "__pycache__", "__main__"}
    lib = Path(os.__file__).parent
    extensions = [d for d in (Path(sys.base_prefix) / "DLLs", lib / "lib-dynload") if d.is_dir()]
    names = []
    for name in sorted(getattr(sys, "stdlib_module_names", ())):
        if name.startswith("_") or name in left_out:
            continue
        package = lib / name
        if package.is_dir():
            names.append(name)
            for file in sorted(package.rglob("*.py")):
                parts = file.relative_to(lib).with_suffix("").parts
                if not skip_parts.intersection(parts) and parts[-1] != "__init__":
                    names.append(".".join(parts))
                elif not skip_parts.intersection(parts) and len(parts) > 2:
                    names.append(".".join(parts[:-1]))
        elif (lib / f"{name}.py").is_file() or name in sys.builtin_module_names or \
                any(True for d in extensions for _ in d.glob(f"{name}.*")):
            names.append(name)
    return names


hidden += stdlib_modules()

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
