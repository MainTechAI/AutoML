"""Every library and font bundled into the built web interface ships with its license (LICENSES/)."""
import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LICENSES = ROOT / "LICENSES"
# bundled with a dependency rather than listed in package.json
TRANSITIVE = {"react-dom": ["scheduler"]}
# used only by the hosted site's server functions (api/), never bundled into the web interface
SERVER_ONLY = {"@vercel/blob"}


def _file(name: str) -> Path:
    if name.startswith("@fontsource"):
        return LICENSES / f"font-{name.split('/')[-1]}.txt"
    return LICENSES / f"{name.lstrip('@').replace('/', '-')}.txt"  # @vercel/analytics -> vercel-analytics.txt


def test_every_bundled_dependency_has_its_license_file():
    deps = json.loads((ROOT / "automl_studio" / "web" / "package.json").read_text(encoding="utf-8"))["dependencies"]
    names = (set(deps) - SERVER_ONLY) | {t for d in deps for t in TRANSITIVE.get(d, [])}
    missing = [n for n in sorted(names) if not _file(n).is_file()]
    assert not missing, f"add the license of {missing} to LICENSES/ (and the table in LICENSES/README.md)"
    table = (LICENSES / "README.md").read_text(encoding="utf-8")
    for n in names:
        assert _file(n).name in table
        text = _file(n).read_text(encoding="utf-8")
        assert re.search(r"MIT License|SIL Open Font License|Apache License", text)


def test_the_package_ships_them():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "LICENSES/*.txt" in meta["project"]["license-files"]
    assert "LICENSES" in meta["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
