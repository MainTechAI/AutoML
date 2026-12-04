"""The wiki articles are built from their sources, and every citation resolves to a reference with a link."""
import importlib.util
import json
import re
from pathlib import Path

WIKI = Path(__file__).resolve().parents[1] / "docs" / "wiki"


def _build():
    spec = importlib.util.spec_from_file_location("wiki_build", WIKI / "build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_articles_are_up_to_date_and_citations_resolve():
    build = _build()
    refs = json.loads((WIKI / "references.json").read_text(encoding="utf-8"))
    sources = sorted(WIKI.glob("*.src.md"))
    assert sources
    for src in sources:
        out = build.build(src, refs)  # raises on an unknown key
        built = (WIKI / src.name.replace(".src.md", ".md")).read_text(encoding="utf-8").replace("\r\n", "\n")
        assert built == out, f"run: python docs/wiki/build.py ({src.name})"
        cited = set(re.findall(r"\(#ref-([^)]+)\)", out))
        listed = set(re.findall(r'<a id="ref-([^"]+)"></a>', out))
        assert cited and cited == listed  # every citation has its entry, and only cited works are listed


def test_every_reference_has_a_title_year_authors_and_a_link():
    refs = json.loads((WIKI / "references.json").read_text(encoding="utf-8"))
    for key, r in refs.items():
        assert r["title"] and 1930 < r["year"] < 2100 and r["authors"], key
        assert r["url"] and r["url"].startswith("https://"), key


def test_internal_links_point_to_headings():
    slug = lambda h: re.sub(r"\s+", "-", re.sub(r"[^\w\s-]", "", h.lower())).strip("-")  # noqa: E731
    for src in sorted(WIKI.glob("*.src.md")):
        text = (WIKI / src.name.replace(".src.md", ".md")).read_text(encoding="utf-8")
        headings = {slug(h) for h in re.findall(r"^#{1,4} (.+)$", text, re.M)}
        for target in re.findall(r"\]\(#(?!ref-)([^)]+)\)", text):
            assert target in headings, (src.name, target)


def test_every_article_is_listed_in_the_index_and_in_the_app():
    index = (WIKI / "README.md").read_text(encoding="utf-8")
    app = (WIKI.parents[1] / "automl_studio" / "web" / "src" / "views" / "GuideView.tsx").read_text(encoding="utf-8")
    for src in sorted(WIKI.glob("*.src.md")):
        name = src.name.replace(".src.md", ".md")
        assert f"]({name})" in index, name
        assert f"docs/wiki/{name}?raw" in app, name
