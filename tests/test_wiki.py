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


def test_a_citation_label_names_one_reference():
    """Two works with the same author and year (e.g. Black et al. 2022) are told apart as 2022a and 2022b, in the
    citations and in the reference list, so a reader can see which entry a citation means."""
    build = _build()
    refs = json.loads((WIKI / "references.json").read_text(encoding="utf-8"))
    fake = {"x": dict(authors=["A. Black", "B. C", "H. I"], year=2022, title="Beta"),
            "y": dict(authors=["D. Black", "E. F", "J. K"], year=2022, title="Alpha"),
            "z": dict(authors=["G. White"], year=2022, title="Gamma")}
    assert build.labels(["x", "y", "z"], fake) == {"y": "2022a", "x": "2022b", "z": "2022"}  # by title
    for src in sorted(WIKI.glob("*.src.md")):
        out = build.build(src, refs)
        cites = set(re.findall(r"\[([^\]]+)\]\(#ref-([^)]+)\)", out))
        label_of = {}
        for label, key in cites:
            assert label_of.setdefault(label, key) == key, (src.name, label)  # one label, one reference
        for label, key in cites:
            year = label.rsplit(" ", 1)[1]
            assert f'<a id="ref-{key}"></a>' in out and f"({year})." in out.split(f'<a id="ref-{key}"></a>')[1].split("\n")[0]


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
