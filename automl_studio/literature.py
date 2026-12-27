"""Literature search over free scholarly APIs (OpenAlex and arXiv). No key needed.

Returns normalised records with a stable ``id`` the research report must cite; the report generator drops any
citation that is not one of these ids, so the model cannot invent papers.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import httpx

UA = {"User-Agent": "automl-studio/0.1 (literature search)"}


def _abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    words = sorted((pos, w) for w, positions in inv.items() for pos in positions)
    return " ".join(w for _, w in words)


def openalex(query: str, limit: int = 12, since: int = 2015) -> list[dict]:
    r = httpx.get("https://api.openalex.org/works", headers=UA, timeout=30, params={
        "search": query, "per-page": limit, "filter": f"from_publication_date:{since}-01-01,type:article|preprint",
        "select": "id,title,publication_year,cited_by_count,doi,abstract_inverted_index,primary_location,authorships"})
    r.raise_for_status()
    out = []
    for w in r.json().get("results", []):
        src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
        out.append(dict(id="oa:" + w["id"].rsplit("/", 1)[-1], title=w.get("title") or "", year=w.get("publication_year"),
                        citations=w.get("cited_by_count", 0), venue=src,
                        url=w.get("doi") or w["id"], abstract=_abstract(w.get("abstract_inverted_index"))[:1500],
                        authors=[name for a in (w.get("authorships") or [])[:4]
                                 if (name := (a.get("author") or {}).get("display_name"))]))
    return out


def arxiv(query: str, limit: int = 8) -> list[dict]:
    terms = " AND ".join(f"all:{t}" for t in re.findall(r"[A-Za-z0-9\-]+", query)[:8])
    r = httpx.get("https://export.arxiv.org/api/query", headers=UA, timeout=30, params={
        "search_query": terms, "max_results": limit, "sortBy": "relevance"})
    r.raise_for_status()
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(r.text).findall("a:entry", ns):
        url = e.findtext("a:id", default="", namespaces=ns)
        out.append(dict(id="arxiv:" + url.rsplit("/", 1)[-1], title=" ".join(e.findtext("a:title", "", ns).split()),
                        year=int(y) if (y := e.findtext("a:published", "", ns)[:4]).isdigit() else None, citations=None, venue="arXiv", url=url,
                        abstract=" ".join(e.findtext("a:summary", "", ns).split())[:1500],
                        authors=[a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)[:4]]))
    return out


def search(query: str, limit: int = 15) -> tuple[list[dict], list[str]]:
    """Combined, de-duplicated results and a list of sources that failed (reported, never hidden)."""
    papers, failed = [], []
    for name, fn in (("OpenAlex", openalex), ("arXiv", arxiv)):
        try:
            papers += fn(query)
        # an answer in an unexpected form fails that source, not the whole search
        except (httpx.HTTPError, ET.ParseError, ValueError, KeyError, TypeError, AttributeError) as e:
            failed.append(f"{name}: {type(e).__name__}")
    seen, unique = set(), []
    for p in papers:
        key = re.sub(r"\W+", "", p["title"].lower())[:80]
        if key and key not in seen:
            seen.add(key)
            unique.append(p)
    unique.sort(key=lambda p: (-(p["citations"] or 0) if p["citations"] is not None else 0, -(p["year"] or 0)))
    return unique[:limit], failed
