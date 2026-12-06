"""Walk through AutoML Studio in a real browser and take a screenshot at each step (CI: .github/workflows/screenshots.yml).

    python -m automl_studio --no-browser --port 8765 &          # an empty AUTOML_STUDIO_HOME
    python tests/screenshots/capture.py --url "http://127.0.0.1:8765/?token=..." --out screenshots
    python tests/screenshots/capture.py --hosted http://127.0.0.1:4173/ --out screenshots   # the Vercel build

The local walk: upload a table, pick the target, the data checks, groups of similar rows, the plan, a live search,
pause, resume and the results with the diagram of the final model and the models about as good as the best (and its
link to the Guide, where a citation is followed to its reference and back), then the results on a phone and in the
light theme; then a regression (a numeric target): its checks, plan and results. The hosted walk: the connect page and
the demo, replayed through to its results (the Run page is checked against the recording all the way: it never shows
a trial before its time, and the plan changes once, visibly), the diagram and the same card, on a desktop and a phone,
and a citation in the Guide on the phone.
Any error in the browser console, a failed request or a step that does not appear fails the script, so this is
also an end-to-end test. Screenshots are named NN-step.png in the order taken.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from playwright.sync_api import Page, expect, sync_playwright

TIMEOUT = 30_000
FIXTURES = Path(__file__).resolve().parents[2] / "automl_studio" / "web" / "src" / "demo" / "fixtures.json"


def sample_table(path: Path) -> Path:
    """A small churn-like table: an ID column (flagged by the checks), numbers, categories and a date."""
    rng = np.random.RandomState(0)
    n = 600
    tenure = rng.randint(1, 72, n)
    plan = rng.choice(["basic", "plus", "pro"], n)
    churn = (rng.rand(n) < 1 / (1 + np.exp(0.08 * tenure - 2 + (plan == "pro") * 1.0))).astype(int)
    pd.DataFrame({"customer_id": [f"C{i:05d}" for i in range(n)], "tenure": tenure, "plan": plan,
                  "monthly_charges": rng.normal(60, 20, n).round(2),
                  "signup_date": pd.date_range("2022-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
                  "churn": np.where(churn == 1, "yes", "no")}).to_csv(path, index=False)
    return path


class Shots:
    def __init__(self, out: Path):
        self.out, self.n, self.errors = out, 0, []
        out.mkdir(parents=True, exist_ok=True)

    def watch(self, page: Page, where: str) -> None:
        page.on("console", lambda m: m.type == "error" and self.errors.append(f"{where}: console: {m.text}"))
        page.on("pageerror", lambda e: self.errors.append(f"{where}: page error: {e}"))
        page.on("requestfailed", lambda r: r.failure != "net::ERR_ABORTED"  # navigation and closed streams
                and self.errors.append(f"{where}: request failed: {r.url} {r.failure}"))

    def take(self, page: Page, name: str, full_page: bool = True, element=None) -> None:
        """A screenshot of the page, or of one element of it (``element``, a locator)."""
        self.n += 1
        page.wait_for_timeout(400)  # let transitions settle
        path = self.out / f"{self.n:02d}-{name}.png"
        if element is not None:  # cut from the whole page, so a sticky bar of a phone layout does not cover it
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(200)
            box = element.bounding_box()  # relative to the top of the page now
            page.screenshot(path=str(path), full_page=True,
                            clip=dict(x=box["x"], y=box["y"], width=box["width"], height=box["height"]))
        else:
            page.screenshot(path=str(path), full_page=full_page)
        print(f"  {path.name}", flush=True)


def heading(page: Page, text: str, timeout: int = TIMEOUT) -> None:
    expect(page.locator("main h1")).to_contain_text(text, timeout=timeout)


RASHOMON = "Models about as good as the best"


def rashomon_card(page: Page, shots: Shots, name: str, guide: bool = False) -> None:
    """The results card on the models about as good as the best: its tolerance switch works, a screenshot of it, and
    with ``guide`` its link opens the Guide article (the page then shows the Guide)."""
    card = page.get_by_role("region", name=RASHOMON)
    expect(card).to_be_visible()
    switch = card.get_by_role("group", name="Within how much of the best")
    expect(switch.get_by_role("button", name="5%")).to_have_attribute("aria-pressed", "true")  # the default
    switch.get_by_role("button", name="10%").click()
    expect(card.locator(".rash-headline")).to_contain_text("10%")
    switch.get_by_role("button", name="5%").click()
    expect(card.locator(".rash-headline")).to_contain_text("5%")
    card.scroll_into_view_if_needed()
    shots.take(page, name, element=card)
    if guide:
        card.get_by_role("button", name="read about Rashomon sets in the Guide").click()
        expect(page.get_by_role("heading", name="Rashomon sets", exact=True)).to_be_visible()
        expect(page.get_by_role("tab", name="Rashomon sets")).to_have_attribute("aria-selected", "true")


FINAL = "How the final model is built"


def composition(page: Page, shots: Shots, name: str, phone: bool = False) -> None:
    """The diagram of the final model: on a desktop a graph whose models mark their connections when hovered, on a
    phone the same as a list. A single model has a sentence instead."""
    card = page.get_by_role("region", name=FINAL)
    expect(card).to_be_visible()
    card.scroll_into_view_if_needed()
    if card.locator(".compo-node").count() == 0:
        expect(card).to_contain_text("single model")
    elif phone:
        expect(card.locator(".compo-words")).to_be_visible()
        expect(card.locator(".compo-svg")).to_be_hidden()
    else:
        nodes = card.locator(".compo-node")
        expect(nodes.last).to_contain_text("The model you get")
        nodes.first.hover()
        expect(nodes.first).to_have_attribute("data-state", "on")
        if card.locator(".compo-edge[data-state='on']").count() == 0:
            shots.errors.append(f"{name}: hovering a model marked none of its lines")
        page.mouse.move(0, 0)
    shots.take(page, name, element=card)


def settle(page: Page) -> None:
    """Wait until the page stops scrolling (a smooth scroll over a long page takes a moment)."""
    last = None
    for _ in range(40):
        page.wait_for_timeout(150)
        now = page.evaluate("scrollY")
        if now == last:
            return
        last = now


def citation_jump(page: Page, shots: Shots, name: str) -> None:
    """In the Guide's Rashomon-set article: a citation near the top goes to its entry in the long reference list at
    the end. The entry must be the cited one, marked and in view; "Back to the text" and the browser's Back return
    to the citation."""
    expect(page.get_by_role("heading", name="Rashomon sets", exact=True)).to_be_visible()
    cite = page.locator(".wiki a[href='#ref-paes2023inevitability']").first
    cite.scroll_into_view_if_needed()
    cite.click()
    marked = page.locator(".wiki .wiki-target")
    expect(marked).to_have_count(1)
    expect(marked).to_have_attribute("id", "wiki-ref-paes2023inevitability")
    expect(marked).to_contain_text("On the Inevitability of the Rashomon Effect")
    settle(page)

    def in_view(loc, what):
        box, height = loc.bounding_box(), page.viewport_size["height"]
        top = page.evaluate("() => { const r = document.querySelector('.rail').getBoundingClientRect();"
                            " return r.width > innerWidth / 2 ? r.bottom : 0; }")  # a phone's sticky bar
        if not box or box["y"] < top - 1 or box["y"] + box["height"] > height + 1:
            shots.errors.append(f"{name}: {what} is not in view after the jump: {box}, bar {top}, height {height}")
    in_view(marked, "the cited reference")
    shots.take(page, name, full_page=False)
    marked.get_by_role("button", name="Back to the text").click()
    expect(page.locator(".wiki .wiki-target")).to_have_attribute("id", cite.get_attribute("id"))
    settle(page)
    in_view(cite, "the citation, after Back to the text")
    cite.click()  # again, and back with the browser's Back button
    expect(page.locator(".wiki li.wiki-target")).to_have_count(1)
    page.evaluate("history.back()")
    expect(page.locator(".wiki .wiki-target")).to_have_attribute("id", cite.get_attribute("id"))
    expect(page.get_by_role("tab", name="Rashomon sets")).to_have_attribute("aria-selected", "true")  # still here
    page.locator("main h1").first.click()  # a click elsewhere ends the mark
    expect(page.locator(".wiki .wiki-target")).to_have_count(0)


def demo_replay(page: Page, shots: Shots) -> None:
    """Watch the demo's Run page from the start of the search to its results, against the recording: at every moment
    the trials drawn and "Models tried" are at most those the recording had by the time on the page's clock, the plan
    changes exactly once and then shows the first plan as finished, and each plan ends with its search over."""
    fx = json.loads(FIXTURES.read_text(encoding="utf-8"))
    trials = [e for e in fx["events"] if e["type"] == "trial"]
    plans, phases, problems, taken = [], set(), [], set()
    read = """() => {
      const s = document.querySelector('main section[data-phase]');  // the current plan's search
      const strip = document.querySelector('section[aria-label="Plans in this comparison"]');
      return { h: document.querySelector('main h1')?.textContent ?? '',
               arm: s ? +s.dataset.arm : null, elapsed: s ? +s.dataset.elapsed : null, phase: s?.dataset.phase,
               plan: strip ? +strip.dataset.plan : null,
               first: strip?.querySelector('li')?.dataset.state, firstText: strip?.querySelector('li')?.textContent,
               points: document.querySelectorAll('main .chart svg circle[fill="transparent"]').length,
               tried: parseInt(s?.querySelector('dd')?.textContent ?? '0') };
    }"""
    while True:
        r = page.evaluate(read)
        if r["h"].startswith("Test "):
            break
        if r["arm"] is not None and r["elapsed"] is not None:
            allowed = sum(t["arm"] == r["arm"] and t["elapsed"] <= r["elapsed"] + 0.05 for t in trials)
            if r["points"] > allowed or r["tried"] > allowed:
                problems.append(f"plan {r['arm'] + 1} at {r['elapsed']:.1f} s shows {r['points']} points and "
                                f"{r['tried']} models; the recording had {allowed} by then")
            if r["plan"] is not None and (not plans or plans[-1] != r["plan"]):
                plans.append(r["plan"])
                if r["plan"] == 1 and (r["first"] != "done" or "Finished: test" not in (r["firstText"] or "")):
                    problems.append(f"plan 2 started but plan 1 does not show its result: {r['firstText']!r}")
            phases.add((r["arm"], r["phase"]))
            for key, when in [("run-plan1", r["arm"] == 0 and 20 < r["elapsed"] < 30),
                              ("run-handover", r["arm"] == 1 and r["tried"] >= 2),
                              ("run-end", r["arm"] == 1 and r["phase"] == "testing")]:
                if when and key not in taken:
                    taken.add(key)
                    shots.take(page, f"hosted-demo-{key}", full_page=False)
        page.wait_for_timeout(250)
    if plans != [0, 1]:
        problems.append(f"the plan shown changed as {plans}, not once from plan 1 to plan 2")
    for arm in (0, 1):
        if (arm, "testing") not in phases:
            problems.append(f"plan {arm + 1}: the page never said that its search was over")
    shots.errors += [f"hosted demo replay: {x}" for x in problems[:10]]


def local_walk(p, url: str, shots: Shots) -> None:
    browser = p.chromium.launch()
    ctx = browser.new_context(viewport={"width": 1366, "height": 900}, color_scheme="dark", device_scale_factor=1)
    page = ctx.new_page()
    shots.watch(page, "local")
    page.set_default_timeout(TIMEOUT)

    page.goto(url)
    heading(page, "What do you want to predict?")
    shots.take(page, "data-empty")

    csv = sample_table(Path(tempfile.mkdtemp()) / "churn.csv")
    page.locator("input[type=file]").set_input_files(str(csv))
    target = page.locator("select.input").first
    expect(target).to_be_visible()
    target.select_option("churn")
    shots.take(page, "data-preview")

    page.get_by_role("button", name="Check the data").click()
    heading(page, "Predicting")
    shots.take(page, "check")

    page.get_by_role("button", name="Look for groups").click()
    groups = page.get_by_role("region", name="Groups in your data")
    expect(groups.get_by_label("Number of groups")).to_be_visible()
    groups.scroll_into_view_if_needed()
    shots.take(page, "check-groups", full_page=False)

    page.get_by_role("button", name="Choose a plan").click()
    heading(page, "How should the search run?")
    page.get_by_text("Quick look", exact=True).click()
    shots.take(page, "plan")

    page.get_by_role("button", name="Start the search").click()
    heading(page, "Searching")
    expect(page.get_by_role("heading", name="Every trial")).to_be_visible(timeout=90_000)
    page.wait_for_timeout(3000)
    shots.take(page, "run")

    page.get_by_role("button", name="Pause").click()
    heading(page, "Search paused")
    shots.take(page, "run-paused")
    page.get_by_role("button", name="Resume").click()
    heading(page, "Searching")

    heading(page, "Test ", timeout=240_000)  # a finished search opens its results
    expect(page.get_by_role("heading", name="Better than guessing?")).to_be_visible()
    shots.take(page, "results")
    results_url = page.url
    composition(page, shots, "results-composition")
    rashomon_card(page, shots, "results-rashomon", guide=True)
    citation_jump(page, shots, "guide-citation")

    for name, opts in [("results-light", dict(viewport={"width": 1366, "height": 900}, color_scheme="light")),
                       ("results-phone", dict(viewport={"width": 390, "height": 844}, color_scheme="dark",
                                              is_mobile=True, has_touch=True, device_scale_factor=2))]:
        c = browser.new_context(**opts)
        c.add_cookies(ctx.cookies())  # new context: carry the session cookie so results_url needs no token
        pg = c.new_page()
        shots.watch(pg, name)
        pg.goto(results_url)
        heading(pg, "Test ")
        shots.take(pg, name)
        composition(pg, shots, f"{name}-composition", phone="phone" in name)
        rashomon_card(pg, shots, f"{name}-rashomon")
        c.close()
    browser.close()


def price_table(path: Path) -> Path:
    """A small housing-like table with a numeric target, for the regression walk."""
    rng = np.random.RandomState(1)
    n = 500
    size = rng.uniform(30, 200, n).round(1)
    rooms = rng.randint(1, 6, n)
    area = rng.choice(["centre", "suburb", "village"], n)
    price = 2000 * size + 15000 * rooms + np.where(area == "centre", 80000, 0) + rng.normal(0, 25000, n)
    pd.DataFrame(dict(size_m2=size, rooms=rooms, area=area, price=price.round(-2))).to_csv(path, index=False)
    return path


def regression_walk(p, url: str, shots: Shots) -> None:
    browser = p.chromium.launch()
    ctx = browser.new_context(viewport={"width": 1366, "height": 900}, color_scheme="dark", device_scale_factor=1)
    page = ctx.new_page()
    shots.watch(page, "regression")
    page.set_default_timeout(TIMEOUT)
    # First navigation uses the launch link (setting the session cookie and redirecting away from ?token=);
    # the fragment survives the 303 redirect and opens the Data view cleanly.
    page.goto(url.split("#", 1)[0] + "#view=data")
    heading(page, "What do you want to predict?")
    page.locator("input[type=file]").set_input_files(str(price_table(Path(tempfile.mkdtemp()) / "homes.csv")))
    target = page.locator("select.input").first
    expect(target).to_be_visible()
    target.select_option("price")
    page.get_by_role("button", name="Check the data").click()
    heading(page, "Predicting")
    expect(page.get_by_role("heading", name="How the values are spread")).to_be_visible()
    shots.take(page, "regression-check")
    page.get_by_role("button", name="Look for groups").click()
    expect(page.get_by_text("on average here vs").first).to_be_visible()

    page.get_by_role("button", name="Choose a plan").click()
    heading(page, "How should the search run?")
    page.get_by_text("Quick look", exact=True).click()
    shots.take(page, "regression-plan")

    page.get_by_role("button", name="What are they? Open the model guide").click()
    heading(page, "Model guide")
    page.get_by_role("button", name="LightGBM").first.click()
    expect(page.get_by_role("heading", name="Strengths").first).to_be_visible()
    shots.take(page, "guide", full_page=False)
    page.get_by_role("tab", name="Meta-learning").click()
    expect(page.get_by_role("heading", name="Meta-learning for AutoML")).to_be_visible()
    shots.take(page, "guide-meta-learning", full_page=False)
    page.get_by_role("tab", name="Foundation models").click()
    expect(page.get_by_role("heading", name="Tabular foundation models")).to_be_visible()
    shots.take(page, "guide-foundation-models", full_page=False)
    page.get_by_role("tab", name="Rashomon sets").click()
    expect(page.get_by_role("heading", name="Rashomon sets", exact=True)).to_be_visible()
    shots.take(page, "guide-rashomon-sets", full_page=False)
    page.get_by_role("tab", name="Model families").click()
    page.get_by_role("button", name="Plan", exact=True).click()
    heading(page, "How should the search run?")
    expect(page.get_by_role("button", name="Quick look")).to_have_attribute("aria-pressed", "true")  # kept
    page.get_by_role("button", name="Start the search").click()
    heading(page, "Test RMSE", timeout=240_000)
    expect(page.get_by_role("heading", name="How close the predictions are")).to_be_visible()
    shots.take(page, "regression-results")
    browser.close()


def hosted_walk(p, url: str, shots: Shots) -> None:
    browser = p.chromium.launch()
    ctx = browser.new_context(viewport={"width": 1366, "height": 900}, color_scheme="dark")
    page = ctx.new_page()
    shots.watch(page, "hosted")
    page.set_default_timeout(TIMEOUT)
    # Vercel serves its statistics scripts under /_vercel/ on the real site; a plain file server has none, so stand
    # in for them, and record what the page asks for and tries to send
    asked, sent = [], []

    def vercel(route):
        (sent if route.request.method == "POST" else asked).append(route.request.url)
        route.fulfill(status=200, content_type="application/javascript", body="")

    page.route("**/_vercel/**", vercel)
    page.goto(url)
    heading(page, "AutoML Studio, in your browser")
    shots.take(page, "hosted-connect")
    page.get_by_text("Privacy: what this website records").click()
    page.get_by_text("No cookies, no account").wait_for()
    shots.take(page, "hosted-privacy")
    page.get_by_role("button", name="Try the demo").click()
    heading(page, "What do you want to predict?")
    shots.take(page, "hosted-demo-data")
    # the recorded run, replayed through to its results (three times faster than it ran, and its clock too)
    page.get_by_role("button", name="Check the data").click()
    heading(page, "Predicting")
    page.get_by_role("button", name="Choose a plan").click()
    heading(page, "How should the search run?")
    page.get_by_role("button", name="Start the search").click()
    heading(page, "Searching")
    expect(page.get_by_text("replayed 3 times faster than it ran")).to_be_visible()
    demo_replay(page, shots)
    heading(page, "Test ", timeout=240_000)
    shots.take(page, "hosted-demo-results")
    composition(page, shots, "hosted-demo-composition")
    rashomon_card(page, shots, "hosted-demo-rashomon")
    page.set_viewport_size({"width": 390, "height": 844})
    composition(page, shots, "hosted-demo-composition-phone", phone=True)
    rashomon_card(page, shots, "hosted-demo-rashomon-phone", guide=True)
    citation_jump(page, shots, "hosted-guide-citation-phone")
    for name in ("/_vercel/insights/script.js", "/_vercel/speed-insights/script.js"):
        if not any(u.endswith(name) for u in asked):
            shots.errors.append(f"hosted: the page did not ask for {name}")
    if any("#" in u or "?" in u or "token" in u for u in asked + sent):
        shots.errors.append(f"hosted: a statistics request carries more than the address: {asked + sent}")
    browser.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="the launch link of a running local studio, e.g. http://127.0.0.1:8765/?token=...")
    ap.add_argument("--hosted", help="the hosted build served locally, e.g. http://127.0.0.1:4173/")
    ap.add_argument("--out", default="screenshots")
    args = ap.parse_args()
    shots = Shots(Path(args.out))
    with sync_playwright() as p:
        if args.url:
            print("local studio:", flush=True)
            local_walk(p, args.url, shots)
            print("regression:", flush=True)
            regression_walk(p, args.url, shots)
        if args.hosted:
            print("hosted interface:", flush=True)
            hosted_walk(p, args.hosted, shots)
    if shots.errors:
        print("\nBrowser errors:\n" + "\n".join(shots.errors), file=sys.stderr)
        return 1
    print(f"\n{shots.n} screenshots in {args.out}, no browser errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
