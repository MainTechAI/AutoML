"""Walk through AutoML Studio in a real browser and take a screenshot at each step (CI: .github/workflows/screenshots.yml).

    python -m automl_studio --no-browser --port 8765 &          # an empty AUTOML_STUDIO_HOME
    python tests/screenshots/capture.py --url http://127.0.0.1:8765/ --out screenshots
    python tests/screenshots/capture.py --hosted http://127.0.0.1:4173/ --out screenshots   # the Vercel build

The local walk: upload a table, pick the target, the data checks, groups of similar rows, the plan, a live search,
pause, resume and the results with the models about as good as the best (and its link to the Guide), then the results
on a phone and in the light theme; then a regression (a numeric target): its checks, plan and results. The hosted
walk: the connect page and the demo, replayed through to its results and the same card, on a desktop and a phone.
Any error in the browser console, a failed request or a step that does not appear fails the script, so this is
also an end-to-end test. Screenshots are named NN-step.png in the order taken.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from playwright.sync_api import Page, expect, sync_playwright

TIMEOUT = 30_000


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
    rashomon_card(page, shots, "results-rashomon", guide=True)

    for name, opts in [("results-light", dict(viewport={"width": 1366, "height": 900}, color_scheme="light")),
                       ("results-phone", dict(viewport={"width": 390, "height": 844}, color_scheme="dark",
                                              is_mobile=True, has_touch=True, device_scale_factor=2))]:
        c = browser.new_context(**opts)
        pg = c.new_page()
        shots.watch(pg, name)
        pg.goto(results_url)
        heading(pg, "Test ")
        shots.take(pg, name)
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
    page.goto(url + "#view=data")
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
    # the recorded run, replayed through to its results (three times faster than it ran)
    page.get_by_role("button", name="Check the data").click()
    heading(page, "Predicting")
    page.get_by_role("button", name="Choose a plan").click()
    heading(page, "How should the search run?")
    page.get_by_role("button", name="Start the search").click()
    heading(page, "Searching")
    heading(page, "Test ", timeout=240_000)
    shots.take(page, "hosted-demo-results")
    rashomon_card(page, shots, "hosted-demo-rashomon")
    page.set_viewport_size({"width": 390, "height": 844})
    rashomon_card(page, shots, "hosted-demo-rashomon-phone", guide=True)
    for name in ("/_vercel/insights/script.js", "/_vercel/speed-insights/script.js"):
        if not any(u.endswith(name) for u in asked):
            shots.errors.append(f"hosted: the page did not ask for {name}")
    if any("#" in u or "?" in u or "token" in u for u in asked + sent):
        shots.errors.append(f"hosted: a statistics request carries more than the address: {asked + sent}")
    browser.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="a running local studio, e.g. http://127.0.0.1:8765/")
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
