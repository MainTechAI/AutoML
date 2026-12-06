"""Record the demo used by the hosted build when no local studio is connected (src/demo/fixtures.json).

    python -m automl_studio --no-browser --port 8765 &      # a studio with an empty AUTOML_STUDIO_HOME
    python automl_studio/web/scripts/record_demo.py data.csv TARGET "http://127.0.0.1:8765/?token=..."
    # the demo's table: python automl_studio/web/scripts/demo_data.py customer_churn.csv  (TARGET: churned)

Uploads the table, profiles it, takes the presets, runs two plans (60 s each) and stores every response the
UI needs plus the run's progress events, so the demo replays a real run. Use synthetic or public data only:
the fixtures are published with the hosted site.
"""
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx

OUT = Path(__file__).resolve().parents[1] / "src" / "demo" / "fixtures.json"


def main(csv_path: str, target: str, url: str | None = None, budget: int = 60):
    url = url or os.environ.get("AUTOML_STUDIO_URL")
    if not url:
        raise SystemExit("Pass the launch link the studio printed (http://127.0.0.1:8765/?token=...) "
                         "as the third argument or AUTOML_STUDIO_URL.")
    parts = urlparse(url)
    base = f"{parts.scheme}://{parts.netloc}"
    tok = parse_qs(parts.query).get("token", [None])[0]
    if not tok:
        with httpx.Client(follow_redirects=True, timeout=30) as probe:
            page = probe.get(url)
            page.raise_for_status()
        tok = re.search(r'name="studio-token" content="([^"]+)"', page.text).group(1)
    c = httpx.Client(base_url=base, headers={"x-studio-token": tok}, timeout=300)
    fx = {"health": c.get("/api/health").json(), "connectors": c.get("/api/connectors").json()}
    s = c.get("/api/settings").json()
    fx["settings"] = dict(s, keys={k: None for k in s["keys"]}, models={}, provider="anthropic")
    ds = c.post("/api/datasets", files={"file": (Path(csv_path).name, Path(csv_path).read_bytes(), "text/csv")}).json()
    fx["dataset"] = c.get(f"/api/datasets/{ds['id']}", params={"rows": 50}).json()
    fx["target"] = target
    prof = c.get(f"/api/datasets/{ds['id']}/profile", params={"target": target}).json()
    fx["profile"] = prof
    fx["clusters"] = c.get(f"/api/datasets/{ds['id']}/clusters", params={"target": target}).json()
    presets = c.get("/api/presets", params={"dataset_id": ds["id"], "target": target}).json()
    fx["presets"] = presets
    fixes = [ch["fix"] for ch in prof["checks"] if ch["fix"] and ch["severity"] != "info"]
    fixes += [ch["fix"] for ch in prof["checks"] if ch["fix"] and ch["id"] == "datetime"]
    bal = next(p for p in presets if p["id"] == "balanced")
    quick = next(p for p in presets if p["id"] == "quick")
    arms = [dict(bal, time_budget=budget), dict(quick, time_budget=budget, title=f"{quick['title']} (preset)")]
    run_id = c.post("/api/runs", json=dict(dataset_id=ds["id"], target=target, fixes=fixes, arms=arms)).json()["id"]
    print("run", run_id, flush=True)
    while c.get(f"/api/runs/{run_id}").json()["status"].get("state") not in ("done", "failed"):
        time.sleep(3)
    fx["run"] = c.get(f"/api/runs/{run_id}").json()
    assert fx["run"]["status"]["state"] == "done", fx["run"]["status"]
    fx["script"] = c.get(f"/api/runs/{run_id}/script/0").text
    events, offset = [], 0
    with c.stream("GET", f"/api/runs/{run_id}/events") as r:
        for line in r.iter_lines():
            if line.startswith("data: ") and not line.startswith("data: {\"state\""):
                e = json.loads(line[6:])
                if "type" in e:
                    events.append(e)
            if line.startswith("event: end"):
                break
    t0 = events[0]["t"]
    for e in events:
        e["t"] = round(e["t"] - t0, 2)  # seconds from the start; the demo replays them
    fx["events"] = events
    fx["runs"] = c.get("/api/runs").json()
    fx = _without(fx, "pid")  # nothing about the recording machine
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(fx, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB, {len(events)} events)")


def _without(o, key):
    if isinstance(o, dict):
        return {k: _without(v, key) for k, v in o.items() if k != key}
    return [_without(v, key) for v in o] if isinstance(o, list) else o


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
