"""The main AMLB results with automl_v2 as it is now (portfolio="auto", stacking on).

The main run (results/amlb_roihu_2026-11.tgz) used automl_v2 before stacking and the learned portfolio. The
variant runs (results/amlb_roihu_v2_variants.tgz) used the same tasks, folds, seeds and resources. This swaps in
what the default does today: stacking with library defaults at 300 s (variant v2s) and stacking with the learned
anytime portfolio at 1800 s (variant v2pf2), then aggregates as usual.

    python benchmarks/current_results.py OUT_DIR      # writes OUT_DIR/results and OUT_DIR/summary.csv
"""
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).parent
out = Path(sys.argv[1] if len(sys.argv) > 1 else "current_results")
tmp = out / "_extract"
shutil.rmtree(out, ignore_errors=True)
for name, sub in (("amlb_roihu_2026-11.tgz", "main"), ("amlb_roihu_v2_variants.tgz", "var")):
    with tarfile.open(HERE / "results" / name) as t:
        t.extractall(tmp / sub, filter="data")
for b, variant in (("b300", "results_v2s"), ("b1800", "results_v2pf2")):
    for d in (tmp / "main" / "results" / b).iterdir():
        if d.name != "automl_v2":
            shutil.copytree(d, out / "results" / b / d.name)
    (out / "results" / b / "automl_v2").mkdir(parents=True)
    for f in (tmp / "var" / variant / b / "automl_v2").glob("*.json"):
        r = json.loads(f.read_text())
        r["system"] = "automl_v2"
        (out / "results" / b / "automl_v2" / f.name).write_text(json.dumps(r))
shutil.rmtree(tmp)
subprocess.run([sys.executable, str(HERE / "aggregate.py"), str(out / "results"), "--csv", str(out / "summary.csv")],
               check=True)
