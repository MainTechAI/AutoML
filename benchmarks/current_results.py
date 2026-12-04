"""The main AMLB results with automl_v2 as it is now (portfolio="auto", stacking on).

The main run (results/amlb_roihu_2026-11.tgz) used automl_v2 before stacking and the learned portfolio. The
variant runs (results/amlb_roihu_v2_variants.tgz) used the same tasks, folds, seeds and resources. This swaps in
what the default does today: stacking with library defaults at 300 s (variant v2s) and stacking with the learned
anytime portfolio at 1800 s (variant v2pf2), then aggregates as usual.

It also swaps in the corrected CPU runs of the two foundation models (results/amlb_roihu_fm_checks_2026-12.tgz,
cpu_16gb_rerun). In the main run the hard limit also covered the single-row timing, eleven predictions that each
cost an in-context model as much as the whole test set, so 89 runs were recorded as timeouts after their test
predictions were done. They were run again with the result saved before that timing.

    python benchmarks/current_results.py OUT_DIR           # writes OUT_DIR/results and OUT_DIR/summary.csv
    python benchmarks/current_results.py OUT_DIR --gh200   # also OUT_DIR/results_gh200 and summary_gh200.csv:
                                                           # the 300 s table with the foundation models on a GPU
"""
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).parent
args = [a for a in sys.argv[1:] if not a.startswith("--")]
out = Path(args[0] if args else "current_results")
tmp = out / "_extract"
# only what this script writes is replaced: OUT_DIR may hold other files
for d in ("results", "results_gh200", "_extract"):
    shutil.rmtree(out / d, ignore_errors=True)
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
with tarfile.open(HERE / "results" / "amlb_roihu_fm_checks_2026-12.tgz") as t:
    t.extractall(tmp / "fm", filter="data")
fixed = sorted((tmp / "fm").glob("*/cpu_16gb_rerun/results/b300/*/*.json"))
for f in fixed:
    old = out / "results" / "b300" / f.parent.name / f.name
    assert json.loads(old.read_text())["status"] == "timeout_or_oom", old  # only reruns of recorded failures
    shutil.copy(f, old)
print(f"{len(fixed)} foundation-model CPU runs replaced by their reruns")
subprocess.run([sys.executable, str(HERE / "aggregate.py"), str(out / "results"), "--csv", str(out / "summary.csv")],
               check=True)
if "--gh200" in sys.argv:
    # the same 300 s table with TabICL and TabPFN v2 run on a GH200 GPU instead of CPU (pilot: fold 0 of five
    # tasks; full run: every other task fold)
    gpu = out / "results_gh200" / "b300"
    shutil.copytree(out / "results" / "b300", gpu, ignore=shutil.ignore_patterns("tabicl", "tabpfn"))
    for name, sub in (("amlb_roihu_gh200_pilot.tgz", "results_pilot"), ("amlb_roihu_gh200_full.tgz", "results_full")):
        with tarfile.open(HERE / "results" / name) as t:
            t.extractall(tmp / "gpu", filter="data")
        for f in (tmp / "gpu" / sub / "b300").glob("*/*.json"):
            (gpu / f.parent.name).mkdir(exist_ok=True)
            shutil.copy(f, gpu / f.parent.name / f.name)
    subprocess.run([sys.executable, str(HERE / "aggregate.py"), str(gpu.parent), "--csv", str(out / "summary_gh200.csv")],
                   check=True)
shutil.rmtree(tmp)
