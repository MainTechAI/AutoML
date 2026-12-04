"""The December 2026 checks of the foundation-model runs: tables and the numbers quoted in RESULTS.md.

    python benchmarks/fm_checks.py            # writes results/summary_fm_checks_*.csv and prints the numbers

Reads results/amlb_roihu_fm_checks_2026-12.tgz (and the GH200 archives for the earlier scores):
* gpu_solo_f0: TabICL v2 and TabPFN v2 on fold 0 of all 55 tasks on one GH200, one run at a time, with package
  versions, peak host memory and peak GPU memory recorded. Compared with the same runs of the full campaign,
  where two runs shared the GPU;
* cpu_16gb_main_run: how each CPU run of the two models ended in the main campaign (exit code and seconds);
* cpu_16gb_rerun: the 89 CPU runs recorded as timeouts, again with the result saved before the single-row
  timing (in the main campaign that timing was inside the hard limit and cut finished runs off);
* cpu_tabicl_32gb: the 72 TabICL runs that were killed at 16 GB, again on 8 cores with 32 GB.
"""
import csv
import io
import json
import tarfile
from collections import Counter
from pathlib import Path

import pandas as pd

RES = Path(__file__).parent / "results"


def records(archive: str, part: str) -> list:
    with tarfile.open(RES / archive) as t:
        return [json.load(t.extractfile(m)) for m in t.getmembers()
                if m.isfile() and part in m.name and m.name.endswith(".json")]


def main():
    key = lambda r: (r["system"], r["task"], r["fold"])  # noqa: E731
    shared = {key(r): r for a, p in (("amlb_roihu_gh200_pilot.tgz", "results_pilot/"),
                                     ("amlb_roihu_gh200_full.tgz", "results_full/"))
              for r in records(a, p)}
    rows = []
    for r in records("amlb_roihu_fm_checks_2026-12.tgz", "gpu_solo_f0/results/"):
        old, ok = shared.get(key(r), {}), r["status"] == "ok"
        mem = r.get("memory") or {}
        both = ok and old.get("status") == "ok"
        rows.append(dict(
            system=r["system"], task=r["task"], dataset=r["dataset"], n_train=r["n_train"],
            n_features=r["n_features"], n_classes=r["n_classes"], status=r["status"], metric=r["metric"],
            score=r["test"][r["metric"]] if ok else None,
            score_when_sharing=old["test"][old["metric"]] if both else None,
            fit_predict_seconds=r["fit_seconds"] + r["predict_seconds"] if ok else None,
            fit_predict_seconds_when_sharing=old["fit_seconds"] + old["predict_seconds"] if both else None,
            one_row_seconds=r["latency_ms"] / 1000 if ok else None,
            host_memory_gib=mem.get("peak_rss_mb", 0) / 1024 if ok else None,
            gpu_memory_gib=mem.get("gpu_peak_reserved_mb", 0) / 1024 if ok else None))
    gpu = pd.DataFrame(rows).sort_values(["system", "n_train", "task"])
    gpu.to_csv(RES / "summary_fm_checks_gpu.csv", index=False, float_format="%.6g")
    print(f"GPU, one run at a time: {len(gpu)} runs, {dict(Counter(gpu.status))}")
    for name, g in gpu[gpu.status == "ok"].groupby("system"):
        diff = (g.score - g.score_when_sharing).abs()
        q = lambda s: f"{s.median():.1f} / {s.quantile(0.9):.1f} / {s.max():.1f}"  # noqa: E731
        print(f"  {name}: {len(g)} runs; score identical on {(diff == 0).sum()}, largest difference {diff.max():.1e}")
        print(f"    fit + predict, s (median / 90th / max): alone {q(g.fit_predict_seconds)}, "
              f"sharing {q(g.fit_predict_seconds_when_sharing)}")
        print(f"    host memory GiB {q(g.host_memory_gib)}; GPU memory GiB {q(g.gpu_memory_gib)}; "
              f"one row, s: median {g.one_row_seconds.median():.2f}, max {g.one_row_seconds.max():.1f}")
        top = g.sort_values("host_memory_gib").iloc[-2:]
        print("    most host memory:", [(d, round(m, 1)) for d, m in zip(top.dataset, top.host_memory_gib)])

    with tarfile.open(RES / "amlb_roihu_fm_checks_2026-12.tgz") as t:
        member = next(m for m in t.getmembers() if m.name.endswith("cpu_16gb_main_run/exits.csv"))
        exits = pd.DataFrame(csv.DictReader(io.TextIOWrapper(t.extractfile(member), encoding="utf-8")))
    exits = exits.astype({"task": int, "fold": int, "seconds": float})
    print("\nCPU, 16 GB (main campaign), by exit code:")
    for (system, outcome), g in exits[exits.outcome != "ok"].groupby(["system", "outcome"]):
        print(f"  {system} {outcome}: {len(g)} runs, median {g.seconds.median():.0f} s, max {g.seconds.max():.0f} s")

    meta = gpu.drop_duplicates("task").set_index("task")[["dataset", "n_train", "n_features"]]
    first = {key(r): r for r in records("amlb_roihu_2026-11.tgz", "/b300/tab")}
    ok = [r for r in first.values() if r["status"] == "ok"]
    loop = pd.Series([11 * r["latency_ms"] / 1000 for r in ok])  # one warm-up call and ten timed ones
    took = exits.set_index(["system", "task", "fold"]).seconds
    share = pd.Series([11 * r["latency_ms"] / 1000 / took[key(r)] for r in ok])
    print(f"\nMain campaign, the {len(ok)} finished CPU runs: fit + predict at most "
          f"{max(r['fit_seconds'] + r['predict_seconds'] for r in ok):.0f} s; the single-row timing took up to "
          f"{loop.max():.0f} s, {share.median():.0%} of the run at the median")
    rerun = records("amlb_roihu_fm_checks_2026-12.tgz", "cpu_16gb_rerun/results/")
    print(f"CPU, 16 GB, the {len(rerun)} runs recorded as timeouts, run again:")
    for system in ("tabpfn", "tabicl"):
        g = [r for r in rerun if r["system"] == system]
        done = [(r["fit_seconds"] + r["predict_seconds"]) / 60 for r in g if r["status"] == "ok"]
        failed = sum(r["status"] != "ok" for r in first.values() if r["system"] == system)
        print(f"  {system}: {len(done)} of {len(g)} finish, in {min(done):.1f}-{max(done):.1f} min; failures of 165: "
              f"{failed} recorded first, {failed - len(done)} corrected")
    rows = []
    for r in records("amlb_roihu_fm_checks_2026-12.tgz", "cpu_tabicl_32gb/results/"):
        ok = r["status"] == "ok"
        rows.append(dict(task=r["task"], fold=r["fold"], **meta.loc[r["task"]].to_dict(), status_16gb="killed_out_of_memory",
                         status_32gb=r["status"],
                         seconds=r["fit_seconds"] + r["predict_seconds"] if ok else r.get("seconds_until_stopped"),
                         host_memory_gib=r["memory"]["peak_rss_mb"] / 1024 if ok else None,
                         score=r["test"][r["metric"]] if ok else None))
    cpu = pd.DataFrame(rows).sort_values(["n_train", "task", "fold"])
    cpu.to_csv(RES / "summary_fm_checks_tabicl_cpu_32gb.csv", index=False, float_format="%.6g")
    print(f"\nCPU, 32 GB, the {len(cpu)} TabICL runs killed at 16 GB: {dict(Counter(cpu.status_32gb))}")
    for status, g in cpu.groupby("status_32gb"):
        tasks = g.drop_duplicates("task")
        print(f"  {status}: {len(tasks)} tasks: " + ", ".join(f"{d} ({n}×{f})" for d, n, f in
                                                              zip(tasks.dataset, tasks.n_train, tasks.n_features)))
    done = cpu[cpu.status_32gb == "ok"]
    for name, g in (("under 5 minutes", done[done.seconds < 300]), ("longer", done[done.seconds >= 300])):
        print(f"  finished, {name}: {len(g)} runs, {g.seconds.min() / 60:.1f}-{g.seconds.max() / 60:.1f} min, "
              f"{g.host_memory_gib.min():.1f}-{g.host_memory_gib.max():.1f} GiB")
    print(f"  TabICL failures on CPU: {len(cpu)} of 165 at 16 GB (all killed for memory), "
          f"{len(cpu) - len(done)} of 165 at 32 GB")


if __name__ == "__main__":
    main()
