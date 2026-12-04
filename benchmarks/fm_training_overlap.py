"""Has TabPFN v2 seen the benchmark's test data? Two checkpoints of the same model, compared on the same runs.

    python benchmarks/fm_training_overlap.py     # writes results/summary_tabpfn_v2_checkpoints.csv

The `tabpfn` package's default TabPFN v2 classifier (`tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`, the default
since tabpfn 2.1.0, July 2025) is the synthetic-only model of the Nature paper trained further on real datasets.
The Real-TabPFN paper (arXiv 2507.03971, Appendix A) lists 71 such datasets, all above 10,000 rows, and checked them
only against the 29 small AutoML Benchmark tasks it evaluates on. Six of this benchmark's larger tasks are in that
list (EXPOSED below; the OpenML ids are the ones the paper links to).

The original checkpoint (`tabpfn-v2-classifier.ckpt`, synthetic data only) was run on the same GH200, tasks, folds
and seeds (results/amlb_roihu_tabpfn_v2_original_2026-12.tgz). If the default checkpoint had memorised the six
datasets, its gain over the original would be larger on them than on comparable tasks it has not seen.
"""
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
RES = HERE / "results"
ORIGINAL = "amlb_roihu_tabpfn_v2_original_2026-12.tgz"
# task id: (how the benchmark's dataset relates to the entry in the training list, that entry)
EXPOSED = {
    359971: ("same dataset", "PhishingWebsites, OpenML 4534"),
    359979: ("same dataset", "Amazon employee access, OpenML 4135"),
    359982: ("same dataset", "Bank Marketing, OpenML 1461 (and three more copies)"),
    359977: ("same dataset", "connect 4, OpenML 40668"),
    359992: ("same data, other version", "Click prediction small, OpenML 41434 (benchmark: 42733)"),
    359993: ("same source, fewer rows and columns", "okcupid stem, OpenML 45067 (benchmark: 42734)"),
}


def records(archive: str, part: str) -> list:
    with tarfile.open(RES / archive) as t:
        return [json.load(t.extractfile(m)) for m in t.getmembers()
                if m.isfile() and part in m.name and m.name.endswith(".json")]


def per_task() -> pd.DataFrame:
    key = lambda r: (r["task"], r["fold"])  # noqa: E731
    default = {key(r): r for a, p in (("amlb_roihu_gh200_pilot.tgz", "results_pilot/b300/tabpfn/"),
                                      ("amlb_roihu_gh200_full.tgz", "results_full/b300/tabpfn/"))
               for r in records(a, p) if r["status"] == "ok"}
    original = {key(r): r for r in records(ORIGINAL, "results/b300/tabpfn/")}
    assert set(original) == set(default) and all(r["status"] == "ok" for r in original.values())
    assert {r["info"]["checkpoint"] for r in original.values()} == {"tabpfn-v2-classifier.ckpt"}
    rows = []
    for k, o in original.items():
        d, m = default[k], o["metric"]
        # the runner's seed is the fold number, so the key fixes it; the training rows must match too
        same = lambda r: (r["n_train"], r["n_test"], (r.get("info") or {}).get("subsampled_to"))  # noqa: E731
        assert same(d) == same(o), (k, same(d), same(o))
        # error: 1 - ROC-AUC (binary) or log loss (multiclass), so lower is better for both
        err = lambda r: 1 - r["test"][m] if m == "roc_auc" else r["test"][m]  # noqa: E731
        rows.append(dict(task=o["task"], fold=o["fold"], dataset=o["dataset"], n_train=o["n_train"],
                         n_features=o["n_features"], n_classes=o["n_classes"], metric=m,
                         score_original=o["test"][m], score_default=d["test"][m],
                         error_original=err(o), error_default=err(d)))
    runs = pd.DataFrame(rows)
    t = runs.groupby("task").agg(dataset=("dataset", "first"), n_train=("n_train", "first"),
                                 n_features=("n_features", "first"), n_classes=("n_classes", "first"),
                                 metric=("metric", "first"), folds=("fold", "count"),
                                 score_original=("score_original", "mean"), score_default=("score_default", "mean"),
                                 error_original=("error_original", "mean"), error_default=("error_default", "mean"))
    # positive = the default (real-data) checkpoint is better
    t["error_reduction"] = (t.error_original - t.error_default) / t.error_original
    runs["better"] = runs.error_default < runs.error_original
    t["folds_default_better"] = runs.groupby("task").better.sum()
    t["in_training_list"] = [EXPOSED.get(i, ("no", ""))[0] for i in t.index]
    t["training_list_entry"] = [EXPOSED.get(i, ("no", ""))[1] for i in t.index]
    t["group"] = np.where(t.index.isin(EXPOSED), "in the training list",
                          np.where(t.n_train > 9_900, "not in the list, above 9,900 rows",
                                   "not in the list, the 29 small tasks"))
    return t.reset_index().sort_values(["group", "n_train"])


def rank_with(checkpoint_results: dict, out: Path) -> pd.DataFrame:
    """The GPU table of RESULTS.md, with TabPFN's records replaced by `checkpoint_results` ({file name: record})."""
    sys.path.insert(0, str(HERE))
    from aggregate import load, summarise
    for name, rec in checkpoint_results.items():
        (out / "results_gh200" / "b300" / "tabpfn" / name).write_text(json.dumps(rec))
    table, _, _ = summarise(load(out / "results_gh200"), "automl_v2")
    return table.set_index("system")


def detectable_shift(pool: np.ndarray, n_seen: int, n_other: int, power: float = 0.8, alpha: float = 0.05,
                     sims: int = 2000, seed: int = 0) -> float:
    """The smallest extra error reduction (added to every one of `n_seen` tasks) that the one-sided Mann-Whitney test
    finds at `alpha` with probability `power`, when both groups are drawn from `pool` (the tasks not in the list)."""
    from scipy.stats import mannwhitneyu
    rng = np.random.default_rng(seed)
    a = rng.choice(pool, (sims, n_seen))
    b = rng.choice(pool, (sims, n_other))
    for shift in np.arange(0, 0.5001, 0.005):
        p = mannwhitneyu(a + shift, b, alternative="greater", axis=1).pvalue
        if (p < alpha).mean() >= power:
            return float(shift)
    return float("nan")


def main():
    from scipy.stats import mannwhitneyu, wilcoxon
    t = per_task()
    t.drop(columns=["error_original", "error_default"]).to_csv(
        RES / "summary_tabpfn_v2_checkpoints.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 220)
    print(f"{len(t)} tasks, {t.folds.sum()} runs per checkpoint. Error = 1 - ROC-AUC (binary) or log loss "
          f"(multiclass); error reduction = (original - default) / original, so > 0 means the default (real-data) "
          f"checkpoint is better.\n")
    for group, g in t.groupby("group", sort=False):
        better = int((g.error_reduction > 0).sum())
        print(f"{group}: {len(g)} tasks; default better on {better} (folds: {int(g.folds_default_better.sum())} of "
              f"{int(g.folds.sum())}); error reduction mean {g.error_reduction.mean():+.1%}, median "
              f"{g.error_reduction.median():+.1%}, range {g.error_reduction.min():+.1%} to "
              f"{g.error_reduction.max():+.1%}")
    seen = t[t.task.isin(EXPOSED)]
    print("\nThe six tasks in the training list:")
    print(seen[["dataset", "n_train", "metric", "score_original", "score_default", "error_reduction",
                "folds_default_better", "in_training_list"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    large = t[t.group == "not in the list, above 9,900 rows"]
    print("\nComparable tasks not in the list (above 9,900 rows):")
    print(large[["dataset", "n_train", "metric", "score_original", "score_default", "error_reduction",
                 "folds_default_better"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    small = t[t.group == "not in the list, the 29 small tasks"]
    unseen = t[~t.task.isin(EXPOSED)]
    print()
    for name, other in (("the other large tasks", large), ("all tasks not in the list", unseen)):
        p = mannwhitneyu(seen.error_reduction, other.error_reduction, alternative="greater").pvalue
        shift = detectable_shift(unseen.error_reduction.to_numpy(), len(seen), len(other))
        print(f"Is the gain larger on the six than on {name} ({len(other)})? one-sided Mann-Whitney p = {p:.2f}; "
              f"an extra error reduction of {shift:.1%} on each of the six would be found 80% of the time")
    # the errors are 1 - ROC-AUC or log loss, on different scales: test the relative reduction, which is scale-free
    for name, g in ((f"all {len(t)} tasks", t), ("the 29 small tasks", small), ("the 11 other large tasks", large),
                    ("the six in the list", seen)):
        print(f"Default against original on {name}: better on {int((g.error_reduction > 0).sum())} of {len(g)}, "
              f"two-sided Wilcoxon p = {wilcoxon(g.error_reduction).pvalue:.2g}")

    # what the choice of checkpoint does to the benchmark's GPU table
    with tarfile.open(RES / ORIGINAL) as tar:
        swap = {Path(m.name).name: json.load(tar.extractfile(m)) for m in tar.getmembers()
                if m.isfile() and "results/b300/tabpfn/" in m.name and m.name.endswith(".json")}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        subprocess.run([sys.executable, str(HERE / "current_results.py"), str(out), "--gh200"], check=True,
                       stdout=subprocess.DEVNULL)
        before = rank_with({}, out)
        after = rank_with(swap, out)
    print("\nThe GPU table with each checkpoint (14 systems, 55 tasks):")
    for name, tab in (("default (real-data) checkpoint", before), ("original (synthetic-only) checkpoint", after)):
        r = tab.loc["tabpfn"]
        place = list(tab.sort_values("mean_rank").index).index("tabpfn") + 1
        print(f"  TabPFN v2, {name}: mean rank {r.mean_rank:.2f} ({r.rank_ci}), place {place}, best on "
              f"{r.best_on_tasks:g} tasks, failures {r.failures}, against automl_v2 {r.wins_vs_ref}, "
              f"Holm p {r.holm_p_vs_ref:.3f}; automl_v2 {tab.loc['automl_v2'].mean_rank:.2f}, "
              f"TabICL {tab.loc['tabicl'].mean_rank:.2f}, AutoGluon {tab.loc['autogluon'].mean_rank:.2f}")
        print("    order: " + ", ".join(f"{s} {v:.2f}" for s, v in tab.mean_rank.sort_values().items()))
    moved = (after.mean_rank - before.mean_rank).drop("tabpfn").abs().max()
    same_order = list(before.sort_values("mean_rank").index) == list(after.sort_values("mean_rank").index)
    print(f"  largest change in another system's mean rank: {moved:.2f}; order of the 14 systems "
          f"{'unchanged' if same_order else 'changed'}")


if __name__ == "__main__":
    main()
