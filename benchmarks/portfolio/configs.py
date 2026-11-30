"""Candidate configurations: random draws from automl_v2's search spaces plus each family's defaults.

    python benchmarks/portfolio/configs.py [--per-family 15]
"""
import argparse
import json
import sys
from pathlib import Path

import optuna

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1]))
from automl_v2.spaces import default_registry  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    configs = []
    for name, spec in default_registry().items():
        if not spec.default:  # the learned portfolio covers the benchmarked families only
            continue
        for p in spec.portfolio:  # today's defaults are candidates too
            configs.append(dict(model=name, params=p, source="default"))
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=args.seed))
        for _ in range(args.per_family):
            trial = study.ask()
            configs.append(dict(model=name, params=spec.suggest(trial), source="random"))
            study.tell(trial, 0.0)
    for i, c in enumerate(configs):
        c["id"] = f"c{i:03d}"
    (HERE / "configs.json").write_text(json.dumps(configs, indent=1, default=float))
    print(f"{len(configs)} configurations over {len({c['model'] for c in configs})} families")


if __name__ == "__main__":
    main()
