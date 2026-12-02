# Learned portfolio for automl_v2

automl_v2 evaluates a *portfolio* of configurations before Bayesian optimisation starts. Rather than library
defaults, it ships a portfolio selected across many datasets, the "zero-shot" approach of auto-sklearn 2.0 and
AutoGluon/TabRepo. The meta-learning experiment (`benchmarks/RESULTS.md`) showed that sparse OpenML run logs were
not enough to pick good configurations. Here every candidate is evaluated the same way on every training dataset.

| Step | Script | Output |
|---|---|---|
| 1. Training datasets | `select_datasets.py` | `datasets.json`: OpenML classification datasets, **excluding every dataset of the AMLB suite** (by id and by name) and the datasets known to be the same data under another name (`related.json`, see below) |
| 2. Candidates | `configs.py` | `configs.json`: random configurations from automl_v2's own search spaces (per family) plus the current defaults |
| 3. Dense evaluation | `collect.py --did D` | `results/D.json`: 3-fold CV score of every candidate with automl_v2's pipeline (`evaluate_config`), ROC AUC for binary and log loss for multiclass |
| 4. Selection | `build.py` | `automl_v2/portfolio.json`: greedy selection maximising the mean over datasets of the best normalised score in the portfolio, with a leave-one-dataset-out check against the defaults |

```bash
python benchmarks/portfolio/select_datasets.py
python benchmarks/portfolio/configs.py
sbatch --export=ALL,ENV_BIN=...,POOL=0,POOLS=4 benchmarks/portfolio/collect_pool.sbatch   # CSC Roihu; or loop collect.py
python benchmarks/portfolio/build.py --k 25
```

**Related datasets.** Excluding the suite by id and name missed seven of the 100 training datasets that are the
same data as five benchmark tasks under another name. They are listed in [`related.json`](related.json), each
checked on the data itself except the synthetic one:

| Training dataset | Benchmark task | Relation |
|---|---|---|
| mfeat-karhunen, mfeat-pixel, mfeat-zernike | mfeat-factors | other feature sets of the same 2000 handwritten digits |
| KDDCup09_churn | KDDCup09_appetency | the same 50,000 customers and 230 columns, another label |
| credit-approval | Australian | the same 690 credit applications, recoded |
| splice | dna | the same splice-junction sequences, coded as binary columns |
| BNG(cmc,nominal,55296) | cmc | synthetic rows drawn from a model of cmc |

No benchmark row was used to fit a benchmarked model: the portfolio is a list of configurations, and every model
in the benchmark was trained on its own training fold. What the related datasets could do is tilt *which*
configurations were selected towards those five tasks. `python benchmarks/portfolio/sensitivity.py` measures it:

- Selecting without the seven keeps 20 of the 25 configurations. Leaving out seven unrelated datasets at random
  keeps a median of 20 (5th to 95th percentile 18 to 23, 200 draws), so the change is what any seven datasets make.
- The benchmark result does not rest on the five tasks, see [RESULTS.md](../RESULTS.md).

The shipped portfolio is unchanged, since the benchmark tables were measured with it. `select_datasets.py` now
excludes the related datasets, and `build.py --without-related` selects without them from the results already here.

`AutoMLClassifier(portfolio="auto")`, the default, uses this portfolio from a 15-minute budget up and the library
defaults below it (the learned one was better at 1800 s and slightly worse at 300 s). `portfolio="learned"` or
`"defaults"` forces either, and a list of `{"model", "params"}` sets a custom portfolio. With `models=[...]`, families
the learned portfolio has no entry for start from their defaults.
