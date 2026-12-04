# Tabular foundation models

*Models that are trained once on millions of tables and then predict on a new table without any training: how they work, what each paper shows, what the models were trained on, and whether that training data overlaps the data they are tested on.*

## In short

- **What they are:** a tabular foundation model reads the labelled training rows and the rows to predict in one pass and outputs the predictions. There is no fitting step and nothing to tune. The "learning algorithm" is the network itself, trained beforehand on a very large number of other tables [@muller2021transformers; @hollmann2025accurate].
- **The two families this project benchmarks:**
  - **TabPFN** [@hollmann2022tabpfn; @hollmann2025accurate; @grinsztajn2025tabpfn];
  - **TabICL** [@qu2025tabicl; @qu2026tabiclv2].
- **Where they are strong:** small and medium tables. In this project's benchmark on a GPU, TabICLv2 was the best of 14 systems on 30 of 55 tasks, in seconds ([What this project measured](#what-this-project-measured)).
- **What they cost:** a GPU for anything but small tables, a lot of memory, and slow single predictions, because the model reads the training table again for every prediction.
- **What they were trained on matters for every benchmark:**
  - **Synthetic tables only:** TabPFN v2 as published, TabPFN-2.5, TabICL and TabICLv2. They cannot have seen a real test dataset during training.
  - **Real tables:** Real-TabPFN, Real-TabPFN-2.5 and TabDPT [@garg2025real; @ma2024tabdpt]. Their authors removed the datasets of *their own* test suites from the training data, not those of other benchmarks.
- **What we found in our own benchmark:**
  - The TabPFN v2 that the `tabpfn` package loads by default is not the synthetic-only model of the paper. Since July 2025 it is a version trained further on real datasets.
  - **Six of our 55 benchmark tasks are in the published list of those datasets.**
  - We ran the original synthetic-only checkpoint on the same tasks. The default one is better on 40 of 46 tasks, and its gain on the six is no larger than elsewhere: no sign that they were memorised, though six tasks can only show a large effect ([Has TabPFN seen our test data?](#has-tabpfn-seen-our-test-data)).
  - TabICLv2, the model that ranks first in our GPU benchmark, was trained on synthetic tables only.

## How they work

- **Prior-data fitted networks (PFNs).** Müller et al. train a transformer on datasets sampled from a *prior*, a program that generates artificial datasets. For each sampled dataset some rows are held out, and the network learns to predict their labels from the other rows. They show that minimising this loss makes the network's output approximate the Bayesian posterior predictive distribution for that prior [@muller2021transformers].
- **In-context learning.** At prediction time the real training rows and the rows to predict are the network's input. The answer comes from one forward pass; no weight changes.
- **The prior is the model.** What such a network can do is decided by the artificial datasets it was trained on. The usual generator is a random causal graph whose nodes are computed from their parents by random functions; columns of the table are read off random nodes [@hollmann2022tabpfn; @hollmann2025accurate; @qu2026tabiclv2].
- **Cost.** Attention compares every row with every other row, so time grows with the square of the number of rows, and memory with the size of the table. A prediction for one new row costs about as much as for the whole test set, unless the training-set state is cached.
- **Ensembling inside the model.** The released models average several passes over shuffled columns, shuffled class labels and different pre-processings (4 to 32 passes, depending on the model).

## The models, paper by paper

| Model | Year | Trained on | Stated limits | Paper |
|---|---|---|---|---|
| TabPFN (v1) | 2022 | 9.2 million synthetic datasets | 1,000 rows, 100 features, 10 classes | [@hollmann2022tabpfn] |
| TabPFN v2 | 2025 | about 130 million synthetic datasets | 10,000 rows, 500 features, 10 classes | [@hollmann2025accurate] |
| Real-TabPFN | 2025 | TabPFN v2, then 71 real datasets | as TabPFN v2 | [@garg2025real] |
| TabPFN-2.5 | 2025 | synthetic; a "Real" variant adds 43 real datasets | 50,000 rows, 2,000 features | [@grinsztajn2025tabpfn] |
| TabICL | 2025 | about 82 million synthetic datasets | classification; tested up to 150,000 rows | [@qu2025tabicl] |
| TabICLv2 | 2026 | about 35 million synthetic datasets | tested up to about 670,000 rows; any number of classes | [@qu2026tabiclv2] |
| TabDPT | 2024 | 123 real OpenML datasets | 100 features and 10 classes natively | [@ma2024tabdpt] |

### TabPFN (2022)

- **What it is:** the first PFN for tables: a 12-layer transformer with one token per row, for classification only [@hollmann2022tabpfn].
- **Training data:** 9.2 million synthetic datasets of 1,024 rows, from a prior that mixes structural causal models and Bayesian neural networks.
- **Real data in its development:** 150 real OpenML datasets were used to choose the prior's settings. The authors removed the test datasets from them.
- **Results:** on 18 small numerical datasets it matched AutoGluon and auto-sklearn given an hour (mean ROC-AUC 0.934 against 0.930 and 0.929).
  - On all 30 test datasets, including those with categorical features and missing values, it tied AutoGluon on ROC-AUC and lost on log loss.
  - The plain average of TabPFN and AutoGluon was better than either. That is the first evidence for using such a model as an ensemble member.
- **Limits:** 1,000 training rows, 100 features, 10 classes.

### TabPFN v2 (2025)

- **What it is:** a new architecture with one representation per table cell and two kinds of attention, across the features of a row and across the rows of a column. It does classification and regression [@hollmann2025accurate].
- **Training data:** about 130 million synthetic datasets, each with up to 2,048 training rows and 160 features. The authors state the reason for synthetic data directly: it avoids "contaminating our training data with test data".
- **Real data in its development:** the settings of the prior and of the pre-processing were chosen on *development datasets*, which the authors selected "to be non-overlapping with our test datasets".
- **Results:** on the 29 classification tasks of the AutoML Benchmark with up to 10,000 rows, 500 features and 10 classes:
  - the default model beat every baseline tuned for 4 hours (normalised ROC-AUC 0.939, against 0.752 for default CatBoost);
  - it took 2.8 s on average, on a GPU;
  - for regression the default model did not beat AutoGluon.
- **Limits, as the authors state them:** slower predictions than CatBoost, memory that grows with the table, and no evidence beyond 10,000 rows and 500 features.
- **Independent check:** on 273 datasets under 10,000 rows it had the best average rank among 27 methods. Outside its range (large, wide or many-class data) it lost to CatBoost [@ye2025closer].
- **Not released:** the code that generates the training data.

### Real-TabPFN (2025)

- **What it is:** TabPFN v2 trained further on real tables. Nothing else changes [@garg2025real].
- **Training data:** the published TabPFN v2 weights, then 20,000 more steps on **71 real datasets from OpenML and Kaggle**, each with more than 10,000 rows. A small learning rate and a penalty for moving away from the starting weights keep the model close to the original.
- **Results:** on the same 29 AutoML Benchmark tasks as TabPFN v2, mean ROC-AUC rose from 0.929 to 0.932 (normalised 0.954 to 0.976, Wilcoxon p = 0.0045).
  - Large web collections of small tables did not help: about 97,000 CommonCrawl tables made it slightly worse.
- **How leakage was controlled:** five checks against the 29 test datasets: only training datasets above 10,000 rows (all test datasets are smaller), then matching of ids, names, shapes, feature names and hashes of rows and columns, and manual inspection.
- **What that leaves open:** the checks cover those 29 datasets. The training list contains other well-known benchmark datasets, for example `connect-4`, `bank-marketing`, `Amazon_employee_access` and `higgs`.

### TabPFN-2.5 and later versions

- **TabPFN-2.5** is the same design, deeper (24 layers for classification, against 12), with a recommended range of 50,000 rows and 2,000 features [@grinsztajn2025tabpfn].
  - It is trained on synthetic data only. A second version, **Real-TabPFN-2.5**, is trained further on 43 real datasets, checked against the TabArena benchmark and the authors' internal benchmarks.
  - Its weights have a non-commercial licence: the model and its outputs may not be used in production without a paid licence.
  - Every timing in the report is on a GPU. The report says CPUs are "only suitable for small datasets".
- **Later versions:** the `tabpfn` package has since moved its default to TabPFN-2.6, TabPFN-3 and TabPFN-3.5 ([release notes](https://github.com/PriorLabs/TabPFN/blob/main/CHANGELOG.md)). This article does not cover them: we have not read a paper on them or run them.

### TabICL (2025)

- **What it is:** an in-context model built for larger tables. It first turns every row into one vector (one transformer over each column, one over the features of each row), and only then does in-context learning over the row vectors. That removes the per-cell cost of TabPFN v2 [@qu2025tabicl].
- **Training data:** about 82 million synthetic datasets, from structural causal models (70%) and a tree-based generator (30%), with up to 60,000 rows.
- **Results:** on 171 classification datasets it was on a par with TabPFN v2. On the 53 datasets with more than 10,000 rows it was first by log loss and fifth by accuracy. On a GPU it was 1.5 to 10 times faster than TabPFN v2.
- **Limits:** classification only; the datasets TabPFN v2's authors had used for their own development were removed from its test set.

### TabICLv2 (2026)

This is the model that this project's benchmark calls **TabICL v2** [@qu2026tabiclv2].

- **What changed:**
  - **A new generator of training tables,** with random graphs that are not limited to trees and eight kinds of random functions (neural networks, tree ensembles, Gaussian processes, linear, quadratic and others).
  - **Architecture:** each feature is embedded together with two neighbours, the target is added to the training rows from the first layer, and the attention is rescaled with the number of rows so that it stays sharp on long tables.
  - **Training:** the Muon optimiser in place of AdamW. Regression is added, by predicting 999 quantiles.
- **Training data:** "entirely synthetic", about 35 million datasets, in three stages up to 60,000 rows. The whole pre-training took about 24.5 GPU-days on H100 GPUs.
- **Real data in its development:** the generator was "developed mostly without experimental feedback", because tuning it against real datasets would overfit them. Design choices were compared on the 60 development datasets of TabPFN v2.
- **Results:** without tuning, it was ahead of the tuned and ensembled Real-TabPFN-2.5 on TabArena (51 datasets) and TALENT (300 datasets).
  - **Speed:** about 10 times faster than TabPFN-2.5 on a GPU at 50,000 rows, and about 12 times on a CPU at 10,000 rows.
  - **Size:** a table with a million rows and 500 features in 450 s, with under 24 GB of main memory and 50 GB of GPU memory, by moving data to disk.
  - **More than 10 classes** are handled natively.
- **Limits the authors state:** it ignores column names and text; missing values are filled with the mean; millions of rows remain hard.
- **Open:** code for prediction, pre-training and the data generator is published, with a BSD licence.

### Other models

- **TabDPT** is trained on real data only: 123 OpenML datasets, with a random column as the target and the nearest rows as context. Its authors checked the training list against their two test suites [@ma2024tabdpt].
- **Mitra** studies which mixture of synthetic generators works best [@zhang2025mitra]. **LimiX** trains one model for classification, regression and filling in missing values [@zhang2025limix].
- **TabuLa-8B** is a different kind of model: a language model (Llama 3, 8 billion parameters) trained on 4 million tables collected from the web, which predicts from rows written as text [@gardner2024large].
- **Benchmarks that compare them:** TabArena [@erickson2025tabarena] and BeyondArena [@purucker2026beyond]. The latter finds the open models competitive up to about 100,000 rows, and tuned classical models ahead on larger and grouped data.

## Could the test data be in the training data?

A benchmark result means little if the model has seen the test dataset before. For a pretrained model there are three ways this can happen.

**1. The test dataset is in the training data.**

- **Synthetic-only models are safe by construction.** TabPFN v2 as published, TabPFN-2.5, TabICL and TabICLv2 never see a real table during training.
- **Models trained on real tables are checked only against their authors' own test sets.**
  - Real-TabPFN was checked against 29 small AutoML Benchmark tasks, TabDPT against the OpenML-CC18 and CTR23 suites [@garg2025real; @ma2024tabdpt].
  - An audit for a credit-risk benchmark says it plainly: such a check "was executed against the authors' own evaluation suites", so it gives no guarantee for another benchmark. That audit found three of its own datasets in the two training lists [@baesens2026tabular].
  - TabArena reports that TabDPT was trained on seven of its datasets [@erickson2025tabarena].
- **Seen is not always the same as memorised.** A physics benchmark compared each real-data model on datasets from its training list with comparable datasets outside it, and found no detectable advantage. The authors add that an effect smaller than about one rank position would have been invisible to them [@tenachi2026tabular].
- **For our benchmark:**
  - **Real-TabPFN:** 6 of our 55 tasks are in its training list ([below](#has-tabpfn-seen-our-test-data)).
  - **TabDPT:** 17 of our 55 tasks are in its training list with the same OpenML dataset id, and 3 more under the same name with another id. We have not run TabDPT, and a run on this benchmark would need those tasks removed.

**2. Real datasets were used to design the model.**

- Every model here was *developed* with real datasets, even when it was trained on synthetic ones: to choose the generator's settings, the architecture or the final checkpoint.
  - TabPFN used 150 real datasets for this and TabPFN v2 its development datasets, both kept apart from the test datasets [@hollmann2022tabpfn; @hollmann2025accurate].
  - TabICLv2 compared its design choices on TabPFN v2's 60 development datasets [@qu2026tabiclv2].
- This is a weaker effect than training on the data: a few dozen design decisions can't store a dataset. But the model is, to a small degree, selected to do well on those datasets.
- Careful evaluations remove them: two independent studies took the datasets used in TabPFN v2's development out of their test sets [@ye2025closer; @qu2025tabicl].
- **For our benchmark:** we don't know whether any of TabPFN v2's development datasets are among our 55 tasks. Its authors kept them apart from the 29 small tasks they tested on, which are also in our benchmark. The list itself is in the paper's supplement, which we have not checked.

**3. Language models have read the public datasets.**

- GPT-3.5 and GPT-4 can reproduce popular datasets such as Iris and Wine word for word. They predict better on datasets they have seen than on datasets published after their training, and small changes to the numbers remove about 6 points of accuracy on the memorised datasets only [@bordt2024elephants].
- TabuLa-8B was reported to be more than 15 points better than guessing on unseen tables with no examples at all [@gardner2024large]. A re-evaluation on 165 datasets found that on ordinary classification tasks its median gain over always predicting the most common class is close to zero, and that the datasets where it does best are contaminated. For one test dataset, all 753 rows were in the training collection [@gorla2026illusion].
- The models in our benchmark are not language models and do not read column names, so this route does not apply to them.

**What to check before trusting a benchmark of a pretrained model**

- **Which checkpoint ran?** Record the file, not only the model's name. Our case below shows why.
- **What was it trained on?** If real tables, compare the published training list with the benchmark by dataset id and by name.
- **Report the overlapping tasks separately,** or run a version of the model that has not seen them.

## What this project measured

Full numbers and the method are in [benchmarks/RESULTS.md](https://github.com/MainTechAI/AutoML/blob/master/benchmarks/RESULTS.md).

### Accuracy and cost on 55 tasks

The benchmark has 55 classification tasks of the AutoML Benchmark [@gijsbers2022amlb], with up to 91,589 training rows, and 14 systems.

| | TabICLv2 | TabPFN v2 (package default) |
|---|---|---|
| On a GH200 GPU: mean rank of 14 systems | **2.87 (first)** | 7.20 (9th) |
| On a GPU: best of all systems on | 30 of 55 tasks | 6 of 55 tasks |
| On a GPU: fit and predict, median | 8 s | 9 s |
| On a GPU: failed runs of 165 | 0 | 27 (more than 500 features or 10 classes) |
| On 8 CPU cores with 16 GB: failed runs of 165 | 72 (out of memory) | 48 (21 too slow, 27 unsupported) |
| One new row on CPU, median | 18 s | 86 s |

- **On a GPU, TabICLv2 was the best single system,** ahead of AutoGluon given 5 minutes on 8 cores (37 tasks to 18).
- **On a CPU with 16 GB it ran every task up to 10,000 rows and 216 features,** and failed on most larger ones, for lack of memory.
- **It needs a lot of memory on large tables:** up to 90 GiB on the GPU.

### Has TabPFN seen our test data?

**Which TabPFN v2 we ran.** Our runs used the package's default TabPFN v2 classifier, the file `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`.

- It is not the model of the Nature paper. The package's release notes for version 2.1.0 (July 4, 2025) call it "a new finetuned version", and it has been the default since.
- The Real-TabPFN paper appeared the next day, from an overlapping group of authors, and describes exactly this: TabPFN v2 trained further on real datasets, as "a stronger default model" with public weights [@garg2025real].
- Neither the release notes nor the model's page say which data the file was trained on. We treat it as Real-TabPFN and test that below.
- The original synthetic-only file, `tabpfn-v2-classifier.ckpt`, is still published next to it.

**The overlap.** We compared the 71 datasets of the Real-TabPFN training list (the paper links each one) with our 55 tasks.

| Our task | In the training list as |
|---|---|
| PhishingWebsites | the same OpenML dataset (4534) |
| Amazon_employee_access | the same OpenML dataset (4135) |
| bank-marketing | the same OpenML dataset (1461), and three more copies |
| connect-4 | the same OpenML dataset (40668) |
| Click_prediction_small | the same data under another OpenML id |
| okcupid-stem | another version of the same source, with 26,677 rows (ours has 50,789) |

- All six have more than 10,000 rows, so they are outside the 29 small tasks the paper's authors checked.
- Training drew rows from the whole dataset, so they include rows we test on.

**The measurement.** The original synthetic-only checkpoint was run on the same GPU, tasks, folds and seeds as the default one (46 tasks, 3 folds). If the default checkpoint had memorised the six datasets, its gain over the original would be larger on them than on comparable tasks it has not seen.

- **What the data show:** the default checkpoint has a lower error than the original on 40 of the 46 tasks. Its median error reduction is 3.3% on the six tasks in its training list, 1.7% on the 11 other large tasks (31,018 to 91,589 rows) and 2.5% on the 29 small tasks. The gain on the six is not larger than on the other large tasks (one-sided Mann-Whitney p = 0.48).
- **What we conclude:** there is no sign that its scores on the six are inflated by having trained on them. Training on real data seems to make it better in general, not on these datasets in particular.
- **What stays open:** six tasks can only show a large effect: an extra error reduction of about 8 percentage points on each of them would be found 80% of the time. A smaller effect, or one on only one or two of the six, could be missed, so this does not prove that nothing was memorised. A larger gain would not have proved memorisation either, since the default checkpoint was trained on other large real tables too and may simply be better on large tables. That this checkpoint is Real-TabPFN remains an inference.
- **In the rankings:** with the original checkpoint, TabPFN v2 would rank 10th of 14 systems (mean rank 7.60) instead of 9th (7.20). The full table, the tests and the cost are in [benchmarks/RESULTS.md](https://github.com/MainTechAI/AutoML/blob/master/benchmarks/RESULTS.md#has-tabpfn-v2-seen-the-test-data-december-4).

## Using one in practice

- **Size:** check the model's range first. TabPFN v2 is built for up to 10,000 rows, 500 features and 10 classes; TabICLv2 has no hard limit, but memory grows quickly with the table.
- **Hardware:** a GPU with a lot of memory for anything large. On a CPU expect minutes, and a need for more than 16 GB above about 10,000 rows.
- **Prediction speed:** if single predictions must be fast, these models are a poor fit as they are. Half a second per row on a GPU, and far more on a CPU.
- **Licence:** it differs by model and version. TabICLv2 has a BSD licence. TabPFN v2's weights have Prior Labs' own licence (Apache 2.0 with an attribution requirement); TabPFN-2.5's are non-commercial.
- **In AutoML:** their errors differ from those of gradient-boosted trees, so they add most as one member of an ensemble [@hollmann2022tabpfn; @erickson2025tabarena]. That is the plan for `automl_v2`: a foundation model as an optional member, behind a check of rows, features and memory, with a hard time limit.

## Open questions

- **How much do the design choices favour benchmark datasets?** Synthetic-only models are still chosen by their scores on real development datasets.
- **Do they hold up outside random splits?** Evidence on time-ordered and grouped data is recent and mixed [@purucker2026beyond].
- **Can they be made cheap on a CPU?** The published answers (distilling the fitted model into a small network or trees) are proprietary so far [@grinsztajn2025tabpfn].
- **Our own benchmark:** the newer TabPFN versions and TabDPT have not been run. For TabDPT, 17 to 20 of the 55 tasks would have to be left out.

## References

[[references]]
