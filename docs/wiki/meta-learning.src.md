# Meta-learning for AutoML

*Learning from earlier machine-learning problems to solve the next one faster: what has been tried, what works for tabular data, and what AutoML Studio does with it.*

## In short

- **Meta-learning** ("learning to learn") means systematically recording how machine-learning methods perform across many tasks, and using that experience on new tasks instead of starting from scratch [@vanschoren2018meta; @brazdil2022metalearning].
- In AutoML it is used to **choose and configure models faster**:
  - by starting the search where good configurations were found before (warm-starting);
  - by keeping a short list of configurations that work well across datasets (portfolios);
  - by transferring a search model between datasets;
  - by learning the search strategy itself;
  - most recently, by pre-training models that do the whole fitting in one pass (tabular foundation models).
- **What held up in practice for tables:**
  - **Portfolios** of complementary configurations, evaluated before any other search [@pfisterer2018learning; @feurer2020auto; @salinas2023tabrepo].
  - **Ensembling** what the search found [@erickson2020autogluon; @erickson2025tabarena].
  - **Foundation models on small and medium data** [@hollmann2025accurate; @grinsztajn2025tabpfn; @qu2025tabicl].
- **Mixed evidence:** choosing configurations from "similar" datasets using dataset statistics (meta-features). It helped in early work [@feurer2015initializing], but recent studies find that better dataset representations don't reliably make the warm start better [@pudowski2024rethinking; @zajko2025encoders].
- **In this project:**
  - **A similarity-based warm start** gave no detectable benefit on 52 held-out datasets.
  - **A portfolio learned on 100 datasets** is significantly better at 30-minute budgets, so it ships (see [What AutoML Studio does](#what-automl-studio-does)).

## Why it matters

Training a model means choosing an algorithm and its hyperparameters. Done by hand this is slow and hard to reproduce, so AutoML automates it with grid or random search, evolution strategies, Bayesian optimisation, Hyperband or racing [@bischl2021hyperparameter; @franceschi2025hyperparameter]. Bayesian optimisation (BO) is the standard tool, but it normally starts **without any prior knowledge** and models the problem from a handful of trials, so the first trials are close to random [@bai2023transfer; @kim2017learning]. Every dataset is tuned as if no dataset had ever been tuned before. Meta-learning attacks exactly that waste: "we should never have to start entirely from scratch" [@vanschoren2018meta].

The same idea has a broader meaning in deep learning (few-shot learning, learned optimisers for neural networks). Hospedales et al. give a taxonomy of meta-representation, meta-optimiser and meta-objective [@hospedales2020meta]. This article stays with AutoML for tabular data, the setting AutoML Studio works in.

## The main approaches

### 1. Warm-starting from similar datasets (meta-features)

**Idea:** describe each dataset by meta-features (number of rows and columns, class balance, statistical and information-theoretic measures, or the scores of quick "landmarker" models), find the most similar earlier datasets, and start the search with the configurations that were best there.

- **Origin:** Feurer, Springenberg and Hutter start sequential model-based BO from configurations that did well on similar datasets.
  - On 57 datasets this gave **mild improvements** for low-dimensional HPO, and **substantial improvements** for the combined algorithm selection and hyperparameter optimisation (CASH) problem [@feurer2015initializing].
  - auto-sklearn 1.0 combined this warm start with ensembles built from the models evaluated during the search, and won the first phase of the ChaLearn AutoML challenge [@feurer2015efficient].
- **Which meta-features:** they have been described and computed inconsistently, which makes many studies hard to reproduce. Rivolli et al. systematised them and released the MFE extractor (pymfe) [@rivolli2022meta].
- **Learned meta-features** replace the hand-made ones with a neural network:
  - **Siamese networks:** distances between datasets match the distances between their best hyperparameters [@kim2017learning].
  - **Dataset2Vec:** learns from the rows themselves by predicting whether two batches come from the same dataset, and beat engineered meta-features on 120 UCI datasets [@jomaa2019dataset2vec].
  - **MetaBu:** aligns meta-features with the distributions of good configurations by optimal transport, and improved auto-sklearn on OpenML-CC18 [@rakotoarison2022learning].
- **Recent results are sobering:**
  - General-purpose dataset encoders "may not suffice" for warm-starting BO [@pudowski2024rethinking].
  - Encoders trained specifically to capture landmarker information learn the intended representation, but this "may not directly translate to significant performance gains" in HPO warm-starting [@zajko2025encoders].
  - A large comparison of algorithm-selection methods built a knowledge base of 4 million trained models on 400 datasets to measure where these methods help [@garouani2025experimental].

### 2. Portfolios and better defaults (zero-shot)

**Idea:** instead of predicting which configuration suits *this* dataset, learn a small set of configurations that **complement each other**, so that for most datasets at least one of them is good. Then evaluate them first, in order. No meta-features are needed.

- **Defaults and tunability:**
  - **Multiple defaults:** learning a set of defaults from a database of earlier results makes the search cheap and embarrassingly parallel, and compared well with random search and BO [@pfisterer2018learning].
  - **Tunability:** Probst et al. defined data-based defaults and measured, for six algorithms on 38 OpenML datasets, which hyperparameters are worth tuning at all [@probst2018tunability].
- **Cheaper portfolios:** Winkelmolen et al. made building them cheaper, with a surrogate model or with Hyperband plus submodular optimisation. They tested on XGBoost, LightGBM, CatBoost, MLPs and an AutoML pipeline, and derived default hyperparameters for popular algorithms [@winkelmolen2020practical].
- **Symbolic defaults:** default values written as formulas of dataset properties, found by an evolutionary search over a grammar of expressions on more than 100 datasets [@gijsbers2021meta].
- **auto-sklearn 2.0 replaced meta-feature warm-starting** with a meta-feature-free portfolio and a bandit strategy for budget allocation [@feurer2020auto].
  - It reduced the relative error by up to a factor of 4.5 against auto-sklearn 1.0.
  - In 10 minutes it did substantially better than version 1.0 did in an hour.
- **AutoGluon-Tabular** puts the effort into ensembling and multi-layer stacking instead of searching for the single best model, and was faster, more robust and more accurate than the systems it compared [@erickson2020autogluon]. The same ensemble-of-diverse-models design carries over to time series [@shchur2023autogluon].
- **TabRepo** stores the predictions of 1,310 models on 200 datasets, so portfolios and ensembles can be simulated at almost no cost. Standard transfer techniques on it beat the state-of-the-art tabular systems of the time [@salinas2023tabrepo].
- **Performance as the representation:** describing each configuration by its scores on earlier tasks, paired with a simple Bayesian ridge surrogate, reached the same tuned performance in roughly half the trials on the TabArena CASH setting [@witting2026simple].
- **Beyond tables:** the same zero-shot idea selects pre-trained image models and fine-tuning settings [@ozturk2022zero].

### 3. Transfer learning for Bayesian optimisation

**Idea:** keep BO, but give its surrogate model (and acquisition function) knowledge from earlier tuning runs. Bai et al. group methods by *what* is transferred: initial points, the search space, the surrogate model or the acquisition function [@bai2023transfer].

- **Transferred surrogates:**
  - **Two-stage surrogates:** model each earlier dataset's performance function, then combine those models to rank configurations for the new dataset [@wistuba2016two].
  - **One Bayesian linear regression per task**, coupled through a shared neural network, so the cost grows linearly with the number of earlier evaluations [@perrone2018scalable].
  - **Gaussian copulas** that make scores from different datasets comparable despite different scales and outliers [@salinas2019quantile].
  - **Meta-learned acquisition functions**, trained by reinforcement learning [@volpp2019meta].
  - **Deep-kernel surrogates** that adapt to a new task from a few evaluations [@wistuba2021few].
  - **Gaussian-process priors** pre-trained on earlier tuning data (HyperBO) [@wang2021pre].
- **A unified view of hierarchical Gaussian-process transfer models** for the low-data regime [@tighineanu2022transfer].
- **Harder settings:**
  - earlier experiments with different hyperparameters [@deshwal2024sample];
  - many heterogeneous earlier tasks, handled by clustering them [@nguyen2025clustering];
  - private, federated settings [@grafe2026efficient];
  - stopping early when further tuning isn't worth its cost [@lee2024cost; @lee2025cost].
- **A caution:** the textbook multi-task Gaussian process misestimates how related the source and target tasks are, even in simple cases where transfer should obviously work. Hvarfner et al. trace this to two structural causes and propose remedies [@hvarfner2026pitfalls].

### 4. Learned optimisers and in-context surrogates

**Idea:** learn the optimiser, or the surrogate model, from large collections of tuning runs or from synthetic tasks, so it adapts to a new problem without re-training.

- **Prior-data fitted networks (PFNs):** transformers trained on tasks sampled from a prior learn to do approximate Bayesian inference in a single forward pass [@muller2021transformers].
  - They can act as surrogates for BO [@muller2023pfns4bo].
  - They can extrapolate learning curves [@adriaensen2023efficient].
  - They can drive freeze-thaw BO, where partly trained configurations are paused and resumed [@rakotoarison2024context; @fredsgaard2026icicle].
  - They can pick and adapt modern ML pipelines [@balef2025context].
- **OptFormer:** a transformer trained on Google Vizier's tuning history that can imitate at least seven different HPO algorithms [@chen2022learning].
- **Other learned components:**
  - multi-fidelity methods that decide which configuration to train further [@wistuba2022supervising];
  - meta-learned choice of pre-trained model and fine-tuning settings [@arango2023quick];
  - acquisition functions discovered as code by LLM-guided search [@aglietti2024funbo];
  - reinforcement-learning-trained transformer optimisers [@guo2025grpoformer].
- **Learning curves** link these methods: predicting final performance from partial training supports early stopping, model selection and budget allocation [@mohr2022learning; @nguyen2024meta].

### 5. Large language models

LLMs bring prior knowledge about algorithms and datasets in natural language.

- **As the optimiser:** prompted with descriptions of the dataset and model, LLMs suggested configurations that, within constrained budgets, matched or beat BO on standard benchmarks [@zhang2023hyperparameter].
- **Inside BO:** LLAMBO frames BO in natural language [@liu2024enhance].
- **As agents** that run the tuning or a whole pipeline [@liu2024agent; @trirat2024automl].
- **Engineering features from the dataset's description** (CAAFE) [@hollmann2023automated].
- **As in-context meta-learners:** recommending competitive models and hyperparameters from dataset metadata without search, better when the prompt includes results from earlier tasks [@hili2025llms].
- **Newer work:**
  - managing the hypotheses an LLM proposes in BO [@chen2026fgss];
  - feeding BO the information experiments produce besides the score (training curves, notes) [@karagozlu2026bayesian];
  - combining LLMs with meta-knowledge for specific domains [@saadallah2026meta; @bal-ghaoui2025metallmix].
- **Surveys:** [@gu2024constructing; @huang2024meets].
- Evidence is still mostly on small budgets and selected benchmarks. Comparisons such as Optuna against a fine-tuned Code Llama are early [@kochnev2025optuna].

### 6. Tabular foundation models: meta-learning taken to the limit

**Idea:** instead of tuning a model per dataset, pre-train one model across millions of (mostly synthetic) datasets, so that predicting for a new table is in-context learning: the training rows are the "prompt", and there's no training or tuning. The article [Tabular foundation models](foundation-models.md) covers these models paper by paper, including what each was trained on.

- **TabPFN** solved small classification problems in under a second without tuning [@hollmann2022tabpfn].
  - Its successor outperformed all previous methods on datasets with up to 10,000 samples, beating in 2.8 seconds an ensemble of strong baselines tuned for 4 hours. It is "a learning algorithm that is itself learned across millions of synthetic datasets" [@hollmann2025accurate].
  - **TabPFN-2.5** handles up to 50,000 rows and 2,000 features [@grinsztajn2025tabpfn].
    - It leads the TabArena benchmark and matches AutoGluon 1.4's four-hour tuned ensemble.
    - Its distillation engine produces a small MLP or tree ensemble for fast deployment.
- **Larger tables:**
  - **TabICL** builds row embeddings first, so in-context learning scales to 500,000 rows. It matches TabPFN v2 while being up to 10 times faster, and on 53 datasets with more than 10,000 rows it beat TabPFN v2 and CatBoost [@qu2025tabicl]. Its successor, TabICLv2, adds regression and was ahead of the tuned Real-TabPFN-2.5 on two benchmarks without tuning [@qu2026tabiclv2].
  - **Other models:** TabDPT scales on real data [@ma2024tabdpt], plus Mitra [@zhang2025mitra], LimiX [@zhang2025limix], TabSwift [@liu2026tabswift] and TabFM [@kong2026tabfm].
  - **Continued pre-training on curated real tables** improves TabPFN further [@garg2025real].
- **The prior is the model:** what these models can do depends on the synthetic task distribution they are trained on, which is now studied directly [@bouadi2026shaping; @turkmen2026evaluating; @bartz-beielstein2026structured].
- **Their behaviour is being probed** [@mccarter2025exactly; @ye2025closer].
- **Tooling:** TabTune unifies inference and fine-tuning across models [@tanna2025tabtune]. TabFM-Auto adds what these models ignore, column names and task descriptions, through self-evolving agent pipelines [@fu2026tabfm].
- **Where they stand:**
  - **TabArena:** gradient-boosted trees remain strong on practical tables, deep learning has caught up under larger budgets with ensembling, foundation models excel on smaller datasets, and ensembles across models advance the state of the art [@erickson2025tabarena].
  - **Beyond IID:** open-source foundation models are competitive up to about 100,000 training rows, including temporal and high-dimensional data, while **tuned traditional models lead on large and grouped data** [@purucker2026beyond].

### 7. Algorithm selection

Choosing *which* algorithm to use, often before or without running them.
- **From partial learning curves** under a budget [@nguyen2024meta].
- **With LLMs before any training** [@belkhiter2025pre], and by enlarging small meta-datasets with LLM-generated datasets [@zhu2026llm].
- **Interpretable models** across 216 datasets, analysed with meta-features [@billa2026interpretable].
- **A methodological warning:** oracle "upper bounds" reported for decomposed selectors can overstate what a deployable system achieves [@zhang2026partition].
- **Surveys:** [@garouani2025experimental; @baratchi2024automated].

## Evaluating meta-learning honestly

Meta-learning results are easy to overstate: earlier datasets may overlap the test datasets, benchmarks differ, and gains are small compared with noise.

- **Shared, curated benchmarks:**
  - **OpenML benchmarking suites:** OpenML-CC18 [@bischl2017openml].
  - **HPO-B:** a common large-scale benchmark for transfer HPO, made because papers used inconsistent small meta-datasets [@arango2021hpo].
  - **YAHPO Gym:** 700+ multi-fidelity problems; it shows that the widely used tabular benchmarks can produce unfaithful rankings [@pfisterer2021yahpo].
  - **AMLB:** best practices for comparing AutoML systems on 71 classification and 33 regression tasks [@gijsbers2022amlb].
  - **TabArena:** a living, maintained benchmark [@erickson2025tabarena].
- **Optimisers:** SMAC3 is a widely used BO package [@lindauer2021smac3].
- **Protocol:** whatever the method, hold out whole datasets (not rows) from the meta-training data, remove duplicates and near-duplicates of the test datasets, and compare with a **random-neighbour control**, not only with library defaults. Otherwise a "learned" warm start may be just a good default in disguise. The next section shows exactly this.

## What AutoML Studio does

This project tried both main routes. Full numbers: [benchmarks/RESULTS.md](https://github.com/MainTechAI/AutoML/blob/master/benchmarks/RESULTS.md).

### The similarity-based warm start: no detectable benefit

The legacy engine has a warm start in the spirit of Dataset2Vec and Feurer et al. It uses meta-features of 512 OpenML datasets and starts the search from the best configurations of the nearest ones.
- **How it was tested:** on **52 held-out OpenML datasets**, 25% of each dataset was held out and the meta-features were computed on the rest only. The dataset itself and same-name versions were excluded from the neighbours.
- **The result** (test accuracy differences, Wilcoxon, Holm across 17 comparisons):

| Comparison | Mean difference | Wins / ties / losses | Holm p |
|---|---|---|---|
| Random forest: configs of the nearest datasets vs library defaults | +0.31 pp | 20 / 16 / 16 | 1.0 |
| Random forest: nearest vs **random** datasets | −0.08 pp | 16 / 16 / 20 | 1.0 |
| MLP: nearest vs random | +0.44 pp | 20 / 10 / 22 | 1.0 |
| End to end, same budget: with vs without the warm start | +0.58 pp | 17 / 18 / 17 | 1.0 |

- **Configurations from the most similar datasets were no better than from random datasets**, so the similarity search added nothing.
- A meta-learned configuration ended up as the best model in only 5 of 52 end-to-end runs.
- The feature is therefore marked experimental and isn't used by `automl_v2`.
- This matches the recent warm-start findings above [@pudowski2024rethinking; @zajko2025encoders].

### A learned portfolio: shipped

Following the portfolio line of work [@pfisterer2018learning; @feurer2020auto; @salinas2023tabrepo], `automl_v2` evaluates a fixed list of configurations before its Optuna TPE search.
- **How it was built:** 161 candidate configurations were evaluated by 3-fold cross-validation on 100 OpenML datasets disjoint from the benchmark. 25 were then chosen greedily, each time adding the one that most raises the mean, over datasets, of the best normalised score in the portfolio.
- **On its own training datasets (leave one dataset out):** 69 wins and 14 losses against library defaults.
- **On the AutoML Benchmark's 55 tasks**, with stacking on in both:

| Budget | Learned portfolio vs library defaults | p |
|---|---|---|
| 30 minutes | 37 wins / 16 losses | **0.005** |
| 5 minutes | 25 wins / 30 losses | 0.10 |

- **`portfolio="auto"`** therefore uses the learned portfolio from 15-minute budgets up and library defaults below. The switch point is a judgement between the two measured budgets.
- **Not used for regression:** the portfolio was learned on classification datasets, so regression starts from each family's defaults.

### Foundation models: strong where they run

- **On CPU** (8 cores, 16 GB, 5 minutes for the other systems), TabICLv2 had the **single best score on 18 of the 55 tasks**, more than any other system. But it failed 72 of its 165 runs, all by running out of memory, on most tasks above 10,000 rows. TabPFN v2 failed 48: 21 were too slow and 27 unsupported (more than 500 features or more than 10 classes).
- **On a GPU**, TabICLv2 finished every run, in 8 s at the median, and ranked first of the 14 systems, ahead of AutoGluon.
- They are natural candidates as ensemble members for small data.
- **A caution about TabPFN v2:** the checkpoint the package loads by default was trained further on real datasets, and six of our 55 tasks are among them. Its gain over the original synthetic-only checkpoint is no larger on those six than on other tasks, but six tasks can only show a large effect. The article [Tabular foundation models](foundation-models.md) has the check and the measured effect.

### Also in the search

- **Ensemble selection** over out-of-fold predictions and **stacking** follow the auto-sklearn and AutoGluon designs [@feurer2015efficient; @erickson2020autogluon].
- The baselines on the Results page ("Better than guessing?") are the evaluation-side counterpart: every result is compared with what no learning at all would achieve.
- **Many near-best models:** a search usually ends with several candidates, often of different families, that score almost as well as the winner. The article [Rashomon sets](rashomon-sets.md) covers what such sets are, how their models differ, and how large they were in this project's benchmark and searches.

## Open questions

- **When does similarity help?** The evidence for meta-feature warm starts is mixed, and good protocols (held-out datasets, random-neighbour controls) are rare.
- **Portfolios for regression and for this app's families:** the current portfolio is classification-only.
- **Foundation models in the ensemble:** the AutoML Benchmark suggests they win often on small data. The question is how to add them without the GPU and time-outs.
- **LLM-proposed plans:** AutoML Studio's AI plan is checked before use and can be run side by side with a preset. Whether it helps is exactly the kind of claim the Experiment mode is built to test.

## References

[[references]]
