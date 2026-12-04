# Rashomon sets

*Many different models are often about as good as the best one: what that set of models is, why it exists, how the models in it differ, how to find it, and what it means for AutoML, with measurements on this project's benchmark and search.*

## In short

- **What it is:** the **Rashomon set** is every model whose error is within a small tolerance of the best model's error. The name is Breiman's "Rashomon Effect", after Kurosawa's film in which witnesses of one incident tell very different stories [@breiman2001statistical; @rudin2024amazing].
- **Why it matters:** models in the set score alike but are not alike.
  - **They predict differently for individual rows.** On a recidivism dataset, 44% of the people got a different prediction from at least one linear classifier whose training error was within one percentage point of the best [@marx2020predictive].
  - **They rely on different features** [@fisher2019all; @dong2020exploring], **differ in fairness** [@coston2021characterizing] and **behave differently when the data change** [@damour2022underspecification].
  - **A large set often contains a simple model** that is as accurate as the complex ones [@semenova2022existence; @rudin2024amazing].
- **In AutoML:** a search already fits and scores many models, often of several families, so an approximate Rashomon set comes almost free from its history [@cavus2025beyond; @woznica2026equally]. Such a set is a sample of what the search happened to try. A sampled set shows that multiplicity exists, but can't show that it is absent [@marx2020predictive; @hsu2022rashomon].
- **What we measured** ([details](#what-this-project-measured)):
  - **Among the 14 systems of our benchmark,** the set within 5% of the best error had a median of 2 systems. On 24 of 55 tasks only the best system was in it.
  - **Inside one automl_v2 search,** on 13 small tasks, the set within 5% had a median of 5 candidates, from 1 to 91. It held models of more than one family on 7 tasks, but a simple family (such as logistic regression) on only 1. On three tasks the members predicted another class than the best candidate for 21% to 37% of the rows.

## What a Rashomon set is

- **Where the name comes from.** Breiman introduced it in 2001: "What I call the Rashomon Effect is that there is often a multitude of different descriptions [equations f(x)] in a class of functions giving about the same minimum error rate" [@breiman2001statistical].
  - **His main example is subset selection.** With 30 variables there are about 140,000 five-variable linear regressions, and generally many of them have a residual sum of squares within 1.0% of the lowest. He shows three such equations built on different variables: "each one tells a different story about which variables are important."
  - **Trees and neural networks too.** Removing a random 2 to 3% of the data can give a quite different tree with almost the same test error. 100 runs of a small neural network from new random initial weights found 32 distinct minima with about equal test error.
  - **He tied it to instability:** when many models have about the same error, a slight change in the data makes the procedure jump from one to another. His remedy was to aggregate over them. He cites bagged logistic regressions that were more accurate and more stable than one selected four-variable model.
  - His tolerance, 1.0% of the lowest RSS, is relative, like the one this project uses.
- **Definition.** Fix a class of models (all logistic regressions, all trees of depth 4, or everything an AutoML search can produce), a loss and a tolerance ε. The Rashomon set is every model in the class whose loss is at most the best model's loss plus ε [@fisher2019all; @semenova2022existence].
- **The tolerance comes in two forms.**
  - **Additive:** loss at most the best loss plus ε, for example 0.01 for one percentage point of error rate [@marx2020predictive; @semenova2023path].
  - **Relative:** loss at most (1 + ε) times the best loss, so ε = 0.05 means "at most 5% worse" [@dong2020exploring; @xin2022exploring; @ewald2026cashomon].
- **Common values** are 1% to 5%:
  - 1% of the best loss for sparse additive models [@zhong2023exploring], and 1% of a benchmark model's loss in an audit of a risk score [@coston2021characterizing];
  - 5% relative, described as a common heuristic [@laberge2023partial] and used in AutoML settings [@cavus2025beyond; @ewald2026cashomon].
- **Choosing ε from the data.** Several papers set ε from the uncertainty of the best model's score: a confidence interval from the bootstrap or cross-validation, or a generalisation bound [@marx2020predictive; @watsondaniels2023predictive; @hsu2022rashomon].
  - A *capture bound* is the smallest ε for which the set contains the truly best model of the class with high probability [@laberge2023partial].
  - The largest ε for which every member is statistically indistinguishable from the others depends on the number of rows the models are scored on [@paes2023inevitability]; see [Why many good models exist](#why-many-good-models-exist).
  - The **one-standard-error rule** is a close relative. With cross-validation, "we choose the most parsimonious model whose error is no more than one standard error above the error of the best model". The standard error comes from the error estimates of the individual folds [@hastie2009elements].
    - The book applies it along one complexity parameter: the number of predictors, a penalty, the size of a tree. It calls the rule conservative, because the error curve "is estimated with error". In its simulated example the rule picks 9 predictors where the true model has 10 [@hastie2009elements].
    - Bischl et al. suggest it for comparing learners of increasing complexity, from a single-feature linear model to a full AutoML search space [@bischl2021hyperparameter].
- **On which data.** The papers measure the loss on the training data [@marx2020predictive; @semenova2022existence], by repeated cross-validation [@ewald2026cashomon] or on a test set [@woznica2026equally]. Training loss describes the fitted models; held-out loss describes models that are equally good on new data.

**How a set is described.** The size of the set is only the start. These are the measures used in the papers:

| Measure | What it counts | Source |
|---|---|---|
| Rashomon ratio | the share of the model class that is in the set | [@semenova2022existence] |
| Pattern Rashomon ratio | the share of distinct prediction patterns (vectors of predicted labels) that come from the set | [@semenova2022existence] |
| Ambiguity | the share of rows on which at least one member predicts another label than the reference model | [@marx2020predictive] |
| Discrepancy | the largest share of rows on which one member predicts another label than the reference model | [@marx2020predictive] |
| Obscurity | the average share of rows on which a member predicts another label than the reference model | [@cavus2024experimental] |
| Viable prediction range | for one row, the lowest and highest predicted probability over the set | [@watsondaniels2023predictive] |
| Rashomon capacity | for one row, from 1 (all members give the same probabilities) to the number of classes (each class is certain for some member) | [@hsu2022rashomon] |
| Model class reliance | for one feature, the lowest and highest permutation importance over the set | [@fisher2019all] |
| Explanation hackability | 1 minus the largest share of members that agree on one feature being among their k most important | [@woznica2026equally] |

- **Ambiguity is never smaller than discrepancy,** and the two need not move together: on a mammography dataset, with logistic models whose loss is within an additive tolerance of 0.01 of the best, the predicted risk could move by 20 percentage points for 35.3% of the patients, but no single alternative model moved it that far for more than 3.6% [@watsondaniels2023predictive].
- **A larger set is not always a more varied one.** Neural networks retrained with new weight initialisations tended to give smaller sets than networks retrained with a new batch order, but more disagreement in predictions [@apicella2026impact].

## Why many good models exist

A synthesis sorts the causes into three groups [@parikh2026why]:

- **Statistical: finite and noisy data.** With few rows, many models can't be told apart; this shrinks as data grow. Label noise has a further effect: it widens the gap between training and test error, which leads analysts to simpler or more regularised classes, and those have larger Rashomon sets [@semenova2023path].
  - **How few is few: Paes et al. make this precise for classification error** [@paes2023inevitability]. Two models count as indistinguishable when no test on the available rows can reliably tell which has the lower error, or, in a practical version, when the confidence intervals of their errors overlap. For any tolerance there is a number of rows below which every model in the set is indistinguishable from every other. With so few rows, the Rashomon effect is unavoidable.
  - **Their example:** on 5,000 test rows, every model within 7.4% of the lowest error (Hoeffding intervals) or 2.8% (exact Clopper–Pearson intervals) is indistinguishable from the best, even at 50% confidence. They conclude that the common 1% tolerance "is likely severely underestimating the size of the Rashomon set".
    - These percentages hold for a best error of about 0.32. The paper does not state it; it follows from their formula and figure.
    - With a smaller best error, the same interval width is a larger relative tolerance.
  - **Assumptions and limits:**
    - the testing result covers the 0–1 loss only, and needs every model's error to stay above some known positive value;
    - the authors note that overlapping intervals are not a rigorous test of equality;
    - the models are fixed in advance and scored on an independent test set. Our reading: candidates chosen on the same cross-validation, as in an AutoML search, fall outside these results.
- **Structural: the problem itself.** Non-convex losses have many optima, and missing variables make some parameters impossible to pin down. More data of the same kind does not remove this [@parikh2026why].
- **Procedural: choices made while modelling.** Random seeds, batch order, early stopping, the model class and its regularisation.
  - **Seeds alone are enough.** Fifty ResNet-50 networks that differ only in their random seed have the same ImageNet accuracy (0.759, standard deviation 0.001) but any two of them disagree on 16% of the images on average, and their accuracy on pixelated images ranges much more widely (standard deviation 0.024) [@damour2022underspecification].
  - **Also on tabular data:** on seven datasets, five of them tabular, deep models that differed only in their seed or in one left-out training row gave conflicting predictions for up to 57% of the test rows, more commonly for 5 to 10% [@black2022selective].
  - **Preprocessing:** balancing an imbalanced dataset by resampling (SMOTE and similar) increased the disagreement within the set; some combinations with feature filtering reduced it [@cavus2024experimental; @cavus2025investigating].
- **Correlated features** are a simple mechanism: on a synthetic dataset with three correlated features, a linear model, a tree, a forest and a neural network reach the same test R² of 0.729 and still describe the effect of each feature differently [@biecek2024performance].

## What differs between models in the set

- **Individual predictions.**
  - Exact computations for linear classifiers on eight recidivism datasets: at a tolerance of one percentage point of training error, ambiguity ranged from 4% to 53% [@marx2020predictive].
  - The burden is uneven: on one dataset, 72.9% of African-American defendants and 37.2% of Caucasian defendants could receive a conflicting prediction from a competing model [@marx2020predictive].
- **Which features matter.**
  - **Model reliance** is a model's loss with a feature scrambled divided by its loss with the feature intact; 1 means the model does not use the feature. Among good models that predict the COMPAS risk score, reliance on race and sex ranged from 1.00 to 1.56, and on age and criminal history from 1.77 to 3.61 [@fisher2019all].
  - A *variable importance cloud* maps the importance of every feature for every model in the set; it shows, for example, that race matters only in models where criminal history matters less [@dong2020exploring].
  - Statements that hold for every model in the set can be kept as *partial orders* of feature importance [@laberge2023partial].
  - Importance also changes with the data: across 500 bootstrap samples of one small dataset, the set ranged from ten models to over ten thousand. Averaging over such samples gives a more stable measure [@donnelly2023rashomon].
  - Explanations of nearly identical neural networks differ [@muller2023empirical], and so do partial dependence profiles of near-optimal models in medical data [@kobylinska2024exploration].
- **Fairness.** Among models within 1% of the training loss of the COMPAS risk score, the difference in average score between black and white defendants ranged from −0.060 to 0.120. COMPAS itself had 0.194, more than any model in the set [@coston2021characterizing].
- **Behaviour after deployment.** Models that are equivalent on i.i.d. test data can differ widely on shifted data, and the shifted-data accuracy is not predicted by the i.i.d. accuracy [@damour2022underspecification].
- **Simplicity.** On the FICO credit data, seven models from a random forest to an 8-layer neural network reached test AUCs between 0.757 and 0.806 (each ±0.017 to 0.028 over folds), and the highest came from an interpretable two-layer additive risk model [@rudin2024amazing].
  - On 38 datasets, whenever the Rashomon set was large, five algorithms from logistic regression to boosting performed alike [@semenova2022existence].
- **A risk: choosing a model for its explanation.** On 23 datasets, an hour of auto-sklearn search found models more accurate than a default random forest. On about a third of the datasets, almost every such model put a different feature first than the random forest; on about another third, none did. A search aimed at a desired explanation found such a "defensible" model within 6 minutes on 14 of the 23 [@sharma2025x]. The authors call this *X-hacking*.

## How Rashomon sets are found or approximated

- **Exact, for small or structured classes.**
  - **Sparse decision trees:** TreeFARMS enumerates every tree in the set with branch and bound. Natural alternatives (random forests, BART, trees on data subsets) found only "a tiny sliver" of it [@xin2022exploring].
  - **Linear classifiers:** mixed-integer programs find, for each row, the best model that predicts it differently [@marx2020predictive; @watsondaniels2023predictive].
- **Approximate.**
  - **Ellipsoids** around the best coefficients, for logistic regression [@dong2020exploring] and sparse additive models, where a user can then look for a model in the set that is, for example, monotone in a feature [@zhong2023exploring].
  - **Perturbation:** push a trained network's weights to raise one class's score until the loss leaves the set [@hsu2022rashomon], or apply dropout to the weights at prediction time, which the authors report as 20 to 5,000 times faster than retraining and similar baselines [@hsu2024dropout].
  - **Retraining** with other seeds, data subsets or hyperparameters: the simplest, and the one that finds the least. On compas_arrest, 1,100 sampled logistic regressions showed ambiguity 10% and discrepancy 7%; the exact values are 44% and 17% [@marx2020predictive].
- **Across model classes.** The *CASHomon set* is the Rashomon set over several model classes and their hyperparameters, the space an AutoML system searches. Its authors find its members with a Gaussian-process method for level-set estimation, which on average told members from non-members better than random search and Bayesian optimisation [@ewald2026cashomon].
- **Every estimate from a sample is a lower bound.** "Unless the Rashomon set can be fully characterized, all estimates of multiplicity metrics are underestimates" [@hsu2022rashomon].

## Rashomon sets and AutoML

- **An AutoML search samples a CASHomon set.** It evaluates many configurations of several families with one validation protocol. Its history therefore contains a set of near-best models across families, biased towards the regions the optimiser chose to explore [@ewald2026cashomon; @woznica2026equally].
- **Studies that use the search history:**
  - **H2O on 35 regression datasets:** with 20 models and 6 minutes per dataset, the set within 5% held 1 model on 6 datasets and up to 21 of 22 models on another. On most datasets the best model's partial dependence profile (the average prediction as one feature varies) lay inside the confidence band of the set's averaged profile at fewer than 70% of the points [@cavus2025beyond].
  - **AutoGluon and H2O on 28 binary tasks, 2 hours per fold:** a larger share of AutoGluon's models was in the set, but they predicted alike; H2O's members disagreed more and agreed less on the most important features [@woznica2026equally].
  - **auto-sklearn:** see X-hacking above [@sharma2025x].
- **Ensembles already use the set.** Greedy *ensemble selection* adds, one at a time, the model from the library that most improves the ensemble on validation data [@caruana2004ensemble]. automl_v2 builds its ensemble this way, so the ensemble's weights show which near-best models it actually uses.
- **Averaging reduces multiplicity.** *Selective ensembles* vote over models from different seeds and abstain when the vote is not clear. With 10 or more models, no test row got conflicting predictions from two such ensembles, and they abstained on 1 to 5% of the rows except on the most unstable dataset [@black2022selective]. Larger ensembles of dropout models also lowered the multiplicity measures [@hsu2024dropout].
- **Choosing within the set deliberately.** Model selection on accuracy alone makes an arbitrary choice among equals. One proposal is a documented *meta-rule*: write down the criteria besides accuracy (features allowed, fairness, size), keep only the models that meet them, and say how any remaining disagreement is resolved [@black2022model]. A systematic review of 80 papers sorts such choices into intentional, conventional and arbitrary ones [@ganesh2025systemizing].

## What this project measured

The method, the full tables and the commands are in [benchmarks/RESULTS.md](https://github.com/MainTechAI/AutoML/blob/master/benchmarks/RESULTS.md#rashomon-sets); every number comes from [`summary_rashomon_systems.csv`](https://github.com/MainTechAI/AutoML/blob/master/benchmarks/results/summary_rashomon_systems.csv) and [`summary_rashomon_search.csv`](https://github.com/MainTechAI/AutoML/blob/master/benchmarks/results/summary_rashomon_search.csv), written by [`benchmarks/rashomon.py`](https://github.com/MainTechAI/AutoML/blob/master/benchmarks/rashomon.py). Error is 1 − ROC-AUC for the 31 binary tasks and log loss for the 24 multiclass tasks, the metrics the systems optimised. Tolerances are relative: a member's error is at most (1 + ε) times the best error.

### Among the 14 benchmark systems

The published 300-second tables, 55 tasks of the AutoML Benchmark [@gijsbers2022amlb], 3 folds each; no new runs. "CPU" is the table with all 14 systems on 8 cores; "GPU" is the same with TabICL and TabPFN run on a GH200 GPU.

| Systems within ε of the best | ε = 1% | ε = 2% | ε = 5% | ε = 10% |
|---|---|---|---|---|
| CPU: set size, median (mean) | 1 (1.49) | 1 (2.00) | 2 (3.38) | 4 (4.69) |
| CPU: tasks where only the best system is in the set | 43 of 55 | 39 | 24 | 17 |
| GPU: set size, median (mean) | 1 (1.49) | 1 (2.02) | 2 (3.20) | 3 (4.65) |
| GPU: tasks where only the best system is in the set | 44 of 55 | 36 | 23 | 17 |

- **At 5% the best system usually has company:** on 31 of 55 CPU tasks at least one other system is in the set, up to 13 of the 14.
- **Single-model systems are often in the set.** At 5% on CPU, a system that returns one model (CatBoost, LightGBM or random forest with library defaults, or FLAML, TPOT or auto_ml, which return their best model or pipeline) is in the set on 23 tasks. Counting only the untuned defaults, it is 18 tasks: CatBoost on 14, LightGBM on 8, random forest on 3.
- **On two tasks an untuned default was alone in the set:** LightGBM on kr-vs-kp and random forest on Internet-Advertisements, where every other system's error was more than 5% higher.
- **Sometimes at a tenth of the cost.** On 14 CPU tasks a member of the 5% set needed at most 10% of the best system's fit and predict time, mostly untuned CatBoost (9 tasks) or LightGBM (7).
- **Which systems are in the set (5%, CPU):** AutoGluon on 34 tasks, TabICL 24, LightAutoML 16, TabPFN 16, automl_v2 16, mljar 15, CatBoost 14. On the GPU, TabICL is in the set on 42 tasks and AutoGluon on 29.
- **Where only one system qualifies, the best error is small.** The median best error is 0.039 on the 24 single-system CPU tasks against 0.20 on the others; 9 of the 12 tasks with a best error below 0.02 have a single system. A relative tolerance of a tiny error is tiny: at an error of 0.001, 5% allows 0.00005.
- **With a paired one-standard-error rule over the 3 folds,** the set has a median of 1 system and only one system on 31 tasks. Three folds give a very rough standard error, so this is the least reliable of the measures.

### Inside one automl_v2 search

automl_v2 ran with the benchmark's settings (300 s, `n_jobs=8`, seed 0) on fold 0 of 13 tasks with 513 to 9,949 training rows, on a local PC. Every model the search scored is a candidate: portfolio configurations, tuned trials and up to two stacked models. Its error is the engine's 5-fold cross-validated error on the training data. The engine keeps out-of-fold predictions only for its best 25 candidates, so the measures that compare predictions use only the members among those.

| Within ε of the best candidate | ε = 1% | ε = 2% | ε = 5% | ε = 10% |
|---|---|---|---|---|
| Set size, median (range) | 3 (1–20) | 4 (1–27) | 5 (1–91) | 7 (1–192) |
| Model families in the set, median (range) | 1 (1–3) | 1 (1–3) | 3 (1–6) | 3 (1–9) |
| Tasks with a simple family in the set | 0 of 13 | 0 | 1 | 2 |
| Ambiguity, median (largest) | 0 (0.30) | 0.006 (0.37) | 0.040 (0.37) | 0.058 (0.39) |
| Share of the ensemble's weight on set members, median | 0.63 | 0.67 | 0.68 | 0.88 |

- **Several near-best candidates, often of several families.** At 5% the set had one model family on 6 of the 13 tasks, and up to 6 families (counting a stacked model as one) on cmc.
- **Simple models were rarely among them.** The default search tries two simple families, logistic regression and k-nearest neighbours. At 5% one of them was in the set only on blood-transfusion, where logistic regression was 4.55% behind the best. In the benchmark, by contrast, an untuned CatBoost was within 5% of the best system on 14 tasks. Our reading, not tested here: the systems differ more from each other than a search's tuned candidates do.
- **Near-best candidates can disagree a lot.** Ambiguity at 5% was 0.37 on cmc, 0.34 on first-order-theorem-proving and 0.21 on steel-plates-fault. On first-order-theorem-proving, for one training row in ten, the predicted probability of some class differed by 0.47 or more between members. On tasks with errors near zero (kr-vs-kp, PhishingWebsites, segment) the members agreed on nearly every row.
- **Rarely much cheaper.** The fastest member's fit time was 92% of the best's at the median; on 4 tasks a member needed at most a quarter of it.
- **The ensemble does not stay inside the set.** It put all its weight on set members on 3 tasks and less than half on 4. On kr-vs-kp the best error is 0.00018, so 5% leaves room for nothing but the best and one other candidate, and 98% of the weight went elsewhere. The ensemble's out-of-fold error was below the best candidate's on all 13 tasks.
- **One search overran its budget badly:** micro-mass (20 classes) ran 525 s on 300 s and produced only 2 candidates.

### Limits

- **Finished systems, not a model-selection procedure.** The systems table compares the final models of 14 systems on their test scores. It shows how many systems are about as good on each task, not which one a user could have picked in advance.
- **Test scores and three folds.** Small differences between systems are within the noise of three folds, and a standard error from three folds is itself rough.
- **The search sets are lower bounds.** They contain only what one search with one seed evaluated, on one fold, and the engine keeps predictions only for the best 25 candidates, so on 3 tasks the disagreement measures cover only part of the 5% set. The cross-validated errors were also used to select the candidates, so the best one is optimistic.
- **Relative tolerance.** It is strict when the best error is near zero, and log loss and 1 − AUC are not on the same scale, so the same ε is not equally strict on binary and multiclass tasks.

## Using it in practice

**In AutoML Studio,** the Results page has a card *Models about as good as the best*. It is computed once when a search finishes, from what the search stored: the cross-validation scores on the training rows and the kept predictions. It changes nothing.
- **The switch** chooses within 1%, 2%, 5% (the default) or 10% of the best, by the relative rule above.
- **The table** lists these models with their gap to the best, their fit time and whether they are in the final model, and marks the fastest one and a simpler one.
- ***Where they disagree*** gives the share of rows on which at least one of them predicts another class than the best one (ambiguity), the same for the most different one (discrepancy) and the rows where their predictions differ most. For a numeric target it gives the range of the predicted values.
- ***What to do with this*** names the simpler or faster alternative; the model you download stays the same.

In Python, `rashomon_set()` and `rashomon_report()` give the same numbers.

- **Report how many models are about as good,** not only the winner. Marx et al. ask for multiplicity to be measured and reported like test error [@marx2020predictive].
- **Choose the tolerance from the uncertainty of the score,** for example its standard error over folds, and check that conclusions hold for nearby values [@laberge2023partial; @watsondaniels2023predictive].
- **When the set is large, look for a simpler or cheaper member.** It is likely to exist [@semenova2022existence]. In our benchmark, an untuned CatBoost was within 5% of the best system on 14 of 55 tasks. Inside an automl_v2 search, a simple family was within 5% on only 1 of 13 tasks, so finding one may need a search of its own.
- **For decisions about individuals, look at the rows the members disagree on.** A row with a wide range of predicted probabilities over the set is a row where the choice of model decides the outcome [@watsondaniels2023predictive; @black2022model].
- **Don't select a model for its explanation.** Fix the selection rule before looking at explanations, and report explanations that hold across the set, not those of one member [@sharma2025x; @laberge2023partial].
- **Prefer averages over single picks** where consistency matters: ensembles disagree less than their members [@black2022selective; @hsu2024dropout].

## Open questions

- **Which tolerance and which metric?** Additive or relative, on training, cross-validation or test data: the papers differ. The measured multiplicity changes with the metric that defines the set [@watsondaniels2023predictive], and the authors of the CASHomon study leave open how the tolerance changes which model classes the set contains [@ewald2026cashomon].
- **How biased is a set taken from a search history?** A search spends its time near the best region, so its history can miss whole parts of the set; targeted search finds members more reliably [@ewald2026cashomon].
- **Rashomon sets under distribution shift:** which members keep their accuracy, and can they be found before deployment [@damour2022underspecification; @parikh2026why]?
- **Our own measurements:** one seed and one fold per task, on 13 tasks up to 10,000 rows. More seeds would show how much of the set comes from the search's randomness.

## References

[[references]]
