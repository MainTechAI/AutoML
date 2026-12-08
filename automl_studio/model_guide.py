"""The model guide: what each model family is, its strengths and weaknesses, and when to use it.

The prose lives here; ``build()`` adds what the search actually does with each family, read from the live
registries (whether it is in the default search, the hyperparameters and ranges it tunes, size limits), and
writes ``automl_studio/model_guide.json`` (read by the app's Model guide page, also in the hosted demo) and
``docs/models.md`` (the same guide on GitHub). Regenerate after changing a family or its search space:

    python -m automl_studio.model_guide

``tests/test_model_guide.py`` fails when a family has no entry or the generated files are out of date.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = Path(__file__).resolve().parent / "model_guide.json"
MD_PATH = ROOT / "docs" / "models.md"

SKL = "https://scikit-learn.org/stable/modules/"

GROUPS = [
    ("boosting", "Gradient boosting", "Many small trees, each correcting the errors of the ones before. Usually the "
     "strongest choice for tables."),
    ("trees", "Tree ensembles and single trees", "Trees vote or average; robust, need little preparation."),
    ("linear", "Linear models", "A weighted sum of the columns. Fast, interpretable, strong when relationships are "
     "roughly straight lines."),
    ("kernel", "Kernel and neighbour methods", "Predict from how similar a row is to the training rows."),
    ("neural", "Neural networks", "Layers of weighted sums with non-linear steps in between. The PyTorch families run "
     "on an NVIDIA or Apple GPU when there is one, and need the optional PyTorch install."),
    ("probabilistic", "Probabilistic models", "Model how the data are distributed in each class."),
    ("baseline", "Baselines", "Ignore the columns; the score any real model has to beat."),
    ("stack", "Stackers", "Models trained on other models' predictions; built automatically after the search."),
]

FAMILIES: list[dict] = [
    # ------------------------------------------------------------------------------------------- boosting
    dict(
        id="lightgbm", name="LightGBM", group="boosting",
        summary="Fast gradient-boosted trees that grow leaf by leaf; the usual first choice for tables.",
        how="Builds hundreds of small decision trees one after another; each new tree predicts what the trees "
            "so far got wrong. Numbers are bucketed into histograms, so training is fast even on millions of "
            "rows, and trees grow at the leaf where the error drops most.",
        pros=["Among the most accurate models for tabular data", "Fast to train and to predict",
              "Handles missing values and categories natively", "Little preparation: no scaling needed"],
        cons=["Many hyperparameters; defaults can overfit small tables (fewer than about 500 rows)",
              "Leaf-wise growth makes deep, specific trees unless limited (num_leaves, min_child_samples)",
              "Not interpretable on its own; use column importance"],
        use_when=["Almost any table with more than a few hundred rows", "Mixed numeric and category columns",
                  "You need a strong model quickly"],
        avoid_when=["Very small data, where a linear model or a forest is steadier",
                    "You must explain every prediction with a formula"],
        refs=[("Ke et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. NeurIPS.",
               "https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree"),
              ("LightGBM documentation", "https://lightgbm.readthedocs.io/")],
    ),
    dict(
        id="xgboost", name="XGBoost", group="boosting",
        summary="Regularised gradient-boosted trees that grow level by level; robust and widely used.",
        how="Gradient boosting like LightGBM, with explicit penalties on tree complexity and leaf weights "
            "(reg_lambda, reg_alpha). Trees grow depth by depth (max_depth), which tends to give more balanced, "
            "less specific trees.",
        pros=["Very accurate on tables; a long track record in competitions and industry",
              "Strong regularisation options", "Handles missing values natively"],
        cons=["Usually slower than LightGBM on large data", "Categories need encoding (done here automatically)",
              "Many hyperparameters"],
        use_when=["The same tables as LightGBM; often a useful second opinion in an ensemble",
                  "Data where depth-limited trees generalise better"],
        avoid_when=["Very small data", "Tight training-time budgets on large tables"],
        refs=[("Chen & Guestrin (2016). XGBoost: A scalable tree boosting system. KDD.",
               "https://arxiv.org/abs/1603.02754"),
              ("XGBoost documentation", "https://xgboost.readthedocs.io/")],
    ),
    dict(
        id="catboost", name="CatBoost", group="boosting",
        summary="Gradient boosting with symmetric trees and careful handling of categories; strong defaults.",
        how="Gradient boosting with oblivious (symmetric) trees: every node at a given depth uses the same split. "
            "It is designed to avoid a subtle leak in how boosting uses its own training targets (ordered "
            "boosting) and has its own encoding for categories.",
        pros=["Excellent default settings: often strong without tuning",
              "Symmetric trees are fast to predict and resist overfitting",
              "Good with many category columns"],
        cons=["Slowest of the three boosting libraries to train", "Larger model files",
              "Skipped here on very large tables (rows x columns above 5 million) to keep within the time budget"],
        use_when=["Small to medium tables", "Many category columns", "Short searches where defaults matter"],
        avoid_when=["Very large tables with a short time budget", "Strict limits on model size"],
        refs=[("Prokhorenkova et al. (2018). CatBoost: unbiased boosting with categorical features. NeurIPS.",
               "https://arxiv.org/abs/1706.09516"),
              ("CatBoost documentation", "https://catboost.ai/docs/")],
    ),
    dict(
        id="hist_gb", name="Histogram gradient boosting (scikit-learn)", group="boosting",
        summary="scikit-learn's own LightGBM-style boosting; no extra library needed.",
        how="Gradient boosting on histogram-binned features, modelled on LightGBM, built into scikit-learn. It "
            "supports missing values natively, and categories with up to 250 values (here; more are encoded).",
        pros=["Fast and accurate", "Part of scikit-learn, so models are easy to load anywhere",
              "Native missing-value and category support"],
        cons=["Fewer options than the dedicated libraries",
              "Usually a little behind LightGBM and CatBoost in accuracy"],
        use_when=["Any table; a dependable, dependency-light booster", "Small and fast model plans"],
        avoid_when=["Very small data, like the other boosters"],
        refs=[("scikit-learn user guide: histogram-based gradient boosting", SKL + "ensemble.html")],
    ),
    dict(
        id="adaboost", name="AdaBoost", group="boosting",
        summary="The original boosting method: re-weights the rows each tree got wrong.",
        how="Trains small trees (often single splits) in sequence; after each, the rows it got wrong get more "
            "weight, so the next tree focuses on them. The final prediction is a weighted vote.",
        pros=["Simple and well understood", "Works with very small trees, so models are small"],
        cons=["Sensitive to noisy labels and outliers, which keep gaining weight",
              "Clearly behind modern gradient boosting in accuracy"],
        use_when=["Comparing with classic methods", "Clean data with little label noise"],
        avoid_when=["Noisy labels or outliers", "When you just want the most accurate model"],
        refs=[("Freund & Schapire (1997). A decision-theoretic generalization of on-line learning and an "
               "application to boosting. Journal of Computer and System Sciences 55(1).",
               "https://doi.org/10.1006/jcss.1997.1504"),
              ("scikit-learn user guide: AdaBoost", SKL + "ensemble.html")],
    ),
    # ------------------------------------------------------------------------------------------- trees
    dict(
        id="random_forest", name="Random forest", group="trees",
        summary="Hundreds of deep trees on random samples of rows and columns, averaged; hard to break.",
        how="Each tree is grown deep on a bootstrap sample of the rows, choosing each split from a random subset "
            "of the columns. Averaging many different trees cancels out their individual overfitting.",
        pros=["Robust: good results with little tuning", "Rarely overfits badly as trees are added",
              "Handles non-linear effects and interactions", "Works on small data"],
        cons=["Large model files (hundreds of deep trees)", "Slower to predict than boosting",
              "Usually a little less accurate than tuned boosting"],
        use_when=["Small to medium tables", "A reliable baseline", "Noisy data"],
        avoid_when=["Strict limits on model size or prediction time", "Very high-dimensional sparse data"],
        refs=[("Breiman (2001). Random forests. Machine Learning 45(1).", "https://doi.org/10.1023/A:1010933404324"),
              ("scikit-learn user guide: forests of randomized trees", SKL + "ensemble.html")],
    ),
    dict(
        id="extra_trees", name="Extremely randomised trees", group="trees",
        summary="A random forest that also picks split points at random; faster and often as good.",
        how="Like a random forest, but each split's threshold is drawn at random instead of optimised, and trees "
            "usually see all rows. The extra randomness lowers variance further and makes training faster.",
        pros=["Fast to train", "Often matches or beats random forests", "Smooth, low-variance predictions"],
        cons=["Large model files", "Can underfit when only a few columns matter (many random splits are useless)"],
        use_when=["The same cases as random forests; a cheap, diverse ensemble member"],
        avoid_when=["Strict size limits", "Many irrelevant columns"],
        refs=[("Geurts, Ernst & Wehenkel (2006). Extremely randomized trees. Machine Learning 63(1).",
               "https://doi.org/10.1007/s10994-006-6226-1"),
              ("scikit-learn user guide: forests of randomized trees", SKL + "ensemble.html")],
    ),
    dict(
        id="decision_tree", name="Decision tree", group="trees",
        summary="One tree of if-then rules; easy to read, rarely the most accurate.",
        how="Splits the rows again and again on the column and threshold that best separate the target, until "
            "the leaves are pure enough or small enough. A prediction follows one path of rules.",
        pros=["Readable rules", "Fast", "No scaling; handles interactions"],
        cons=["Unstable: small changes in the data change the tree", "Overfits unless depth or leaf size is limited",
              "Usually much less accurate than ensembles of trees"],
        use_when=["You need rules a person can follow", "Teaching and quick exploration"],
        avoid_when=["Accuracy matters most"],
        refs=[("Breiman, Friedman, Olshen & Stone (1984). Classification and Regression Trees. Wadsworth.", None),
              ("scikit-learn user guide: decision trees", SKL + "tree.html")],
    ),
    dict(
        id="bagging", name="Bagged decision trees", group="trees",
        summary="Many full trees on bootstrap samples, averaged: a random forest without the column sampling.",
        how="Trains each tree on a random sample of rows (and optionally columns) and averages them. Bagging "
            "reduces the variance of unstable models such as deep trees.",
        pros=["More stable than one tree", "Simple and parallel"],
        cons=["Usually below random forests, whose column sampling makes trees more different",
              "Large models"],
        use_when=["Comparing with classic methods"],
        avoid_when=["You can use a random forest or boosting instead"],
        refs=[("Breiman (1996). Bagging predictors. Machine Learning 24(2).", "https://doi.org/10.1007/BF00058655"),
              ("scikit-learn user guide: bagging", SKL + "ensemble.html")],
    ),
    # ------------------------------------------------------------------------------------------- linear
    dict(
        id="logreg", name="Logistic regression", group="linear", tasks=["classification"],
        summary="A weighted sum of the columns turned into a probability; the classic, interpretable classifier.",
        how="Learns one weight per column (after one-hot encoding categories and scaling numbers) and passes the "
            "weighted sum through the logistic function to get a probability. C controls how strongly the "
            "weights are pulled towards zero.",
        pros=["Fast to train and predict; tiny models", "Interpretable weights",
              "Well-calibrated probabilities", "Strong on small or wide data"],
        cons=["Only straight-line effects unless you add features", "Misses interactions between columns"],
        use_when=["Small data", "You need to explain the model", "A baseline to beat",
                  "Many columns relative to rows"],
        avoid_when=["Strongly non-linear relationships with plenty of data"],
        refs=[("scikit-learn user guide: logistic regression", SKL + "linear_model.html")],
    ),
    dict(
        id="ridge", name="Ridge", group="linear",
        summary="Linear model with an L2 penalty that keeps weights small; stable with correlated columns.",
        how="Fits a weighted sum of the columns while penalising the sum of squared weights (alpha). For "
            "regression it predicts the number directly; as a classifier it fits the classes as +1/-1 targets "
            "and is calibrated afterwards to give probabilities.",
        pros=["Fast and tiny", "Stable when columns are correlated", "Interpretable"],
        cons=["Only straight-line effects", "Keeps every column (no automatic selection; see lasso)"],
        use_when=["Regression baseline and ensemble member", "Many correlated columns", "Small data"],
        avoid_when=["Strongly non-linear relationships"],
        refs=[("Hoerl & Kennard (1970). Ridge regression: biased estimation for nonorthogonal problems. "
               "Technometrics 12(1).", "https://doi.org/10.1080/00401706.1970.10488634"),
              ("scikit-learn user guide: ridge", SKL + "linear_model.html")],
    ),
    dict(
        id="lasso", name="Lasso", group="linear", tasks=["regression"],
        summary="Linear regression with an L1 penalty that sets unhelpful weights to exactly zero.",
        how="Like ridge, but penalises the sum of absolute weights, which drives many weights to exactly zero: "
            "the model selects columns as it fits.",
        pros=["Automatic column selection", "Sparse, easy-to-read models", "Fast"],
        cons=["Picks one of a group of correlated columns somewhat arbitrarily", "Only straight-line effects"],
        use_when=["Many columns, few of which matter", "You want a short list of important columns"],
        avoid_when=["Groups of strongly correlated columns (use elastic net)", "Non-linear relationships"],
        refs=[("Tibshirani (1996). Regression shrinkage and selection via the lasso. Journal of the Royal "
               "Statistical Society B 58(1).", "https://doi.org/10.1111/j.2517-6161.1996.tb02080.x"),
              ("scikit-learn user guide: lasso", SKL + "linear_model.html")],
    ),
    dict(
        id="elastic_net", name="Elastic net", group="linear", tasks=["regression"],
        summary="A mix of ridge and lasso penalties: selects columns but keeps correlated groups together.",
        how="Penalises both the absolute and the squared weights; l1_ratio sets the mix. It selects columns like "
            "lasso while sharing weight across correlated columns like ridge.",
        pros=["Column selection that copes with correlated columns", "Fast, interpretable"],
        cons=["Two penalties to tune", "Only straight-line effects"],
        use_when=["Many correlated columns, some irrelevant"],
        avoid_when=["Non-linear relationships"],
        refs=[("Zou & Hastie (2005). Regularization and variable selection via the elastic net. Journal of the "
               "Royal Statistical Society B 67(2).", "https://doi.org/10.1111/j.1467-9868.2005.00503.x"),
              ("scikit-learn user guide: elastic net", SKL + "linear_model.html")],
    ),
    dict(
        id="huber", name="Huber regression", group="linear", tasks=["regression"],
        summary="Linear regression that is not thrown off by a few extreme values.",
        how="Uses squared error for small residuals and absolute error for large ones (beyond epsilon), so "
            "outliers pull the fit much less than in ordinary least squares.",
        pros=["Robust to outliers in the target", "Interpretable"],
        cons=["Only straight-line effects", "Slower than ridge"],
        use_when=["A linear relationship with some extreme or mis-recorded values"],
        avoid_when=["Non-linear relationships"],
        refs=[("Huber (1964). Robust estimation of a location parameter. Annals of Mathematical Statistics 35(1).",
               "https://doi.org/10.1214/aoms/1177703732"),
              ("scikit-learn user guide: Huber regression", SKL + "linear_model.html")],
    ),
    dict(
        id="sgd", name="Linear model (SGD)", group="linear",
        summary="A linear model trained by stochastic gradient descent; scales to very large data.",
        how="Fits a linear model by taking many small steps on random rows. Different losses give logistic "
            "regression, a linear SVM or a robust (Huber) fit; the penalty can be L2, L1 or both.",
        pros=["Scales to very large data with little memory", "Many losses and penalties"],
        cons=["Sensitive to feature scaling and its own settings", "Usually no better than ridge or logistic "
              "regression on data that fit in memory"],
        use_when=["Very large tables where other linear solvers are slow"],
        avoid_when=["Small data, where exact solvers are better and just as fast"],
        refs=[("Bottou (2010). Large-scale machine learning with stochastic gradient descent. COMPSTAT.",
               "https://doi.org/10.1007/978-3-7908-2604-3_16"),
              ("scikit-learn user guide: SGD", SKL + "sgd.html")],
    ),
    dict(
        id="linear_svc", name="Linear SVM", group="linear", tasks=["classification"],
        summary="A linear classifier that maximises the margin between classes.",
        how="Finds the straight boundary that separates the classes with the widest margin, penalising rows on "
            "the wrong side (C). It gives no probabilities on its own, so they are calibrated afterwards.",
        pros=["Strong on wide, sparse data such as text features", "Fast"],
        cons=["Only straight-line boundaries", "Probabilities need calibration"],
        use_when=["Many columns, e.g. text features", "A linear baseline"],
        avoid_when=["Non-linear problems"],
        refs=[("scikit-learn user guide: linear SVC", SKL + "svm.html")],
    ),
    dict(
        id="linear_svr", name="Linear SVR", group="linear", tasks=["regression"],
        summary="Support vector regression with a straight-line model; ignores errors smaller than epsilon.",
        how="Fits a linear function, ignoring errors inside a band of width epsilon and penalising larger ones "
            "linearly, which makes it fairly robust to outliers.",
        pros=["Fast on many columns", "Robust to small noise and some outliers"],
        cons=["Only straight-line effects", "Sensitive to the scale of the target (standardised here)"],
        use_when=["Wide data with a roughly linear relationship"],
        avoid_when=["Non-linear relationships"],
        refs=[("scikit-learn user guide: support vector regression", SKL + "svm.html")],
    ),
    dict(
        id="lda", name="Linear discriminant analysis", group="probabilistic", tasks=["classification"],
        summary="Assumes each class is a Gaussian cloud with a shared shape; gives a linear boundary.",
        how="Estimates each class's mean and one covariance matrix shared by all classes, then classifies by "
            "which class's Gaussian is most likely. Shrinkage stabilises the covariance estimate.",
        pros=["Fast and stable on small data", "Works with many classes", "Interpretable"],
        cons=["Assumes roughly Gaussian classes with the same spread", "Linear boundaries only"],
        use_when=["Small data with numeric columns", "Many classes and few rows per class"],
        avoid_when=["Strongly non-Gaussian or non-linear data"],
        refs=[("Fisher (1936). The use of multiple measurements in taxonomic problems. Annals of Eugenics 7(2).",
               "https://doi.org/10.1111/j.1469-1809.1936.tb02137.x"),
              ("scikit-learn user guide: LDA and QDA", SKL + "lda_qda.html")],
    ),
    # ------------------------------------------------------------------------------------------- probabilistic
    dict(
        id="qda", name="Quadratic discriminant analysis", group="probabilistic", tasks=["classification"],
        summary="Like LDA, but each class has its own shape; gives curved boundaries.",
        how="Estimates a separate mean and covariance matrix per class, so boundaries between classes are "
            "quadratic curves. reg_param shrinks each covariance towards a simpler one.",
        pros=["Curved boundaries with few parameters", "Fast"],
        cons=["Needs many rows per class (a covariance per class)", "Assumes Gaussian classes",
              "Only used here with up to 300 columns"],
        use_when=["Numeric columns, enough rows per class, classes with different spreads"],
        avoid_when=["Few rows per class", "Many columns"],
        refs=[("scikit-learn user guide: LDA and QDA", SKL + "lda_qda.html")],
    ),
    dict(
        id="naive_bayes", name="Gaussian naive Bayes", group="probabilistic", tasks=["classification"],
        summary="Assumes columns are independent within each class; extremely fast, rough probabilities.",
        how="Models each column in each class as an independent Gaussian and combines them with Bayes' rule.",
        pros=["Extremely fast; works with very little data", "Handles many classes"],
        cons=["The independence assumption is almost never true", "Overconfident probabilities",
              "Usually much less accurate than other models"],
        use_when=["A quick baseline", "Very small data"],
        avoid_when=["Correlated columns", "When probabilities need to be reliable"],
        refs=[("scikit-learn user guide: naive Bayes", SKL + "naive_bayes.html")],
    ),
    dict(
        id="gaussian_process", name="Gaussian process", group="kernel",
        summary="A flexible Bayesian model built on similarity between rows; only for small data.",
        how="Treats the function from columns to target as a draw from a Gaussian process defined by a kernel "
            "(RBF or Matérn here) that says how similar nearby rows are. Prediction weighs the training rows by "
            "that similarity.",
        pros=["Very flexible, smooth fits on small data", "Principled uncertainty (regression)"],
        cons=["Training time grows with the cube of the rows: only used here up to 2,000 rows",
              "Struggles with many columns and categories"],
        use_when=["Small numeric data (a few hundred rows) with smooth relationships"],
        avoid_when=["More than a few thousand rows", "Many category columns"],
        refs=[("Rasmussen & Williams (2006). Gaussian Processes for Machine Learning. MIT Press.",
               "https://gaussianprocess.org/gpml/"),
              ("scikit-learn user guide: Gaussian processes", SKL + "gaussian_process.html")],
    ),
    # ------------------------------------------------------------------------------------------- kernel / neighbours
    dict(
        id="svm", name="Support vector machine", group="kernel",
        summary="Finds a wide-margin boundary (or band, for regression) in a curved, kernel-defined space.",
        how="With the RBF kernel, rows are compared by similarity, and the model keeps only the training rows "
            "that define the boundary (the support vectors). C trades margin width against errors; gamma sets "
            "how local the similarity is. For regression (SVR) errors smaller than epsilon are ignored.",
        pros=["Strong on small and medium data with numeric columns", "Flexible non-linear boundaries"],
        cons=["Training time grows quickly with rows: only used here up to 5,000 rows",
              "Sensitive to scaling (done automatically) and to C and gamma",
              "Classification probabilities need an extra internal cross-validation"],
        use_when=["Small to medium numeric data"],
        avoid_when=["More than a few thousand rows", "Many category columns"],
        refs=[("Cortes & Vapnik (1995). Support-vector networks. Machine Learning 20(3).",
               "https://doi.org/10.1007/BF00994018"),
              ("scikit-learn user guide: support vector machines", SKL + "svm.html")],
    ),
    dict(
        id="knn", name="k-nearest neighbours", group="kernel",
        summary="Predicts from the k most similar training rows; no training, simple to reason about.",
        how="Keeps all training rows. To predict, finds the k closest rows (after scaling) and takes their "
            "majority class or average value, optionally weighting closer rows more.",
        pros=["No assumptions about the shape of the relationship", "Easy to explain with examples"],
        cons=["The model is the whole training table: large and slow to predict",
              "Suffers when there are many irrelevant columns", "Only used here up to 50,000 rows"],
        use_when=["Small, low-dimensional numeric data", "Similar rows really do have similar outcomes"],
        avoid_when=["Many columns", "Strict size or speed limits"],
        refs=[("Cover & Hart (1967). Nearest neighbor pattern classification. IEEE Transactions on Information "
               "Theory 13(1).", "https://doi.org/10.1109/TIT.1967.1053964"),
              ("scikit-learn user guide: nearest neighbours", SKL + "neighbors.html")],
    ),
    dict(
        id="nearest_centroid", name="Nearest centroid", group="kernel", tasks=["classification"],
        summary="Assigns each row to the class whose average row is closest.",
        how="Computes the mean of each class (its centroid) and predicts the class with the nearest centroid. "
            "Shrinkage moves centroids towards the overall mean, dropping columns that don't separate classes.",
        pros=["Tiny and instant", "Works with very little data"],
        cons=["Only linear-ish, spherical class shapes", "Crude probabilities"],
        use_when=["A simple baseline", "Very small data with many columns (e.g. gene expression)"],
        avoid_when=["Classes with complex shapes"],
        refs=[("Tibshirani, Hastie, Narasimhan & Chu (2002). Diagnosis of multiple cancer types by shrunken "
               "centroids of gene expression. PNAS 99(10).", "https://doi.org/10.1073/pnas.082099299"),
              ("scikit-learn user guide: nearest centroid", SKL + "neighbors.html")],
    ),
    # ------------------------------------------------------------------------------------------- neural
    dict(
        id="mlp", name="Neural network (MLP)", group="neural",
        summary="A small fully connected neural network; flexible, but rarely the best on tables.",
        how="Passes the scaled columns through one to three layers of weighted sums with non-linear activations. "
            "Trained by gradient descent with early stopping on a held-out part of the training rows.",
        pros=["Learns smooth non-linear relationships", "Adds diversity to an ensemble of trees"],
        cons=["On tables usually behind gradient boosting", "Sensitive to scaling and settings",
              "Only used here from 200 rows up"],
        use_when=["Many numeric columns with smooth relationships", "As an ensemble member"],
        avoid_when=["Small data", "You need an interpretable model"],
        refs=[("Rumelhart, Hinton & Williams (1986). Learning representations by back-propagating errors. "
               "Nature 323.", "https://doi.org/10.1038/323533a0"),
              ("scikit-learn user guide: neural network models", SKL + "neural_networks_supervised.html")],
    ),
    dict(
        id="torch_mlp", name="Neural network (PyTorch MLP)", group="neural",
        summary="A multilayer perceptron in PyTorch: like the scikit-learn MLP, but trained on a GPU when there is one.",
        how="Layers of weighted sums with ReLU activations and dropout, trained with AdamW and weight decay, with early "
            "stopping on 10% of the training rows and the best epoch kept. Inputs are clipped at 5 standard deviations "
            "so one extreme value can't throw a prediction far off. Needs PyTorch (`pip install \"automl-studio[torch]\"`); uses an NVIDIA (CUDA) or Apple (MPS) GPU automatically when present.",
        pros=["Fast on a GPU", "Dropout and weight decay are tuned",
              "Plain MLPs with well-tuned regularisation beat specialised architectures and even XGBoost on 40 "
              "datasets in one large study"],
        cons=["Tree models still usually win on medium-sized tables (around 10,000 rows)", "Sensitive to its settings",
              "Needs the PyTorch install"],
        use_when=["You have a GPU and many rows", "Smooth relationships between numeric columns",
                  "As a diverse member of an ensemble of trees"],
        avoid_when=["Small tables (used from 100 rows)", "A CPU-only machine with a short search budget"],
        refs=[("Kadra, Lindauer, Hutter & Grabocka (2021). Well-tuned simple nets excel on tabular datasets. NeurIPS.",
               "https://arxiv.org/abs/2106.11189"),
              ("Grinsztajn, Oyallon & Varoquaux (2022). Why do tree-based models still outperform deep learning on tabular "
               "data? NeurIPS Datasets and Benchmarks.", "https://arxiv.org/abs/2207.08815")],
    ),
    dict(
        id="resnet", name="ResNet (PyTorch)", group="neural",
        summary="An MLP with residual connections and batch normalisation: a strong, simple deep-learning baseline for tables.",
        how="A first layer maps the columns to a hidden width; each residual block adds a small two-layer network's "
            "output to its input (with batch normalisation and dropout), which makes deeper networks train reliably. "
            "Trained like the PyTorch MLP. Needs PyTorch (`pip install \"automl-studio[torch]\"`); uses an NVIDIA (CUDA) or Apple (MPS) GPU automatically when present.",
        pros=["A strong baseline that earlier deep-learning work often left out", "Trains deeper networks stably",
              "Fast on a GPU"],
        cons=["No universally better choice than gradient boosting", "Needs the PyTorch install"],
        use_when=["You want a solid neural network for a table", "With a GPU and many rows"],
        avoid_when=["Small tables", "When boosting already wins and you need a small model"],
        refs=[("Gorishniy, Rubachev, Khrulkov & Babenko (2021). Revisiting deep learning models for tabular data. NeurIPS.",
               "https://arxiv.org/abs/2106.11959"), ("Grinsztajn, Oyallon & Varoquaux (2022). Why do tree-based models still outperform deep learning on tabular "
               "data? NeurIPS Datasets and Benchmarks.", "https://arxiv.org/abs/2207.08815")],
    ),
    dict(
        id="ft_transformer", name="FT-Transformer (PyTorch)", group="neural",
        summary="A Transformer for tables: every column becomes a token, and attention learns how columns interact.",
        how="The feature tokenizer turns each column's value into a vector (the value times a learned vector, plus a "
            "learned bias); a classification token is added, and Transformer layers let every column attend to every "
            "other. The classification token's final state predicts the target. Needs PyTorch (`pip install \"automl-studio[torch]\"`); uses an NVIDIA (CUDA) or Apple (MPS) GPU automatically when present.",
        pros=["Outperformed the other deep-learning architectures on most tasks in its benchmark",
              "Learns interactions between columns"],
        cons=["Attention cost grows with the square of the number of columns: used here for up to 100 columns",
              "Slow on a CPU", "Still no universally better choice than gradient boosting"],
        use_when=["A GPU, enough rows, and columns that interact"],
        avoid_when=["Many columns", "CPU-only machines with short budgets"],
        refs=[("Gorishniy, Rubachev, Khrulkov & Babenko (2021). Revisiting deep learning models for tabular data. NeurIPS.",
               "https://arxiv.org/abs/2106.11959"), ("Vaswani et al. (2017). Attention is all you need. NeurIPS.", "https://arxiv.org/abs/1706.03762")],
    ),
    dict(
        id="lstm", name="LSTM over columns (PyTorch)", group="neural",
        summary="A recurrent network that reads the columns one after another; for comparison, since a table has no order.",
        how="Each column becomes a token (as in the FT-Transformer), and a long short-term memory network reads the "
            "tokens in column order, optionally in both directions; its final state predicts the target. LSTMs are "
            "built for sequences: the order of a table's columns is arbitrary, so this assumes a structure tables "
            "don't have. It is here to compare against, and as groundwork for real sequences (time series). Needs PyTorch (`pip install \"automl-studio[torch]\"`); uses an NVIDIA (CUDA) or Apple (MPS) GPU automatically when present.",
        pros=["Can model dependencies along an ordering of the columns", "Adds diversity to an ensemble"],
        cons=["Column order is arbitrary in a table", "Slow on a CPU", "Used here for up to 100 columns"],
        use_when=["Columns have a natural order (for example measurements over time stored as columns)",
                  "Research and comparison"],
        avoid_when=["Ordinary tables where column order means nothing"],
        refs=[("Hochreiter & Schmidhuber (1997). Long short-term memory. Neural Computation 9(8).",
               "https://doi.org/10.1162/neco.1997.9.8.1735")],
    ),
    dict(
        id="gru", name="GRU over columns (PyTorch)", group="neural",
        summary="A lighter recurrent network than the LSTM, reading the columns in order; also for comparison.",
        how="Like the LSTM family, with gated recurrent units: fewer parameters, and often similar results. The same "
            "caution applies: a table's column order is arbitrary. Needs PyTorch (`pip install \"automl-studio[torch]\"`); uses an NVIDIA (CUDA) or Apple (MPS) GPU automatically when present.",
        pros=["Fewer parameters than an LSTM, so faster", "Adds diversity to an ensemble"],
        cons=["Column order is arbitrary in a table", "Used here for up to 100 columns"],
        use_when=["Columns with a natural order", "Research and comparison"],
        avoid_when=["Ordinary tables where column order means nothing"],
        refs=[("Cho et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine "
               "translation. EMNLP.", "https://arxiv.org/abs/1406.1078")],
    ),
    dict(
        id="cnn1d", name="1-D CNN over columns (PyTorch)", group="neural",
        summary="Convolutions over neighbouring columns, pooled into a prediction; for comparison and ordered columns.",
        how="Each column becomes a token; 1-D convolutions look at each column together with its neighbours, and "
            "average and max pooling summarise the result. Neighbourhood only means something when columns have a "
            "natural order. Needs PyTorch (`pip install \"automl-studio[torch]\"`); uses an NVIDIA (CUDA) or Apple (MPS) GPU automatically when present.",
        pros=["Fast on a GPU", "Finds local patterns along ordered columns (for example a spectrum or a signal)"],
        cons=["Column order is arbitrary in most tables", "Used here for up to 100 columns"],
        use_when=["Columns that form a signal, a spectrum or another ordered measurement", "Research and comparison"],
        avoid_when=["Ordinary tables where column order means nothing"],
        refs=[("LeCun, Bottou, Bengio & Haffner (1998). Gradient-based learning applied to document recognition. "
               "Proceedings of the IEEE 86(11).", "https://doi.org/10.1109/5.726791")],
    ),
    # ------------------------------------------------------------------------------------------- baseline
    dict(
        id="dummy", name="Baseline", group="baseline",
        summary="Ignores the columns: predicts the class frequencies, or the mean for numbers.",
        how="Classification: always the training class frequencies as probabilities. Regression: always the "
            "training mean.",
        pros=["Shows what 'no model' scores", "Instant"],
        cons=["Not a model you would use"],
        use_when=["Checking that the real models learn anything at all"],
        avoid_when=["Anything else"],
        refs=[("scikit-learn user guide: dummy estimators", SKL + "model_evaluation.html")],
    ),
    # ------------------------------------------------------------------------------------------- stackers
    dict(
        id="stack_logreg", name="Stack (logistic)", group="stack", tasks=["classification"], searched=False,
        summary="A logistic regression on the best models' predicted probabilities.",
        how="After the search, up to ten of the best models (the best of each family first) give out-of-fold "
            "probabilities; a "
            "logistic regression learns how to weigh them. It is cross-fitted on the same folds, so its score is "
            "honest, and it only enters the final model if ensemble selection picks it.",
        pros=["Learns which models to trust where", "Cheap"],
        cons=["Adds the size of all its input models"],
        use_when=["Automatic"], avoid_when=["More than 20 classes (skipped)"],
        refs=[("Wolpert (1992). Stacked generalization. Neural Networks 5(2).",
               "https://doi.org/10.1016/S0893-6080(05)80023-1")],
    ),
    dict(
        id="stack_ridge", name="Stack (ridge)", group="stack", tasks=["regression"], searched=False,
        summary="A ridge regression on the best models' predicted numbers.",
        how="The regression counterpart of the logistic stacker: a ridge regression on the out-of-fold "
            "predictions of the best models, cross-fitted on the same folds.",
        pros=["Learns how to weigh the models", "Cheap"], cons=["Adds the size of all its input models"],
        use_when=["Automatic"], avoid_when=[],
        refs=[("Wolpert (1992). Stacked generalization. Neural Networks 5(2).",
               "https://doi.org/10.1016/S0893-6080(05)80023-1")],
    ),
    dict(
        id="stack_lgbm", name="Stack (LightGBM)", group="stack", searched=False,
        summary="LightGBM on the original columns plus the best models' predictions.",
        how="A LightGBM model that sees the columns and the out-of-fold predictions of the best models, so it can "
            "learn where each model is reliable. Cross-fitted on the same folds.",
        pros=["Can correct the base models in specific regions of the data"],
        cons=["Larger model", "Can overfit on small data (ensemble selection then leaves it out)"],
        use_when=["Automatic"], avoid_when=[],
        refs=[("Wolpert (1992). Stacked generalization. Neural Networks 5(2).",
               "https://doi.org/10.1016/S0893-6080(05)80023-1")],
    ),
]

METRICS = [
    dict(id="roc_auc", name="ROC AUC", task="classification", better="higher", range="0.5 (chance) to 1",
         what="How well the model ranks rows: the chance that a random positive row gets a higher score than a "
              "random negative one (one class against the rest for several classes).",
         use="The default for two outcomes. Independent of the decision threshold and of class balance."),
    dict(id="log_loss", name="Log loss", task="classification", better="lower", range="0 upwards",
         what="How much probability the model gave to the true outcome, on a log scale; confident mistakes cost a lot.",
         use="When the probabilities themselves are used (risk scores, expected costs). The default for several classes."),
    dict(id="accuracy", name="Accuracy", task="classification", better="higher", range="0 to 1",
         what="The share of rows predicted correctly.",
         use="Only when classes are roughly balanced and every mistake costs the same."),
    dict(id="balanced_accuracy", name="Balanced accuracy", task="classification", better="higher", range="0 to 1",
         what="The average of the accuracy within each true class.",
         use="Imbalanced classes where each class matters equally."),
    dict(id="f1", name="F1", task="classification", better="higher", range="0 to 1",
         what="Harmonic mean of precision and recall for the positive (second) class.",
         use="Two outcomes where the rare one is what you look for, and true negatives matter little."),
    dict(id="f1_macro", name="F1 (macro)", task="classification", better="higher", range="0 to 1",
         what="F1 computed for each class and averaged.",
         use="Several classes, each as important as the others."),
    dict(id="mcc", name="Matthews correlation", task="classification", better="higher", range="-1 to 1 (0 = chance)",
         what="The correlation between predicted and true labels; uses all four cells of the confusion matrix.",
         use="A single balanced summary for imbalanced two-outcome problems."),
    dict(id="rmse", name="RMSE", task="regression", better="lower", range="0 upwards, in the target's units",
         what="Root mean squared error: the typical size of an error, with large errors counting more.",
         use="The default for numbers. When large errors are especially costly."),
    dict(id="mae", name="MAE", task="regression", better="lower", range="0 upwards, in the target's units",
         what="Mean absolute error: the average size of an error; every unit of error counts the same.",
         use="When typical rows matter more than a few extreme ones, or the target is skewed."),
    dict(id="r2", name="R²", task="regression", better="higher", range="up to 1 (0 = predicting the mean)",
         what="The share of the target's variation the model explains.",
         use="Comparing how much of the variation is captured, across targets with different units."),
]


# ----------------------------------------------------------------------------------------------- build
class _Recorder:
    """Stands in for an Optuna trial and records every hyperparameter a search space asks for."""

    def __init__(self):
        self.params = []

    def suggest_float(self, name, low, high, log=False, step=None):
        self.params.append(dict(name=name.split("_", 1)[1], kind="float", low=low, high=high, log=bool(log)))
        return low

    def suggest_int(self, name, low, high, log=False, step=1):
        self.params.append(dict(name=name.split("_", 1)[1], kind="int", low=low, high=high, log=bool(log)))
        return low

    def suggest_categorical(self, name, choices):
        self.params.append(dict(name=name.split("_", 1)[1], kind="choice",
                                choices=[c if c is None or isinstance(c, (int, float, str, bool)) else str(c)
                                         for c in choices]))
        return choices[0]


def _limits(spec) -> str | None:
    """Plain-language data-size limits from a family's ``applicable`` rule (probed, not parsed)."""
    from automl_v2.spaces import Context
    probe = lambda rows, cols: spec.applicable(Context(n_rows=rows, n_features=cols, n_classes=2,  # noqa: E731
                                                       cat_mask=[False] * cols))
    out = []
    for cap in (2_000, 5_000, 50_000):
        if probe(cap, 10) and not probe(cap + 1, 10):
            out.append(f"up to {cap:,} rows")
    if probe(1_000, 300) and not probe(1_000, 301):
        out.append("up to 300 columns")
    if probe(1_000, 10) and not probe(99, 10):  # a minimum number of rows: 100 or 200
        out.append("from 100 rows" if probe(199, 10) else "from 200 rows")
    if probe(1_000, 100) and not probe(1_000, 101):
        out.append("up to 100 columns")
    if probe(100_000, 50) and not probe(200_000, 50):
        out.append("rows × columns up to 5 million")
    return ", ".join(out) or None


def build() -> dict:
    from automl_v2.spaces import default_registry
    regs = {task: default_registry(task, include_unavailable=True) for task in ("classification", "regression")}
    families = []
    for f in FAMILIES:
        entry = dict(f, refs=[dict(title=t, url=u) for t, u in f["refs"]])
        searched = entry.pop("searched", True)
        tasks = entry.pop("tasks", None) or ([t for t in regs if f["id"] in regs[t]] if searched else list(regs))
        entry["tasks"] = tasks
        entry["search"] = {}
        for task in tasks:
            spec = regs[task].get(f["id"])
            if spec is None:
                if searched:
                    raise ValueError(f"{f['id']} is not in the {task} registry")
                entry["search"][task] = dict(default=True, automatic=True, params=[], limits=None)
                continue
            rec = _Recorder()
            spec.suggest(rec)
            entry["search"][task] = dict(default=bool(spec.default), automatic=False, params=rec.params,
                                         limits=_limits(spec))
        families.append(entry)
    covered = {f["id"] for f in families}
    for task, reg in regs.items():
        missing = set(reg) - covered
        if missing:
            raise ValueError(f"no guide entry for the {task} families {sorted(missing)}")
    return dict(groups=[dict(id=i, name=n, about=a) for i, n, a in GROUPS], families=families, metrics=METRICS)


def _range(p: dict) -> str:
    if p["kind"] == "choice":
        return ", ".join("none" if c is None else str(c) for c in p["choices"])
    fmt = (lambda v: f"{v:g}")
    return f"{fmt(p['low'])} to {fmt(p['high'])}{' (log scale)' if p['log'] else ''}"


def markdown(guide: dict) -> str:
    lines = ["# Model guide", "",
             "Every model family AutoML Studio and `automl_v2` can search: how it works, its strengths and "
             "weaknesses, and when to use it. The same guide is in the app (**Model guide** in the sidebar). "
             "Generated by `python -m automl_studio.model_guide` from `automl_studio/model_guide.py` and the "
             "live search spaces; don't edit by hand.", "",
             "**Default** families are searched unless you choose others; the others are **opt-in** (pick them on "
             "the Plan step, or `models=[...]` in Python). Stackers are built automatically after the search.", ""]
    lines += ["## Contents", ""]
    for g in guide["groups"]:
        fams = [f for f in guide["families"] if f["group"] == g["id"]]
        lines.append(f"- **{g['name']}:** " + ", ".join(f"[{f['name']}](#{f['id'].replace('_', '-')})" for f in fams))
    lines += ["- [Choosing a metric](#choosing-a-metric)", ""]
    for g in guide["groups"]:
        lines += [f"## {g['name']}", "", g["about"], ""]
        for f in (f for f in guide["families"] if f["group"] == g["id"]):
            lines += [f'<a id="{f["id"].replace("_", "-")}"></a>', f"### {f['name']}", "", f"*{f['summary']}*", ""]
            status = []
            for task, s in f["search"].items():
                kind = "automatic" if s["automatic"] else ("default" if s["default"] else "opt-in")
                status.append(f"{task}: {kind}" + (f" ({s['limits']})" if s["limits"] else ""))
            lines += [f"`{f['id']}` · " + "; ".join(status), "", f["how"], ""]
            lines += ["| Strengths | Weaknesses |", "|---|---|"]
            for i in range(max(len(f["pros"]), len(f["cons"]))):
                a = f["pros"][i] if i < len(f["pros"]) else ""
                b = f["cons"][i] if i < len(f["cons"]) else ""
                lines.append(f"| {a} | {b} |")
            lines.append("")
            for title, items in (("Use it when", f["use_when"]), ("Avoid it when", f["avoid_when"])):
                if items:
                    lines += [f"**{title}:**", ""] + [f"- {x}" for x in items] + [""]
            spaces: dict[str, list[str]] = {}  # identical search spaces are listed once
            for task, s in f["search"].items():
                if s["params"]:
                    spaces.setdefault(json.dumps(s["params"]), []).append(task)
            for key, tasks in spaces.items():
                lines += [f"**What the search tunes ({' and '.join(tasks)}):** "
                          + "; ".join(f"`{p['name']}` {_range(p)}" for p in json.loads(key)) + ".", ""]
            refs = [f"[{r['title']}]({r['url']})" if r["url"] else r["title"] for r in f["refs"]]
            lines += ["**References:** " + " · ".join(refs), ""]
    lines += ["## Choosing a metric", "", "| Metric | Task | Better | Range | What it measures | Use it when |",
              "|---|---|---|---|---|---|"]
    for m in guide["metrics"]:
        lines.append(f"| {m['name']} (`{m['id']}`) | {m['task']} | {m['better']} | {m['range']} | {m['what']} | {m['use']} |")
    return "\n".join(lines) + "\n"


def write() -> None:
    guide = build()
    JSON_PATH.write_text(json.dumps(guide, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    MD_PATH.write_text(markdown(guide), encoding="utf-8", newline="\n")
    print(f"wrote {JSON_PATH.relative_to(ROOT)} and {MD_PATH.relative_to(ROOT)}: {len(guide['families'])} families")


if __name__ == "__main__":
    write()
