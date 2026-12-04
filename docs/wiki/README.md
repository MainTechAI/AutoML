# AutoML Studio wiki

Articles about the machine learning behind AutoML Studio. They are also in the app, under **Guide** in the sidebar.

| Article | What it covers |
|---|---|
| [Model families](../models.md) | Every model the search can use: how it works, strengths and weaknesses, when to use it, what the search tunes, and how to choose a metric. Generated from the live search spaces (`python -m automl_studio.model_guide`). |
| [Meta-learning for AutoML](meta-learning.md) | Learning from earlier datasets to choose and tune models faster: warm starts, portfolios, transfer for Bayesian optimisation, learned optimisers, LLMs and tabular foundation models, and what this project measured. |
| [Tabular foundation models](foundation-models.md) | TabPFN, TabICL and related models, paper by paper: how they work, what they were trained on, whether that data overlaps the data they are tested on, and what this project measured, including a check of TabPFN v2 against its own training list. |
| [Rashomon sets](rashomon-sets.md) | The many models that are about as good as the best one: why they exist, how they differ in predictions, explanations and fairness, how to find them, what they mean for AutoML, and how many there are among this project's benchmark systems and inside one automl_v2 search. |

## Editing

- An article's source is `<name>.src.md`. Cite with `[@key]`, or `[@key1; @key2]` for several, using keys from `references.json`.
- `python docs/wiki/build.py` writes `<name>.md`: author-year links and a reference list of the cited works. An unknown key stops the build.
- `tests/test_wiki.py` fails when a built article is out of date.
- `references.json` holds only bibliographic data and links. The papers themselves are not part of the repository.
