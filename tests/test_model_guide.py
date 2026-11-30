"""The model guide covers every family the search can use and matches its real search spaces."""
import json

from automl_studio import model_guide
from automl_v2.spaces import default_registry


def test_every_family_has_an_entry_with_the_full_story():
    guide = model_guide.build()
    ids = {f["id"] for f in guide["families"]}
    for task in ("classification", "regression"):
        assert set(default_registry(task)) <= ids, task
    groups = {g["id"] for g in guide["groups"]}
    for f in guide["families"]:
        assert f["group"] in groups, f["id"]
        assert f["summary"] and len(f["how"]) > 80, f["id"]
        assert f["pros"] and f["cons"] and f["use_when"] and f["refs"], f["id"]
        assert f["tasks"] and set(f["search"]) == set(f["tasks"]), f["id"]
    assert {m["id"] for m in guide["metrics"]} == {"roc_auc", "log_loss", "accuracy", "balanced_accuracy", "f1",
                                                   "f1_macro", "mcc", "rmse", "mae", "r2"}


def test_search_spaces_and_limits_are_read_from_the_registries():
    by_id = {f["id"]: f for f in model_guide.build()["families"]}
    lgbm = by_id["lightgbm"]["search"]["classification"]
    assert lgbm["default"] and not lgbm["automatic"]
    lr = next(p for p in lgbm["params"] if p["name"] == "learning_rate")
    assert (lr["low"], lr["high"], lr["log"]) == (5e-3, 0.3, True)
    assert by_id["svm"]["search"]["regression"]["limits"] == "up to 5,000 rows"
    assert by_id["gaussian_process"]["search"]["classification"]["limits"] == "up to 2,000 rows"
    assert by_id["qda"]["search"]["classification"]["limits"] == "up to 300 columns"
    assert by_id["mlp"]["search"]["classification"]["limits"] == "from 200 rows"
    assert not by_id["lasso"]["search"]["regression"]["default"]
    assert by_id["logreg"]["tasks"] == ["classification"] and by_id["lasso"]["tasks"] == ["regression"]
    assert by_id["stack_lgbm"]["search"]["regression"]["automatic"]


def test_generated_files_are_up_to_date():
    guide = model_guide.build()
    committed = json.loads(model_guide.JSON_PATH.read_text(encoding="utf-8"))
    assert committed == json.loads(json.dumps(guide)), "run: python -m automl_studio.model_guide"
    assert model_guide.MD_PATH.read_text(encoding="utf-8").replace("\r\n", "\n") == model_guide.markdown(guide)
