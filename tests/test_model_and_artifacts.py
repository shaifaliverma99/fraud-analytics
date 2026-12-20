import json
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from app.config import Settings
from app.model_service import ModelService
from conftest import needs_data

S = Settings(); svc = ModelService(S.model_path, S.card_path, S.artifacts_dir)


def test_model_loads_with_expected_features():
    assert len(svc.features) == 29 and svc.features[-1] == "Amount" and svc.booster.num_features() == 29
    assert 0 < svc.thr_medium <= svc.thr_high < 1


def test_scores_are_probabilities_and_monotone_levels():
    X = np.random.default_rng(0).normal(size=(200, 29)); X[:, -1] = np.abs(X[:, -1]) * 50
    raw, prob, lvl, lab = svc.score(svc.frame(X))
    assert ((prob > 0) & (prob < 1)).all() and set(lvl) <= {"Low", "Medium", "High"}
    assert (lab == (prob >= svc.thr_high)).all()
    order = np.argsort(prob); rank = {"Low": 0, "Medium": 1, "High": 2}
    assert all(rank[a] <= rank[b] for a, b in zip(lvl[order][:-1], lvl[order][1:]))   # higher probability never gets a lower level


def test_calibration_is_monotone_in_raw_score():
    r = np.linspace(0.001, 0.999, 500); assert (np.diff(svc.calibrate(r)) > 0).all()


def test_shap_contributions_sum_to_the_model_margin():
    X = np.random.default_rng(1).normal(size=(50, 29)); X[:, -1] = np.abs(X[:, -1]) * 50; df = svc.frame(X)
    C = svc.contributions(df); raw = np.clip(svc.raw_scores(df), 1e-6, 1 - 1e-6)
    assert np.allclose(C.sum(axis=1), np.log(raw / (1 - raw)), atol=1e-3)


def test_out_of_range_input_gets_a_warning():
    assert svc.warnings({"V1": 1e6}) and not svc.warnings({"V1": 0.0})


def test_metrics_artifact_is_internally_consistent():
    m = json.load(open(S.artifacts_dir / "metrics.json")); c = m["confusion"]
    assert c["TP"] + c["FP"] + c["FN"] + c["TN"] == m["n"] and c["TP"] + c["FN"] == m["frauds"]
    assert abs(m["precision"] - c["TP"] / (c["TP"] + c["FP"])) < 1e-9 and abs(m["recall"] - c["TP"] / (c["TP"] + c["FN"])) < 1e-9
    assert abs(m["balanced_accuracy"] - (m["recall"] + m["specificity"]) / 2) < 1e-9
    card = svc.card["test_report"]; assert (c["TP"], c["FP"], c["FN"]) == (card["TP"], card["FP"], card["FN"])


@needs_data
def test_model_reproduces_the_model_card_on_the_test_window(real_rows):
    raw, prob, lvl, lab = svc.score(real_rows[svc.features]); y = real_rows.Class.values; card = svc.card["test_report"]
    assert (int((lab & (y == 1)).sum()), int((lab & (y == 0)).sum())) == (card["TP"], card["FP"])
    assert abs(average_precision_score(y, prob) - card["pr_auc"]) < 0.001
