import numpy as np
import pandas as pd
import pytest

from fairness_audit.audit import group_report, run_audit
from fairness_audit.data import DROP_FROM_FEATURES, features, make_synthetic
from fairness_audit.model_card import render


@pytest.fixture(scope="module")
def biased_result():
    return run_audit(make_synthetic(n=3000, bias=1.5, seed=0))


def test_sensitive_attributes_are_not_model_inputs():
    X = features(make_synthetic(n=100))
    assert not set(DROP_FROM_FEATURES) & set(X.columns)


def test_group_report_maths():
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    pred = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    s = pd.Series(["a"] * 4 + ["b"] * 4)
    r = group_report("g", y, pred, s)
    assert r.by_group.loc["a", "approval_rate"] == 0.75
    assert r.by_group.loc["b", "approval_rate"] == 0.25
    assert r.dp_ratio == round(0.25 / 0.75, 3) and r.fails_four_fifths


def test_audit_detects_age_bias_learned_from_labels(biased_result):
    age = biased_result.groups["age_group"]
    rates = age.by_group["approval_rate"]
    assert rates["under_25"] < rates["25_plus"]
    assert age.dp_difference > 0.1


def test_proxy_check_finds_years_at_address(biased_result):
    assert biased_result.proxies.iloc[0]["feature"] == "years_at_address"


def test_mitigation_reduces_disparity(biased_result):
    m = biased_result.mitigation.set_index("method")
    assert m.loc["threshold_optimizer", "eo_difference"] < m.loc["baseline", "eo_difference"]
    assert m.loc["exponentiated_gradient", "eo_difference"] < m.loc["baseline", "eo_difference"]


def test_unbiased_data_shows_smaller_gap():
    fair = run_audit(make_synthetic(n=3000, bias=0.0, seed=1)).groups["age_group"]
    biased = run_audit(make_synthetic(n=3000, bias=1.5, seed=1)).groups["age_group"]
    assert fair.dp_difference < biased.dp_difference


def test_model_card_contains_required_sections(biased_result):
    card = render(biased_result, "synthetic")
    for section in ["## Intended use", "## Fairness by group", "## Proxy check", "## Mitigation trade-offs",
                    "## Context and limitations", "Equality Act 2010", "Not for real lending decisions"]:
        assert section in card
