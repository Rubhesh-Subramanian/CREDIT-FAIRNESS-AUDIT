"""Train a credit model, measure fairness by group, find proxies, and compare mitigations."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import EqualizedOdds, ExponentiatedGradient
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import TARGET, features

FOUR_FIFTHS = 0.8  # selection-rate ratio below this is a common red flag for adverse impact


def build_model(X: pd.DataFrame) -> Pipeline:
    cat = X.select_dtypes(exclude="number").columns.tolist()
    num = X.select_dtypes(include="number").columns.tolist()
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])


@dataclass
class GroupReport:
    attribute: str
    by_group: pd.DataFrame
    dp_difference: float
    dp_ratio: float
    eo_difference: float

    @property
    def fails_four_fifths(self) -> bool:
        return self.dp_ratio < FOUR_FIFTHS


@dataclass
class AuditResult:
    accuracy: float
    auc: float
    groups: dict[str, GroupReport]
    proxies: pd.DataFrame
    mitigation: pd.DataFrame = field(default_factory=pd.DataFrame)
    n_test: int = 0


def group_report(attribute: str, y: np.ndarray, pred: np.ndarray, sensitive: pd.Series) -> GroupReport:
    mf = MetricFrame(
        metrics={"approval_rate": selection_rate, "true_positive_rate": true_positive_rate,
                 "false_positive_rate": false_positive_rate, "accuracy": accuracy_score,
                 "count": lambda yt, yp: len(yt)},
        y_true=y, y_pred=pred, sensitive_features=sensitive)
    return GroupReport(
        attribute=attribute,
        by_group=mf.by_group.round(3),
        dp_difference=round(float(demographic_parity_difference(y, pred, sensitive_features=sensitive)), 3),
        dp_ratio=round(float(demographic_parity_ratio(y, pred, sensitive_features=sensitive)), 3),
        eo_difference=round(float(equalized_odds_difference(y, pred, sensitive_features=sensitive)), 3),
    )


def find_proxies(X: pd.DataFrame, sensitive: pd.Series, top: int = 5) -> pd.DataFrame:
    """Which model inputs carry information about a sensitive attribute? Removing the attribute
    itself is not enough if, say, years at address effectively encodes age."""
    Xe = pd.get_dummies(X, drop_first=False).astype(float)
    mi = mutual_info_classif(Xe, sensitive, random_state=0)
    return (pd.DataFrame({"feature": Xe.columns, "mutual_information": mi.round(4)})
            .sort_values("mutual_information", ascending=False).head(top).reset_index(drop=True))


def run_audit(df: pd.DataFrame, mitigate_on: str = "age_group", seed: int = 0) -> AuditResult:
    train, test = train_test_split(df, test_size=0.3, random_state=seed, stratify=df[TARGET])
    X_train, X_test = features(train), features(test)
    y_train, y_test = train[TARGET].to_numpy(), test[TARGET].to_numpy()

    model = build_model(X_train).fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    groups = {a: group_report(a, y_test, pred, test[a]) for a in ["sex", "age_group"]}
    result = AuditResult(
        accuracy=round(accuracy_score(y_test, pred), 3), auc=round(roc_auc_score(y_test, proba), 3),
        groups=groups, proxies=find_proxies(X_train, train[mitigate_on]), n_test=len(test))
    result.mitigation = compare_mitigations(model, X_train, y_train, X_test, y_test,
                                            train[mitigate_on], test[mitigate_on], pred, seed)
    return result


def compare_mitigations(model, X_train, y_train, X_test, y_test, s_train, s_test, base_pred, seed) -> pd.DataFrame:
    rows = [("baseline", base_pred)]

    # Post-processing: group-specific thresholds on the existing model (needs the attribute at decision time)
    to = ThresholdOptimizer(estimator=model, constraints="equalized_odds", prefit=True,
                            predict_method="predict_proba")
    to.fit(X_train, y_train, sensitive_features=s_train)
    rows.append(("threshold_optimizer", to.predict(X_test, sensitive_features=s_test, random_state=seed)))

    # In-processing: retrain under a fairness constraint (attribute only needed during training)
    # The reduction re-weights samples, so it gets a plain estimator on the already-fitted preprocessing
    pre = model.named_steps["pre"]
    eg = ExponentiatedGradient(LogisticRegression(max_iter=2000), constraints=EqualizedOdds(), eps=0.02, max_iter=50)
    eg.fit(pre.transform(X_train), y_train, sensitive_features=s_train)
    rows.append(("exponentiated_gradient", eg.predict(pre.transform(X_test), random_state=seed)))

    out = []
    for name, p in rows:
        p = np.asarray(p).astype(int)
        out.append({
            "method": name,
            "accuracy": round(accuracy_score(y_test, p), 3),
            "approval_rate": round(float(p.mean()), 3),
            "dp_ratio": round(float(demographic_parity_ratio(y_test, p, sensitive_features=s_test)), 3),
            "eo_difference": round(float(equalized_odds_difference(y_test, p, sensitive_features=s_test)), 3),
        })
    return pd.DataFrame(out)
