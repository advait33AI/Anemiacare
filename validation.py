"""Model validation and selection.

Runs a transparent multi-model comparison, full classification metrics for the
chosen model, a probability-calibration check (the reason a Random Forest is
shipped over a higher-scoring single tree), and agreement between the
interpretable clinical rules and the real diagnoses.
"""
from __future__ import annotations

import time
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              ExtraTreesClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (f1_score, accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder

from . import clinical

warnings.filterwarnings("ignore")


class XGBWrapper(BaseEstimator, ClassifierMixin):
    """sklearn-compatible XGBoost that accepts string labels and is clone-safe,
    so it drops into cross_val_score and classification_report like any other model."""
    def __init__(self, n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        from xgboost import XGBClassifier
        self.le_ = LabelEncoder()
        yy = self.le_.fit_transform(y)
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            learning_rate=self.learning_rate, random_state=self.random_state,
            tree_method="hist", eval_metric="mlogloss")
        self.model_.fit(X, yy)
        self.classes_ = self.le_.classes_
        return self

    def predict(self, X):
        return self.le_.inverse_transform(self.model_.predict(X))

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def _candidate_models():
    return {
        "Logistic Regression": make_pipeline(StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
        "K-Nearest Neighbors": make_pipeline(StandardScaler(),
            KNeighborsClassifier(n_neighbors=7)),
        "SVM (RBF)": make_pipeline(StandardScaler(),
            SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42,
            class_weight="balanced"),
        "Extra Trees": ExtraTreesClassifier(n_estimators=300, random_state=42,
            class_weight="balanced"),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "XGBoost": XGBWrapper(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42),
    }


def compare_models(engine, seed: int = 42) -> pd.DataFrame:
    """Cross-validated comparison of candidate classifiers."""
    df, feats = engine.df, engine.features
    X, y = df[feats], df["Diagnosis"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    rows = []
    for name, m in _candidate_models().items():
        t0 = time.time()
        cvs = cross_val_score(m, X, y, cv=cv, scoring="f1_macro")
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        rows.append({"Model": name,
                     "CV macro-F1": round(cvs.mean(), 3),
                     "CV std": round(cvs.std(), 3),
                     "Test accuracy": round(accuracy_score(yte, p), 3),
                     "Test macro-F1": round(f1_score(yte, p, average="macro"), 3),
                     "Time (s)": round(time.time() - t0, 1)})
    out = pd.DataFrame(rows).sort_values("CV macro-F1", ascending=False).reset_index(drop=True)
    return out


def calibration_check(engine, seed: int = 42) -> dict:
    """Why RF over a single tree: RF gives a usable probability spread."""
    df, feats = engine.df, engine.features
    X, y = df[feats], df["Diagnosis"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    dt = DecisionTreeClassifier(random_state=seed, class_weight="balanced").fit(Xtr, ytr)
    rf = RandomForestClassifier(n_estimators=300, random_state=seed,
                                class_weight="balanced").fit(Xtr, ytr)
    xgb = XGBWrapper(random_state=seed).fit(Xtr, ytr)
    out = {}
    for name, m in [("Decision Tree", dt), ("Random Forest", rf), ("XGBoost", xgb)]:
        mp = m.predict_proba(Xte).max(axis=1)
        out[name] = {"mean_max_prob": round(float(mp.mean()), 3),
                     "share_ge_099_pct": round(100 * float((mp >= 0.99).mean()), 0),
                     "distinct_prob_levels": int(len(np.unique(mp.round(2))))}
    return out


def full_validation(engine, seed: int = 42) -> dict:
    """Metrics for the chosen (Random Forest) production model."""
    df, feats = engine.df, engine.features
    X, y = df[feats], df["Diagnosis"]
    classes = sorted(y.unique())
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    model = engine.model  # already trained RF
    p = model.predict(Xte)
    proba = model.predict_proba(Xte)
    rep = classification_report(yte, p, output_dict=True, zero_division=0)
    per_class = {c: round(rep[c]["f1-score"], 3) for c in classes if c in rep}
    try:
        auc = round(roc_auc_score(yte, proba, multi_class="ovr", average="macro",
                                  labels=classes), 3)
    except Exception:
        auc = None
    cv = cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                         scoring="f1_macro")
    return {
        "classes": classes,
        "train_size": len(Xtr), "test_size": len(Xte), "total": len(X),
        "class_distribution": y.value_counts().to_dict(),
        "test_accuracy": round(accuracy_score(yte, p), 3),
        "test_macro_f1": round(f1_score(yte, p, average="macro"), 3),
        "test_weighted_f1": round(f1_score(yte, p, average="weighted"), 3),
        "cv_macro_f1_mean": round(float(cv.mean()), 3),
        "cv_macro_f1_std": round(float(cv.std()), 3),
        "roc_auc_macro_ovr": auc,
        "per_class_f1": per_class,
        "confusion": confusion_matrix(yte, p, labels=classes),
        "report_text": classification_report(yte, p, zero_division=0),
    }


# expected morphology per real diagnosis, for the rule cross-check
_EXPECTED_MORPH = {
    "Iron deficiency anemia": "microcytic",
    "Other microcytic anemia": "microcytic",
    "Macrocytic anemia": "macrocytic",
    "Normocytic hypochromic anemia": "normocytic",
    "Normocytic normochromic anemia": "normocytic",
    "Healthy": "normocytic",
}


def rule_agreement(engine) -> dict:
    """Do interpretable MCV/MCH rules agree with real diagnoses?"""
    df = engine.df
    sub = df[df["Diagnosis"].isin(_EXPECTED_MORPH)].copy()
    sub["rule"] = sub.apply(
        lambda r: clinical.classify_morphology(r["MCV"], r["MCH"])["morphology"], axis=1)
    sub["expected"] = sub["Diagnosis"].map(_EXPECTED_MORPH)
    agree = float((sub["rule"] == sub["expected"]).mean())
    by_diag = (sub.groupby("Diagnosis").apply(
        lambda g: round(100 * (g["rule"] == g["expected"]).mean(), 1))).to_dict()
    return {"overall_pct": round(100 * agree, 1), "by_diagnosis": by_diag,
            "n": len(sub)}
