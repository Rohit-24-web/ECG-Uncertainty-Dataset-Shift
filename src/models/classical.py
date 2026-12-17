"""Additional classical baselines (Reviewer 4, comment 5).

Same 27 handcrafted features as the SVM, same splits, class_weight='balanced'
where the estimator supports it. Hyperparameters are chosen on the VALIDATION
split only by a small grid; the test set is never used for selection.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

GRIDS: Dict[str, List[Dict]] = {
    "LogReg": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "DecisionTree": [{"max_depth": d, "min_samples_leaf": m} for d in (8, 16, None) for m in (1, 5)],
    "RandomForest": [{"n_estimators": 300, "max_depth": d, "min_samples_leaf": m}
                     for d in (16, None) for m in (1, 3)],
    "MLP": [{"hidden_layer_sizes": h, "alpha": a} for h in ((64,), (128, 64)) for a in (1e-4, 1e-3)],
}


def _make(name: str, params: Dict, seed: int):
    if name == "LogReg":
        est = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed, **params)
    elif name == "DecisionTree":
        est = DecisionTreeClassifier(class_weight="balanced", random_state=seed, **params)
    elif name == "RandomForest":
        est = RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1,
                                     random_state=seed, **params)
    elif name == "MLP":                       # sklearn MLP has no class_weight
        est = MLPClassifier(max_iter=300, early_stopping=True, random_state=seed, **params)
    else:
        raise KeyError(name)
    return Pipeline([("scaler", StandardScaler()), ("clf", est)])


def select_and_fit(name: str, F_tr: np.ndarray, y_tr: np.ndarray, F_va: np.ndarray,
                   y_va: np.ndarray, seed: int = 0) -> Dict:
    """Grid search on validation macro-F1, then refit the winner on training data."""
    trials = []
    for params in GRIDS[name]:
        m = _make(name, params, seed).fit(F_tr, y_tr)
        trials.append((f1_score(y_va, m.predict(F_va), average="macro"), params, m))
    score, params, model = max(trials, key=lambda t: t[0])
    return {"name": name, "model": model, "best_params": params, "val_macro_f1": float(score),
            "grid": [{"params": p, "val_macro_f1": float(s)} for s, p, _ in trials]}
