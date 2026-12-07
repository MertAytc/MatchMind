"""Perceptron Pipeline with an explicit, tunable eta0 step size."""
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Perceptron
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_perceptron_eta0(
    numeric_cols,
    categorical_cols,
    eta0,
    random_state=42,
    alpha=0.0001,
    penalty=None,
):
    if eta0 <= 0:
        raise ValueError("eta0 must be positive")
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ],
        remainder="drop",
    )
    model = Perceptron(
        max_iter=1000,
        tol=1e-3,
        random_state=random_state,
        class_weight=None,
        n_jobs=1,
        alpha=alpha,
        penalty=penalty,
        eta0=float(eta0),
    )
    return Pipeline([("preprocess", prep), ("model", model)])
