"""Fit a Random Forest candidate and a Logistic Regression benchmark."""
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
TARGET = "y"
PRE_CALL_EXCLUSIONS = {"duration", "contact", "day", "month", "campaign"}


def make_preprocessor(X: pd.DataFrame, scale_numeric: bool = False) -> ColumnTransformer:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in X.columns if column not in numeric]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def main() -> None:
    cfg = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))["model_building"]
    train = pd.read_csv(ROOT / "data/interim/train_processed.csv")
    train = train.drop(columns=list(PRE_CALL_EXCLUSIONS), errors="ignore")
    y = train.pop(TARGET).astype(str).str.lower()
    X = train

    forest = RandomForestClassifier(
        n_estimators=int(cfg["n_estimators"]),
        max_depth=None if cfg["max_depth"] is None else int(cfg["max_depth"]),
        min_samples_leaf=int(cfg["min_samples_leaf"]),
        max_features=cfg["max_features"],
        class_weight=cfg["class_weight"],
        random_state=int(cfg["random_state"]),
        n_jobs=-1,
    )
    pipeline = Pipeline([
        ("preprocess", make_preprocessor(X)),
        ("classifier", forest),
    ])
    pipeline.fit(X, y)

    logistic = Pipeline([
        ("preprocess", make_preprocessor(X, scale_numeric=True)),
        ("classifier", LogisticRegression(
            solver="liblinear",
            max_iter=int(cfg["logistic_max_iter"]),
            class_weight=cfg["logistic_class_weight"],
            random_state=int(cfg["random_state"]),
        )),
    ])
    logistic.fit(X, y)

    out = ROOT / "models" / "campaign_random_forest.joblib"
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": pipeline,
        "feature_columns": X.columns.tolist(),
        "positive_label": "yes",
        "benchmarks": {"logistic_regression": logistic},
        "excluded_contact_time_fields": sorted(PRE_CALL_EXCLUSIONS),
    }, out)
    print(f"Saved candidate and Logistic Regression benchmark: {out.relative_to(ROOT)}")
    print(f"Pre-call features: {len(X.columns)}; excluded: {', '.join(sorted(PRE_CALL_EXCLUSIONS))}")


if __name__ == "__main__":
    main()
