"""Compare ranking approaches on held-out data and log the MLflow run."""
from pathlib import Path
import json
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.model.mlflow_utils import configure_mlflow
PRE_CALL_EXCLUDED_FIELDS = ["campaign", "contact", "day", "duration", "month"]
CAPACITY_FRACTIONS = (0.05, 0.10, 0.20)


def capacity_metrics(actual: pd.Series, probabilities: np.ndarray) -> dict:
    order = np.argsort(-probabilities)
    positive_rate = float(actual.mean())
    results = {}
    for fraction in CAPACITY_FRACTIONS:
        count = max(1, int(np.ceil(len(actual) * fraction)))
        selected_actual = actual.iloc[order[:count]]
        precision = float(selected_actual.mean())
        results[f"top_{int(fraction * 100)}_percent"] = {
            "call_count": count,
            "actual_subscribers_reached": int(selected_actual.sum()),
            "precision": precision,
            "random_baseline_expected_subscribers": float(count * positive_rate),
            "lift_vs_random": float(precision / positive_rate) if positive_rate else 0.0,
            "subscriber_capture_rate": float(selected_actual.sum() / actual.sum()) if actual.sum() else 0.0,
            "sum_of_predicted_probabilities": float(probabilities[order[:count]].sum()),
        }
    return results


def model_metrics(actual: pd.Series, probabilities: np.ndarray) -> dict:
    return {
        "roc_auc": float(roc_auc_score(actual, probabilities)),
        "average_precision": float(average_precision_score(actual, probabilities)),
        "brier_score": float(brier_score_loss(actual, probabilities)),
        "capacity_metrics": capacity_metrics(actual, probabilities),
    }


def positive_average_precision(estimator, features: pd.DataFrame, labels: pd.Series) -> float:
    classes = list(estimator.classes_)
    positive = "yes"
    if positive not in classes:
        raise ValueError(f"Positive class {positive!r} missing from fitted model: {classes}")
    actual = (pd.Series(labels).astype(str).str.lower() == positive).astype(int)
    probabilities = estimator.predict_proba(features)[:, classes.index(positive)]
    return float(average_precision_score(actual, probabilities))


def compare_models(frame: pd.DataFrame, estimators: dict, features: list[str], positive: str) -> tuple[pd.Series, dict, dict]:
    y = frame["y"].astype(str).str.lower()
    actual = (y == positive).astype(int)
    X = frame.reindex(columns=features)
    comparison = {}
    probability_by_model = {}
    for name, estimator in estimators.items():
        estimator_classes = list(estimator.classes_)
        if positive not in estimator_classes:
            raise ValueError(f"Positive class {positive!r} missing from {name}: {estimator_classes}")
        probs = estimator.predict_proba(X)[:, estimator_classes.index(positive)]
        probability_by_model[name] = probs
        comparison[name] = model_metrics(actual, probs)
    return actual, comparison, probability_by_model


def main() -> None:
    cfg = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))["evaluation"]
    bundle = joblib.load(ROOT / "models/campaign_random_forest.joblib")
    pipeline, features = bundle["pipeline"], bundle["feature_columns"]
    validation = pd.read_csv(ROOT / "data/interim/validation_processed.csv")
    test = pd.read_csv(ROOT / "data/interim/test_processed.csv")
    positive = str(cfg["positive_label"]).strip().lower()
    estimators = {"random_forest": pipeline, **bundle.get("benchmarks", {})}
    validation_actual, validation_comparison, validation_probabilities = compare_models(validation, estimators, features, positive)
    actual, model_comparison, probability_by_model = compare_models(test, estimators, features, positive)
    probabilities = probability_by_model["random_forest"]
    validation_X = validation.reindex(columns=features)
    importance = permutation_importance(
        pipeline,
        validation_X,
        validation["y"].astype(str).str.lower(),
        scoring=positive_average_precision,
        n_repeats=3,
        random_state=42,
        n_jobs=1,
    )
    feature_importance = [
        {"feature": features[index], "mean_average_precision_drop": float(importance.importances_mean[index]),
         "std_average_precision_drop": float(importance.importances_std[index])}
        for index in np.argsort(importance.importances_mean)[::-1]
    ]
    threshold = float(cfg["priority_high"])
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "rows": int(len(actual)),
        "positive_rate": float(actual.mean()),
        **model_comparison["random_forest"],
        "decision_threshold": threshold,
        "precision_at_threshold": float(precision_score(actual, predictions, zero_division=0)),
        "recall_at_threshold": float(recall_score(actual, predictions, zero_division=0)),
        "f1_at_threshold": float(f1_score(actual, predictions, zero_division=0)),
        "classification_report_at_threshold": classification_report(actual, predictions, output_dict=True, zero_division=0),
        "features": features,
        "excluded_pre_call_fields": PRE_CALL_EXCLUDED_FIELDS,
        "validation_rows": int(len(validation)),
        "validation_positive_rate": float(validation_actual.mean()),
        "validation_model_comparison": validation_comparison,
        "test_model_comparison": model_comparison,
        "validation_permutation_importance": feature_importance,
    }

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    cm = confusion_matrix(actual, predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set(title=f"Held-out confusion matrix (threshold={threshold:.2f})", xlabel="Predicted", ylabel="Actual", xticks=[0, 1], yticks=[0, 1], xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
    for (row, col), value in np.ndenumerate(cm):
        ax.text(col, row, str(value), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(reports / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    top_ten = metrics["capacity_metrics"]["top_10_percent"]
    outcome_lines = [
        "# Campaign capacity evaluation",
        "",
        "## Business challenge",
        "Campaign teams have fewer calling slots than prospects. This evaluation tests whether pre-call customer and prior-campaign history can improve the number of historical subscribers reached within a fixed call budget.",
        "",
        "## Model selection on validation data",
        "",
        *[
            "| Model | Average precision | ROC-AUC | Brier score | Top-10% lift |",
            "|---|---:|---:|---:|---:|",
            *[
                f"| {name.replace('_', ' ').title()} | {result['average_precision']:.3f} | {result['roc_auc']:.3f} | "
                f"{result['brier_score']:.3f} | {result['capacity_metrics']['top_10_percent']['lift_vs_random']:.2f}x |"
                for name, result in validation_comparison.items()
            ],
        ],
        "",
        "Model selection and promotion use validation results. Final performance below is reported from the separate test split.",
        "",
        "## Global model signals",
        "",
        "Permutation importance measures how much validation average precision changes when one feature is shuffled. It describes model reliance in this sample; it is not causal evidence.",
        "",
        "| Feature | Average precision decrease when shuffled |",
        "|---|---:|",
        *[
            f"| {item['feature']} | {item['mean_average_precision_drop']:.4f} |"
            for item in feature_importance[:10]
        ],
        "",
        "## Final Random Forest test outcomes",
        "",
        f"- Test records: {metrics['rows']:,}",
        f"- Actual subscriber rate: {metrics['positive_rate']:.1%}",
        f"- At 10% capacity: {top_ten['actual_subscribers_reached']:,} actual subscribers reached in {top_ten['call_count']:,} calls.",
        f"- Random selection would reach about {top_ten['random_baseline_expected_subscribers']:.1f} subscribers on average; measured test-set lift is {top_ten['lift_vs_random']:.2f}x.",
        "",
        "| Call capacity | Calls in ranked slice | Subscribers reached | Random baseline expected | Lift vs random | Share of all subscribers reached |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for label, values in metrics["capacity_metrics"].items():
        pct = label.removeprefix("top_").removesuffix("_percent")
        outcome_lines.append(
            f"| Top {pct}% | {values['call_count']:,} | {values['actual_subscribers_reached']:,} | "
            f"{values['random_baseline_expected_subscribers']:.1f} | {values['lift_vs_random']:.2f}x | "
            f"{values['subscriber_capture_rate']:.1%} |"
        )
    outcome_lines.extend([
        "",
        "## Interpretation and limits",
        "",
        "The source records completed historical contacts, not a randomized sample of every eligible bank customer. Current-contact fields (`contact`, `day`, `month`, `campaign`) and post-contact call duration are excluded from the pre-call feature set. A stratified random holdout measures internal ranking performance; it does not prove future-period performance or causal campaign impact. The source data has no campaign cost, margin, or revenue, so this report makes no financial ROI claim. Validate on a later period and run a controlled test with current eligible prospects before operational use.",
        "",
    ])
    (reports / "business_impact.md").write_text("\n".join(outcome_lines), encoding="utf-8")

    try:
        import mlflow
        import mlflow.sklearn
        tracking_uri = configure_mlflow(ROOT)
        mlflow.set_experiment("bank-campaign-insights")
        with mlflow.start_run(run_name="bank-campaign-benchmark"):
            model_params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))["model_building"]
            mlflow.log_params({key: ("none" if value is None else value) for key, value in model_params.items()})
            mlflow.log_param("priority_high_threshold", threshold)
            mlflow.log_param("excluded_pre_call_fields", ",".join(PRE_CALL_EXCLUDED_FIELDS))
            for split_name, comparison in (("validation", validation_comparison), ("test", model_comparison)):
                for name, result in comparison.items():
                    mlflow.log_metrics({f"{split_name}_{name}_{key}": result[key] for key in ("roc_auc", "average_precision", "brier_score")})
                    for capacity, values in result["capacity_metrics"].items():
                        mlflow.log_metrics({f"{split_name}_{name}_{capacity}_{key}": value for key, value in values.items() if isinstance(value, (int, float))})
            mlflow.log_metric("positive_rate", metrics["positive_rate"])
            mlflow.log_metric("precision_at_threshold", metrics["precision_at_threshold"])
            mlflow.log_metric("recall_at_threshold", metrics["recall_at_threshold"])
            mlflow.log_artifact(str(reports / "confusion_matrix.png"))
            mlflow.log_artifact(str(reports / "business_impact.md"))
            mlflow.sklearn.log_model(pipeline, artifact_path="model")
            if "logistic_regression" in bundle.get("benchmarks", {}):
                mlflow.sklearn.log_model(bundle["benchmarks"]["logistic_regression"], artifact_path="benchmarks/logistic_regression")
            run = mlflow.active_run()
            run_info = {
                "tracking_uri": tracking_uri,
                "run_id": run.info.run_id,
                "model_uri": f"runs:/{run.info.run_id}/model",
            }
            (reports / "model_run.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    except ImportError as exc:
        raise RuntimeError("MLflow is required for model registration. Install project requirements before running this stage.") from exc

    print(json.dumps({key: metrics[key] for key in ("rows", "positive_rate", "validation_model_comparison", "test_model_comparison", "capacity_metrics")}, indent=2))


if __name__ == "__main__":
    main()
