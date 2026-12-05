"""Register a candidate and promote only when validation beats both baselines."""
from pathlib import Path
import json
import os

import mlflow
import yaml
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    cfg = params["model_registration"]
    metrics = json.loads((ROOT / "reports/metrics.json").read_text(encoding="utf-8"))
    run_info = json.loads((ROOT / "reports/model_run.json").read_text(encoding="utf-8"))

    mlflow.set_tracking_uri(run_info["tracking_uri"])
    mlflow.set_registry_uri(os.getenv("MLFLOW_REGISTRY_URI", "").strip() or run_info["tracking_uri"])
    client = MlflowClient()

    registered = mlflow.register_model(run_info["model_uri"], cfg["model_name"])
    version = str(registered.version)
    client.set_registered_model_alias(cfg["model_name"], "candidate", version)

    validation_comparison = metrics["validation_model_comparison"]
    top_ten = validation_comparison["random_forest"]["capacity_metrics"]["top_10_percent"]
    logistic_lift = validation_comparison["logistic_regression"]["capacity_metrics"]["top_10_percent"]["lift_vs_random"]
    minimum_lift = float(cfg["minimum_top_10_percent_lift"])
    forest_lift = float(top_ten["lift_vs_random"])
    promoted = forest_lift >= minimum_lift and forest_lift > logistic_lift
    client.set_model_version_tag(cfg["model_name"], version, "promotion_status", "promoted" if promoted else "candidate_only")
    client.set_model_version_tag(cfg["model_name"], version, "validation_top_10_percent_lift", f"{forest_lift:.4f}")
    client.set_model_version_tag(cfg["model_name"], version, "logistic_regression_top_10_percent_lift", f"{float(logistic_lift):.4f}")
    if promoted:
        client.set_registered_model_alias(cfg["model_name"], "champion", version)

    result = {
        "model_name": cfg["model_name"],
        "version": version,
        "candidate_alias": "candidate",
        "champion_alias": "champion" if promoted else None,
        "promotion_status": "promoted" if promoted else "candidate_only",
        "promotion_rule": f"validation top-10% lift >= {minimum_lift:.3f} and exceeds Logistic Regression",
        "observed_top_10_percent_lift": forest_lift,
        "logistic_regression_top_10_percent_lift": float(logistic_lift),
        "tracking_uri": run_info["tracking_uri"],
    }
    out = ROOT / "reports/model_registration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
