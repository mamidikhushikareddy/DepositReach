"""Flask API and CSV scoring page for bank campaign prospects."""
from pathlib import Path
import io
import json
import os
import sys
import pandas as pd
import yaml
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MODEL_PATH = ROOT / "models/campaign_random_forest.joblib"
ALL_PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
PARAMS = ALL_PARAMS["evaluation"]
REGISTRATION = ALL_PARAMS.get("model_registration", {})
MODEL_URI = os.getenv(
    "BANK_CAMPAIGN_MODEL_URI",
    f"models:/{REGISTRATION.get('model_name', 'bank-campaign-random-forest')}@{os.getenv('BANK_CAMPAIGN_MODEL_ALIAS', 'champion')}",
)
app = Flask(__name__, static_folder=str(ROOT / "frontend"), static_url_path="/static")
CORS(app)
_bundle = None

def _model_bundle():
    global _bundle
    if _bundle is None:
        import mlflow
        import mlflow.sklearn
        from src.model.mlflow_utils import configure_mlflow

        configure_mlflow(ROOT)
        pipeline = mlflow.sklearn.load_model(MODEL_URI)
        _bundle = {
            "pipeline": pipeline,
            "feature_columns": list(pipeline.feature_names_in_),
            "positive_label": PARAMS.get("positive_label", "yes"),
        }
    return _bundle

def score(frame: pd.DataFrame) -> list[dict]:
    bundle = _model_bundle()
    pipeline = bundle["pipeline"]
    features = bundle["feature_columns"]
    model_input = frame.copy()
    model_input.columns = [str(c).strip().lower() for c in model_input.columns]
    model_input = model_input.drop(columns=["y", "deposit", "duration"], errors="ignore")
    missing = sorted(set(features).difference(model_input.columns))
    if missing:
        raise ValueError(f"CSV is missing required pre-call feature columns: {', '.join(missing)}")
    model_input = model_input.reindex(columns=features)
    classes = list(pipeline.classes_)
    positive = bundle.get("positive_label", "yes")
    if positive not in classes:
        raise ValueError("The saved model does not contain the expected positive class 'yes'.")
    probs = pipeline.predict_proba(model_input)[:, classes.index(positive)]
    high = float(PARAMS["priority_high"])
    medium = float(PARAMS["priority_medium"])
    out = []
    for record, probability in zip(frame.to_dict(orient="records"), probs):
        p = float(probability)
        customer = {key: value for key, value in record.items() if str(key).strip().lower() not in {"y", "deposit", "duration"}}
        out.append({"subscription_probability": round(p, 4), "priority": "High" if p >= high else ("Medium" if p >= medium else "Low"), "customer": customer})
    out.sort(key=lambda item: item["subscription_probability"], reverse=True)
    for rank, item in enumerate(out, start=1):
        item["rank"] = rank
    return out

@app.get("/")
def home():
    return send_from_directory(ROOT / "frontend", "index.html")

@app.get("/health")
def health():
    try:
        _model_bundle()
        return jsonify({"status": "ok", "model": "RandomForestClassifier", "model_uri": MODEL_URI, "dataset": "Kaggle Bank Marketing"}), 200
    except Exception as exc:
        return jsonify({"status": "model_unavailable", "model_uri": MODEL_URI, "error": str(exc)}), 503

@app.get("/model-card")
def model_card():
    path = ROOT / "reports/metrics.json"
    if not path.exists():
        return jsonify({"error": "Evaluation report missing. Run `dvc repro` first."}), 404
    report = json.loads(path.read_text(encoding="utf-8"))
    registration_path = ROOT / "reports/model_registration.json"
    if registration_path.exists():
        report["registration"] = json.loads(registration_path.read_text(encoding="utf-8"))
    return jsonify(report)

@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    customers = payload.get("customers")
    if not isinstance(customers, list) or not customers:
        return jsonify({"error": "Provide a non-empty 'customers' array of objects."}), 400
    if not all(isinstance(row, dict) for row in customers):
        return jsonify({"error": "Each customer must be a JSON object."}), 400
    try:
        results = score(pd.DataFrame(customers))
        cols = {str(column).strip().lower() for column in pd.DataFrame(customers).columns}
        return jsonify({"count": len(results), "labeled_input": bool(cols.intersection({"y", "deposit"})), "results": results})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400 if isinstance(exc, ValueError) else 500

@app.post("/predict-file")
def predict_file():
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename.lower().endswith(".csv"):
        return jsonify({"error": "Upload a CSV file using the 'file' field."}), 400
    try:
        frame = pd.read_csv(io.BytesIO(uploaded.read()), sep=None, engine="python")
        if frame.empty:
            return jsonify({"error": "The uploaded CSV has no rows."}), 400
        results = score(frame)
        cols = {str(column).strip().lower() for column in frame.columns}
        return jsonify({"count": len(results), "labeled_input": bool(cols.intersection({"y", "deposit"})), "results": results})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400 if isinstance(exc, ValueError) else 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
