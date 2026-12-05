<div align="center">

# Bank Campaign Insights

### Prioritize bank marketing prospects with machine learning

A model-selection and campaign-planning workflow for testing whether customer-profile ranking can make better use of limited calling capacity.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/Model-Random_Forest-F7931E?logo=scikitlearn&logoColor=white)
![Pipeline](https://img.shields.io/badge/Pipeline-DVC-945DD6)
![API](https://img.shields.io/badge/API-Flask-000000?logo=flask&logoColor=white)

</div>

## Overview

### The challenge

Campaign teams cannot call every eligible client. A useful model must do more than produce a probability: it must show whether a fixed-size, model-ranked call list reaches more subscribers than a random list, and whether the more complex model is better than a simpler benchmark.

### The workflow

This project downloads the Kaggle Bank Marketing dataset, excludes fields unavailable before a new call, and creates stratified train, validation, and test splits. Because this dataset's two target classes are relatively balanced, it avoids unnecessary class weighting. It compares a Random Forest with Logistic Regression, selects and promotes the Random Forest only if it beats the simpler benchmark and random selection on validation top-decile lift, then reports final outcomes on the untouched test split. The Flask dashboard lets a campaign planner choose call capacity, review the ranked list, and export the selected list.

### How impact is measured

The final test report compares actual subscribers in each top-ranked capacity slice with the expected number from random selection. It reports lift and subscriber capture alongside ROC-AUC, average precision, and Brier score. Validation is used for model selection and registry promotion; the test split is reserved for final reporting. These are retrospective outcomes, not proof that a real campaign caused more subscriptions. A controlled test on current, eligible prospects is needed to measure campaign impact.

The score is decision support for campaign planning. It does not determine product eligibility or make financial decisions.

## Dataset

This project uses Kaggle's [Bank Marketing Dataset](https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset). It contains direct marketing campaign records from a Portuguese bank. The Kaggle CSV labels subscription as `deposit` (`yes` or `no`). During ingestion, the project renames it to the internal target column `y` used by the rest of the pipeline.

The dataset is fetched automatically by the ingestion stage and is not committed to this repository. The loader detects the semicolon-delimited Kaggle source as well as comma-, tab-, and pipe-delimited CSV files. On the first `dvc repro`, KaggleHub downloads the public dataset into `data/download/bank-marketing/` and selects the CSV containing either Kaggle's `deposit` target or the standard `y` target. The selected file is stored at `data/source/bank-full.csv` for the pipeline.

The records describe completed historical campaign contacts. The model is a portfolio baseline for ranking future follow-up audiences with similar customer and prior-campaign profiles. The dataset does not represent all bank customers or an experimental outreach sample, so its results may not generalize to uncontacted populations.

Public datasets can generally be downloaded without credentials. If Kaggle requires account consent, sign in to Kaggle, accept the dataset terms, and authenticate KaggleHub once:

```bash
python -c "import kagglehub; kagglehub.login()"
```

You can also set `KAGGLE_API_TOKEN` in your shell. Keep tokens out of source control. Kaggle's [API documentation](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md) describes authentication options.

To force a fresh download, set `data_ingestion.refresh_dataset: true` in `params.yaml` and run `dvc repro`. Set it back to `false` after the refresh.

## Quick start

### 1. Set up Python and dependencies

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS/Linux
source .venv/bin/activate
```

Install the project requirements, including KaggleHub:

```bash
pip install -r requirements.txt
```

### 2. Run the ML pipeline

Run from the project root:

```bash
python -m pip install --force-reinstall "SQLAlchemy<2.1"
python -c "import sqlalchemy; print(sqlalchemy.__version__)"
dvc repro
```

On its first run, the ingestion stage downloads the Kaggle dataset automatically. If the CSV is already present at `data/source/bank-full.csv`, the project uses that local copy.

DVC runs the following stages:

1. Load the Kaggle CSV and create stratified train/validation/test splits (70%/15%/15%).
2. Validate the target and prepare the tabular data.
3. Train a Random Forest candidate and Logistic Regression benchmark with consistent preprocessing; do not add class weights to this near-balanced target by default.
4. Compare models on validation ranking performance, log test metrics and model artifacts to MLflow.
5. Register the Random Forest candidate; promote it to `champion` only if validation top-10% lift beats both random selection and Logistic Regression.

Generated evaluation and registration reports are written under `reports/`, including `business_impact.md` with measured validation comparisons and final test capacity outcomes. MLflow uses a local SQLite database (`mlflow.db`) by default so the local Model Registry is available. The trained `.joblib` bundle remains in `models/` as a reproducible local artifact; the Flask app loads the registered champion model. If the Random Forest fails the predeclared validation gate, it remains a candidate and the API reports that no champion is available.

To review runs locally, start the MLflow UI in a second terminal:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Open <http://127.0.0.1:5001> for MLflow's UI.

For shared tracking, configure the repository's DagsHub MLflow URL before `dvc repro` (replace the placeholders with your account and repository):

```powershell
$env:MLFLOW_TRACKING_URI = "https://dagshub.com/<username>/<repository>.mlflow"
$env:MLFLOW_REGISTRY_URI = $env:MLFLOW_TRACKING_URI
$env:MLFLOW_TRACKING_USERNAME = "<username>"
$env:MLFLOW_TRACKING_PASSWORD = "<DagsHub access token>"
dvc repro
```

Keep tokens out of source control. The default local SQLite setup requires no DagsHub account.

Individual stages can also be run directly:

```bash
python src/data/data_ingestion.py
python src/data/data_preprocessing.py
python src/model/model_building.py
python src/model/model_evaluation.py
python src/model/model_registration.py
```

## Score campaign prospects

Start the Flask app after training the model:

```bash
python flask_app/app.py
```

Open <http://127.0.0.1:5000> and upload an **unlabeled follow-up audience CSV** containing the customer profile and prior-campaign fields used by the model. Set the available call slots; the dashboard ranks prospects, summarizes the selected list, and exports the selected rows as a CSV. A file containing `y` or `deposit` is flagged as historical labeled data, since it may include records used during training.

The **Held-out model evaluation** panel shows untouched test-split average precision and ROC-AUC, actual subscribers reached in the top 10% of the test ranking, and lift versus random selection. The API endpoint `GET /model-card` serves evaluation and registry information. `GET /health` checks whether the registered champion is available. Use `python scripts/model_registry_status.py` to inspect the latest promotion decision.

The API also supports JSON scoring at `POST /predict`:

```json
{
  "customers": [
    {
      "age": 36,
      "job": "technician",
      "marital": "single",
      "education": "tertiary",
      "default": "no",
      "balance": 1200,
      "housing": "yes",
      "loan": "no",
      "pdays": -1,
      "previous": 0,
      "poutcome": "unknown"
    }
  ]
}
```

The response contains the ranked results, for example:

```json
{
  "count": 1,
  "results": [
    {
      "rank": 1,
      "subscription_probability": 0.31,
      "priority": "High",
      "customer": {"age": 36, "job": "technician"}
    }
  ]
}
```

Other endpoints:

- `POST /predict-file` — score an uploaded CSV using multipart form data with the key `file`.
- `GET /model-card` — retrieve held-out performance and call-capacity evaluation results.
- `GET /health` — check whether the trained model is available.

## Modeling approach

- **Estimator:** scikit-learn `RandomForestClassifier`; class weighting is disabled because the downloaded dataset target is not strongly imbalanced.
- **Preprocessing:** median imputation for numeric columns, most-frequent imputation and one-hot encoding for categorical columns.
- **Model comparison:** Random Forest candidate versus Logistic Regression on the same validation and test data; a random-selection expectation is reported at each capacity.
- **Evaluation:** ROC-AUC, average precision, Brier score, threshold metrics, confusion matrix, and top-5%/10%/20% lift, subscriber capture, and call counts. Validation selects/promotes; test is reserved for final reporting.
- **Priority bands:** configurable probability thresholds in `params.yaml`.
- **Experiment tracking and registry:** MLflow logs parameters, metrics, artifacts, and the fitted pipeline. The registered model gets a `candidate` alias; a version becomes `champion` only after passing the top-decile lift gate. DagsHub hosting is optional.

The fields `duration`, `contact`, `day`, `month`, and `campaign` are excluded from model training. Call duration is only known after contact; contact channel, date, and current-campaign contact count describe the completed campaign record and are unavailable at the intended pre-call ranking point. The model uses customer-profile attributes and prior-campaign history.

## Limitations and responsible use

The Kaggle data represents historical campaigns and does not include a year field for a clean chronological split. The stratified validation/test split makes a reproducible comparison but does not demonstrate future-period performance. If you upload the full labeled Kaggle CSV to the scoring page, some rows may have been used for training; the page warns about this and such scores must not be presented as prospective campaign results.

The sum of scores in a selected call list is a probability-based estimate, not a guaranteed number of subscribers; calibration should be checked before using it as an operational forecast. The test-set lift is retrospective association, not causal impact. Select thresholds according to campaign capacity, run a controlled campaign test, and review errors across relevant customer groups before using scores to allocate attention.

## Repository structure

```text
src/data/       Data ingestion and validation
src/model/      Random Forest training, evaluation, MLflow tracking and registration
flask_app/      Prediction API and CSV upload route
frontend/       Campaign scoring dashboard
notebooks/      Model evaluation and business experiment guide
data/           Local dataset and pipeline intermediates
models/         Trained model bundle
reports/        Business impact summary, held-out metrics, confusion matrix and registry status
```

## Technology stack

Python · pandas · scikit-learn · DVC · MLflow · Flask · HTML · CSS · JavaScript
