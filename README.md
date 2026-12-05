<div align="center">

# 📞 DepositReach

### *Make every campaign call count.*

**DepositReach** helps bank campaign teams rank prospects for term-deposit outreach when calling capacity is limited. It combines a reproducible machine-learning workflow, model comparison and registration, and a dashboard for creating ranked call lists.

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Model-Random%20Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Pipeline-DVC-945DD6?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Tracking%20%26%20Registry-MLflow-0194E2?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Scoring%20API-Flask-000000?style=for-the-badge&logo=flask&logoColor=white" />
  <img src="https://img.shields.io/badge/Data-Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" />
</p>

**Business goal:** use a fixed call budget to reach more likely term-deposit subscribers.

</div>

---

## ✨ What DepositReach does

Campaign teams cannot call every prospect. DepositReach estimates subscription likelihood from customer profile and prior-campaign history, then ranks an audience against the team's available call slots. It also measures whether that ranking reached more historical subscribers than random selection on held-out data.

The project is a campaign-planning decision-support tool. It does not decide customer eligibility or automate financial decisions.

## 🚀 Key features

### 📥 Dynamic Kaggle data ingestion
Downloads the Bank Marketing dataset during the DVC pipeline, detects its target column and delimiter, and creates reproducible stratified train, validation, and test splits. The dataset itself is not included in the repository.

### 🔁 Reproducible DVC workflow
Runs ingestion, validation and preprocessing, model training, evaluation, and registration as tracked pipeline stages.

### ⚖️ Model comparison and promotion gate
Compares a Random Forest candidate with Logistic Regression. MLflow records experiments and model versions. A candidate receives the `champion` alias only when its validation top-10% lift meets the configured threshold and exceeds Logistic Regression.

### 🎯 Capacity-based call-list dashboard
Upload a CSV of prospects, enter the number of available calls, review the ranked audience, and export the selected call list.

### 🔌 Scoring API and model card
Score customer records or CSV files through Flask endpoints. The model-card endpoint exposes evaluation and registration details.

### 🛡️ Pre-call feature controls
The model excludes call duration and current-campaign fields that are unavailable at the intended pre-call scoring point.

## 📊 Observed evaluation

In the reported run, model selection used validation data and final outcomes were measured on the separate held-out test split.

| Measure | Random Forest | Logistic Regression |
|---|---:|---:|
| Validation average precision | 0.742 | 0.712 |
| Validation ROC-AUC | 0.741 | 0.716 |
| Validation Brier score | 0.203 | 0.212 |
| Validation top-10% lift vs. random | 1.95× | 1.90× |

At 10% test-set calling capacity, the Random Forest ranking contained **147 historical subscribers in 168 calls**. Random selection would reach about **79.6** subscribers on average in that test sample, corresponding to **1.85× retrospective lift**.

These are retrospective results from historical campaign records. They do not establish causal campaign impact or guarantee future performance. Validate on current eligible prospects and measure incremental lift with a controlled campaign test.

## ⚫ Architecture
```
flowchart TB
    subgraph DATA["Data acquisition and preparation"]
        KAGGLE["Kaggle Bank Marketing dataset"]
        HUB["KaggleHub downloader"]
        INGEST["DVC stage: ingest and split"]
        SOURCE[("Local source CSV")]
        SPLITS[("Train / validation / test splits")]
        PREP["DVC stage: validate and preprocess"]

        KAGGLE --> HUB --> INGEST
        INGEST --> SOURCE --> SPLITS --> PREP
    end

    subgraph TRAINING["Training and evaluation"]
        TRAIN["DVC stage: train models"]
        RF["Random Forest candidate"]
        LR["Logistic Regression benchmark"]
        EVAL["DVC stage: evaluate"]
        VALIDATION["Validation comparison"]
        TEST["Held-out test report"]
        GATE{"Promotion rule passed?"}

        PREP --> TRAIN
        TRAIN --> RF
        TRAIN --> LR
        RF --> EVAL
        LR --> EVAL
        EVAL --> VALIDATION
        EVAL --> TEST
        VALIDATION --> GATE
    end

    subgraph TRACKING["Experiment tracking and model registry"]
        TRACKING_STORE[("MLflow tracking store")]
        REGISTER["DVC stage: register Random Forest"]
        CANDIDATE["candidate alias"]
        CHAMPION["champion alias"]

        RF --> TRACKING_STORE
        EVAL --> TRACKING_STORE
        GATE -->|Yes| REGISTER
        GATE -->|No| CANDIDATE
        REGISTER --> CANDIDATE
        REGISTER --> CHAMPION
    end

    subgraph SERVING["Prospect scoring"]
        CLIENT["Campaign planner"]
        INPUT["CSV upload or JSON request"]
        API["Flask scoring API"]
        MODEL["Champion MLflow pipeline"]
        SCORE["Subscription probabilities"]
        RANK["Ranked list and priority bands"]
        CAPACITY["Select call list by capacity"]
        OUTPUT["Dashboard, CSV export, or JSON response"]
        STATUS["Health and model-card endpoints"]

        CLIENT --> INPUT --> API
        CHAMPION --> MODEL
        API --> MODEL --> SCORE --> RANK --> CAPACITY --> OUTPUT
        API --> STATUS
    end

    subgraph GOVERNANCE["Pipeline control and artifacts"]
        DVC["DVC pipeline and lockfile"]
        REPORTS[("Evaluation and registration reports")]
    end

    DVC -. "orchestrates and tracks" .-> INGEST
    DVC -. "orchestrates and tracks" .-> PREP
    DVC -. "orchestrates and tracks" .-> TRAIN
    DVC -. "orchestrates and tracks" .-> EVAL
    DVC -. "orchestrates and tracks" .-> REGISTER
    VALIDATION --> REPORTS
    TEST --> REPORTS
    REGISTER --> REPORTS

    classDef data fill:#e8f3ff,stroke:#2878b5,color:#172b4d,stroke-width:1.5px
    classDef process fill:#e9f7f3,stroke:#138a72,color:#123b35,stroke-width:1.5px
    classDef model fill:#fff3db,stroke:#d28a00,color:#4a3500,stroke-width:1.5px
    classDef registry fill:#f0eaff,stroke:#7652b5,color:#30204d,stroke-width:1.5px
    classDef decision fill:#fff0ef,stroke:#c94b45,color:#54201d,stroke-width:2px
    classDef artifact fill:#f3f5f7,stroke:#667085,color:#263238,stroke-width:1.5px

    class KAGGLE,HUB,SOURCE,SPLITS,INPUT,OUTPUT data
    class INGEST,PREP,TRAIN,EVAL,API,SCORE,RANK,CAPACITY,STATUS process
    class RF,LR,MODEL model
    class TRACKING_STORE,REGISTER,CANDIDATE,CHAMPION registry
    class GATE decision
    class DVC,REPORTS artifact

## 🛠️ Technology stack

| Area | Tools |
|---|---|
| Language and data | Python, pandas, NumPy |
| Machine learning | scikit-learn, Random Forest, Logistic Regression |
| Pipeline and artifacts | DVC |
| Experiment tracking and registry | MLflow, SQLite by default |
| API and interface | Flask, HTML, CSS, JavaScript |
| Dataset access | KaggleHub |

## ⚙️ Getting started

### Prerequisites

- Python 3.10 or newer
- Git
- Internet access for the initial Kaggle dataset download
- Kaggle account access if Kaggle requests authentication or dataset consent
```

## 📚 Dataset

DepositReach uses Kaggle's [Bank Marketing Dataset](https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset), containing historical direct-marketing contacts from a Portuguese bank. Its target is `deposit` (`yes` or `no`); ingestion maps it to the pipeline's internal target column, `y`.

On the first `dvc repro`, KaggleHub downloads the dataset into `data/download/bank-marketing/`. The ingestion stage selects the CSV with the expected target and saves it locally for the pipeline. Kaggle may require an account, dataset consent, or authentication. If prompted, sign in to Kaggle, accept the dataset terms, then authenticate once:

```bash
python -c "import kagglehub; kagglehub.login()"
```

Keep Kaggle credentials out of source control. The project does not redistribute the dataset; follow Kaggle's license and terms.

### 1. Clone the repository and install dependencies

```bash
git clone https://github.com/mamidikhushikareddy/DepositReach.git
cd DepositReach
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

Install the pinned project dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the pipeline

If Kaggle requires authentication, complete the login step in the dataset section. Then run from the repository root:

```bash
dvc repro
```

DVC executes the following stages:

1. Download and validate the Kaggle CSV; create stratified 70% train, 15% validation, and 15% test splits.
2. Preprocess the data and exclude `duration`, `contact`, `day`, `month`, and `campaign` from pre-call modeling.
3. Train a Random Forest and Logistic Regression benchmark using the same preprocessing approach.
4. Compare validation performance, evaluate the selected model on the held-out test split, and log metrics and artifacts to MLflow.
5. Register the candidate and assign the `champion` alias only if it passes the configured validation promotion rule.

The pipeline writes evaluation and registration reports under `reports/` and the trained model artifact under `models/`. The dataset, generated data, local MLflow database, and model artifacts are excluded from Git.

### 3. Inspect experiment tracking and model registration

After the pipeline completes, start the local MLflow UI in a second terminal:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Open <http://127.0.0.1:5001>. To inspect the latest registration decision in the terminal:

```bash
python scripts/model_registry_status.py
```

Local SQLite tracking requires no DagsHub account. DagsHub can be configured as a shared MLflow tracking and registry server by setting its URI and credentials in the shell; never commit access tokens.

## 💻 Score a call list

After `dvc repro` has registered a champion model, start the Flask application:

```bash
python flask_app/app.py
```

Open <http://127.0.0.1:5000>. Upload a CSV containing an unlabeled follow-up audience, set the number of available calls, inspect the ranked prospects, and download the selected call list.

Required model inputs:

```text
age, job, marital, education, default, balance, housing, loan,
pdays, previous, poutcome
```

Extra columns are ignored. `y` or `deposit` labels are ignored for scoring and flagged as historical labeled data. The model also ignores `duration`.

## 🔌 API

### `POST /predict`

Send a non-empty `customers` array with the required input fields:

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

The response includes a rank, subscription probability, priority band, and customer fields for each row.

### Other endpoints

| Endpoint | Purpose |
|---|---|
| `POST /predict-file` | Score a CSV uploaded as multipart form data with the `file` field |
| `GET /health` | Check whether the registered champion model is available |
| `GET /model-card` | Retrieve held-out evaluation and model-registration information |

## 🧠 Modeling and evaluation

- **Candidate model:** scikit-learn `RandomForestClassifier`.
- **Benchmark:** Logistic Regression using the same train, validation, and test splits.
- **Preprocessing:** median imputation for numeric features; most-frequent imputation and one-hot encoding for categorical features.
- **Metrics:** average precision, ROC-AUC, Brier score, threshold metrics, confusion matrix, and top-5%, top-10%, and top-20% capacity outcomes.
- **Promotion rule:** validation top-10% lift must meet the configured minimum and exceed Logistic Regression's lift.
- **Model serving:** Flask loads the registered model through the MLflow `champion` alias.

The `duration` field describes the completed phone call and is unavailable before contact. `contact`, `day`, `month`, and `campaign` also describe the completed campaign interaction, so they are excluded to avoid using information unavailable at the intended scoring time.

## 📂 Project structure

```text
.
├── data/                 Dataset instructions and local pipeline data
├── flask_app/            Flask scoring API and CSV upload route
├── frontend/             Campaign scoring dashboard
├── notebooks/            Experiment and business interpretation guide
├── reports/              Generated evaluation and registration reports
├── scripts/              Model registry status helper
├── src/data/             Kaggle ingestion, splitting, validation, preprocessing
├── src/model/            Model building, evaluation, MLflow utilities, registration
├── dvc.yaml              Reproducible pipeline stages
├── dvc.lock              Resolved pipeline dependency and parameter state
├── params.yaml           Data, model, evaluation, and promotion settings
└── requirements.txt      Python dependencies
```

---

<div align="center">

### 📞 DepositReach

*Rank prospects. Plan capacity. Measure what the historical data supports.*

</div>
