"""Download the Kaggle source when needed and create stratified data splits."""
from pathlib import Path
import shutil
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
KAGGLE_DATASET = "janiobachmann/bank-marketing-dataset"

def _normalized_column_names(columns) -> list[str]:
    return [str(name).strip().strip('"').lstrip("\ufeff").lower() for name in columns]

def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    """Read Kaggle CSV variants using explicit delimiter checks before sniffing."""
    for delimiter in (";", ",", "\t", "|"):
        try:
            frame = pd.read_csv(path, sep=delimiter, **kwargs)
        except Exception:
            continue
        columns = _normalized_column_names(frame.columns)
        if "y" in columns or "deposit" in columns:
            return frame
    return pd.read_csv(path, sep=None, engine="python", **kwargs)

def _is_bank_marketing_csv(path: Path) -> bool:
    try:
        sample = _read_csv(path, nrows=5)
        columns = _normalized_column_names(sample.columns)
        return "y" in columns or "deposit" in columns
    except Exception:
        return False

def download_kaggle_dataset(output_dir: Path, force_download: bool = False) -> Path:
    """Download the public Kaggle dataset and return its bank marketing CSV."""
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "The Kaggle downloader is missing. Install project requirements with `pip install -r requirements.txt`."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        downloaded = Path(kagglehub.dataset_download(
            KAGGLE_DATASET,
            output_dir=str(output_dir),
            force_download=force_download,
        ))
    except Exception as exc:
        raise RuntimeError(
            "Kaggle dataset download failed. Confirm internet access. If Kaggle requires consent or authentication, "
            "accept the dataset terms and configure KaggleHub credentials; see README.md."
        ) from exc

    csv_files = [downloaded] if downloaded.is_file() else list(downloaded.rglob("*.csv"))
    candidates = [path for path in csv_files if _is_bank_marketing_csv(path)]
    if not candidates:
        details = []
        for path in csv_files[:5]:
            try:
                columns = _normalized_column_names(_read_csv(path, nrows=1).columns)
                details.append(f"{path.name}: {columns}")
            except Exception as exc:
                details.append(f"{path.name}: could not read ({exc})")
        observed = "; ".join(details) if details else "no CSV files found"
        raise FileNotFoundError(
            f"Downloaded dataset {KAGGLE_DATASET}, but no CSV with target 'y' or 'deposit' was detected. "
            f"Found: {observed}. The Kaggle file may use a different schema or delimiter."
        )
    candidates.sort(key=lambda path: (path.name.lower() != "bank-full.csv", -path.stat().st_size))
    return candidates[0]

def resolve_source(source_path: Path, download_dir: Path, force_download: bool = False) -> Path:
    """Use a local source CSV if present; otherwise fetch it from Kaggle automatically."""
    if source_path.exists() and not force_download:
        print(f"Using existing dataset: {source_path.relative_to(ROOT)}")
        return source_path

    downloaded = download_kaggle_dataset(download_dir, force_download=force_download)
    source_path.parent.mkdir(parents=True, exist_ok=True)
    if downloaded.resolve() != source_path.resolve():
        shutil.copy2(downloaded, source_path)
    print(f"Downloaded Kaggle dataset to {source_path.relative_to(ROOT)}")
    return source_path

def read_source(path: Path) -> pd.DataFrame:
    frame = _read_csv(path)
    frame.columns = _normalized_column_names(frame.columns)
    if "y" not in frame.columns and "deposit" in frame.columns:
        frame = frame.rename(columns={"deposit": "y"})
    if "y" not in frame.columns:
        raise ValueError("Expected target column 'y' or Kaggle's 'deposit', with yes/no subscription labels.")
    frame["y"] = frame["y"].astype(str).str.strip().str.lower()
    frame = frame[frame["y"].isin(["yes", "no"])].drop_duplicates().reset_index(drop=True)
    if frame.empty:
        raise ValueError("No rows with a valid yes/no target were found.")
    return frame

def main() -> None:
    with (ROOT / "params.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data_ingestion"]
    source = ROOT / cfg["source_path"]
    download_dir = ROOT / cfg["download_dir"]
    source = resolve_source(source, download_dir, bool(cfg.get("refresh_dataset", False)))
    frame = read_source(source)
    validation_size = float(cfg["validation_size"])
    test_size = float(cfg["test_size"])
    if validation_size <= 0 or test_size <= 0 or validation_size + test_size >= 1:
        raise ValueError("validation_size and test_size must be positive and sum to less than 1.")
    train, remainder = train_test_split(
        frame,
        test_size=validation_size + test_size,
        random_state=int(cfg["random_state"]),
        stratify=frame["y"],
    )
    validation, test = train_test_split(
        remainder,
        test_size=test_size / (validation_size + test_size),
        random_state=int(cfg["random_state"]),
        stratify=remainder["y"],
    )
    out = ROOT / "data" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    validation.to_csv(out / "validation.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    print(f"Loaded {len(frame):,} rows; wrote {len(train):,} train, {len(validation):,} validation, and {len(test):,} test rows.")
    print("Target distribution:", frame["y"].value_counts(normalize=True).round(3).to_dict())

if __name__ == "__main__":
    main()
