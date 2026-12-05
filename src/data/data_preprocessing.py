"""Validate source fields and remove post-contact leakage before modeling."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TARGET = "y"
PRE_CALL_EXCLUDED_FIELDS = {"duration", "contact", "day", "month", "campaign"}

def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    if TARGET not in frame:
        raise ValueError("Missing target column 'y'.")
    frame = frame.drop(columns=[c for c in PRE_CALL_EXCLUDED_FIELDS if c in frame], errors="ignore")
    frame[TARGET] = frame[TARGET].astype(str).str.strip().str.lower()
    frame = frame[frame[TARGET].isin(["yes", "no"])].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No usable yes/no target rows remain after validation.")
    return frame

def main() -> None:
    interim = ROOT / "data" / "interim"
    interim.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        source = ROOT / "data" / "raw" / f"{split}.csv"
        result = prepare(pd.read_csv(source))
        result.to_csv(interim / f"{split}_processed.csv", index=False)
        print(f"{split}: {len(result):,} rows; excluded current-campaign/contact-time fields: {', '.join(sorted(PRE_CALL_EXCLUDED_FIELDS))}")

if __name__ == "__main__":
    main()
