"""Display the model version and promotion decision from the latest DVC run."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/model_registration.json"


def main() -> None:
    if not REPORT.exists():
        raise SystemExit("Registry report missing. Run `dvc repro` first.")
    status = json.loads(REPORT.read_text(encoding="utf-8"))
    print(f"Registered model: {status['model_name']}")
    print(f"Version: {status['version']}")
    print(f"Promotion: {status['promotion_status']}")
    print(f"Rule: {status['promotion_rule']}")
    print(f"Observed top-10% lift: {status['observed_top_10_percent_lift']:.3f}x")
    if status["champion_alias"]:
        print("Serving alias: champion")
    else:
        print("Serving alias: none; review the candidate and evaluation report before serving it.")


if __name__ == "__main__":
    main()
