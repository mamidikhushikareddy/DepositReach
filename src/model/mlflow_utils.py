"""Shared MLflow URI configuration for local and hosted tracking."""
from pathlib import Path
import os
import re


def configure_mlflow(root: Path) -> str:
    """Configure MLflow and return its tracking URI.

    SQLite is used locally so model registration works without a remote service.
    Set MLFLOW_TRACKING_URI to a hosted MLflow endpoint, such as DagsHub, when
    shared experiment tracking is desired.
    """
    import mlflow

    configured = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if not configured:
        database = (root / "mlflow.db").resolve().as_posix()
        tracking_uri = f"sqlite:///{database}"
    elif re.match(r"^[A-Za-z]:[\\/]", configured) or "://" not in configured:
        local_path = Path(configured).expanduser().resolve()
        if local_path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
            database_path = local_path
        else:
            database_path = local_path / "mlflow.db"
        database_path.parent.mkdir(parents=True, exist_ok=True)
        tracking_uri = f"sqlite:///{database_path.as_posix()}"
    else:
        tracking_uri = configured

    registry_uri = os.getenv("MLFLOW_REGISTRY_URI", "").strip() or tracking_uri
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(registry_uri)
    return tracking_uri
