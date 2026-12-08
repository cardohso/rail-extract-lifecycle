"""Registry, gate, promotion and rollback for the rail-extract models."""

import os

# MLflow sends usage data by default. This must be set before MLflow is imported.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
