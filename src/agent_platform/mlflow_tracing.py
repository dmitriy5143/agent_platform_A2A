"""MLflow tracing helpers for gateway and registry operations."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class _NoopTraceHandle:
    def log_param(self, key: str, value: Any) -> None:  # noqa: ARG002
        return

    def log_params(self, values: dict[str, Any]) -> None:
        return

    def log_metric(self, key: str, value: float) -> None:  # noqa: ARG002
        return

    def log_metrics(self, values: dict[str, float]) -> None:
        return

    def set_tag(self, key: str, value: Any) -> None:  # noqa: ARG002
        return

    def set_tags(self, values: dict[str, Any]) -> None:
        return

    def finish(self, status: str = "FINISHED") -> None:  # noqa: ARG002
        return


class MLflowTraceHandle:
    """Thin wrapper over a single MLflow run."""

    def __init__(self, client: Any, run_id: str) -> None:
        self._client = client
        self._run_id = run_id
        self._finished = False

    def log_param(self, key: str, value: Any) -> None:
        self._safe(self._client.log_param, self._run_id, key, self._coerce(value))

    def log_params(self, values: dict[str, Any]) -> None:
        for key, value in values.items():
            self.log_param(key, value)

    def log_metric(self, key: str, value: float) -> None:
        self._safe(self._client.log_metric, self._run_id, key, float(value))

    def log_metrics(self, values: dict[str, float]) -> None:
        for key, value in values.items():
            self.log_metric(key, value)

    def set_tag(self, key: str, value: Any) -> None:
        self._safe(self._client.set_tag, self._run_id, key, self._coerce(value))

    def set_tags(self, values: dict[str, Any]) -> None:
        for key, value in values.items():
            self.set_tag(key, value)

    def finish(self, status: str = "FINISHED") -> None:
        if self._finished:
            return
        self._finished = True
        self._safe(self._client.set_terminated, self._run_id, status=status)

    def _safe(self, fn, *args, **kwargs) -> None:
        try:
            fn(*args, **kwargs)
        except Exception:  # pragma: no cover - tracing should never break gateway logic
            logger.exception("MLflow tracing operation failed")

    def _coerce(self, value: Any) -> str:
        if isinstance(value, (str, int, float, bool)) or value is None:
            return str(value)
        return str(value)


class MLflowTracer:
    """Client wrapper that creates MLflow runs for gateway operations."""

    def __init__(self) -> None:
        self.enabled = os.getenv("MLFLOW_ENABLED", "true").lower() == "true"
        self._client = None
        self._experiment_id: str | None = None

        if not self.enabled:
            return

        try:
            import mlflow
            from mlflow.tracking import MlflowClient
        except ImportError:
            logger.warning("MLflow is not installed; tracing is disabled.")
            self.enabled = False
            return

        tracking_uri = os.getenv(
            "MLFLOW_TRACKING_URI",
            (Path.cwd() / "mlruns").resolve().as_uri(),
        )
        experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "agent-platform")
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            experiment_id = client.create_experiment(experiment_name)
        else:
            experiment_id = experiment.experiment_id

        self._client = client
        self._experiment_id = experiment_id

    def start_run(
        self,
        run_name: str,
        tags: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> MLflowTraceHandle | _NoopTraceHandle:
        if not self.enabled or self._client is None or self._experiment_id is None:
            return _NoopTraceHandle()
        try:
            run = self._client.create_run(
                self._experiment_id,
                tags={"mlflow.runName": run_name, **(tags or {})},
            )
            handle = MLflowTraceHandle(self._client, run.info.run_id)
            if params:
                handle.log_params(params)
            return handle
        except Exception:  # pragma: no cover - tracing should never break gateway logic
            logger.exception("Failed to create MLflow run")
            return _NoopTraceHandle()
