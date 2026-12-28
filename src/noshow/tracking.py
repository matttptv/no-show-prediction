"""Record every training run in MLflow and keep the best model in the registry."""
from __future__ import annotations

import logging
import os

# Set before importing MLflow: no usage statistics and a quieter terminal.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402

from .data import ROOT  # noqa: E402

logging.getLogger("mlflow").setLevel(logging.ERROR)

EXPERIMENT = "no-show"
MODEL = "no-show-model"
ALIAS = "champion"  # the version the clinic uses
MIN_GAIN = 0.002  # a smaller gain is not worth changing the model in use


def start() -> None:
    """Runs go to a local file, or to a shared server when MLFLOW_TRACKING_URI is set."""
    local = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", local))
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def numbers(prefix: str, scores: dict) -> dict:
    return {f"{prefix}_{k}": float(v) for k, v in scores.items() if isinstance(v, (int, float))}


def log_candidate(name: str, params: dict, scores: dict, tags: dict) -> None:
    """One run for each model compared on validation data."""
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"stage": "candidate", **tags})
        mlflow.log_params(params)
        mlflow.log_metrics(numbers("valid", scores))


def champion_score() -> float | None:
    """Validation PR AUC of the current champion, or None when there is no champion yet."""
    try:
        version = MlflowClient().get_model_version_by_alias(MODEL, ALIAS)
    except MlflowException:
        return None
    return float(version.tags["valid_pr_auc"])


def log_final(name: str, model, example, params: dict, valid: dict, test: dict, tags: dict) -> tuple[int, bool]:
    """Save the final model as a new version. Return its number and whether it was promoted.

    The decision uses validation data. Deciding on the test week would slowly
    turn it into training data.
    """
    before = champion_score()
    example = example.astype(float)  # accepts missing values later
    promoted = before is None or valid["pr_auc"] > before + MIN_GAIN
    with mlflow.start_run(run_name=f"final: {name}"):
        mlflow.set_tags({"stage": "final", "promoted": promoted, **tags})
        mlflow.log_params(params)
        mlflow.log_metrics({**numbers("valid", valid), **numbers("test", test)})
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(example, model.predict_proba(example)[:, 1]),
            registered_model_name=MODEL,
            serialization_format="cloudpickle",  # only load models from a registry you trust
        )
    version = info.registered_model_version
    client = MlflowClient()
    client.set_model_version_tag(MODEL, version, "valid_pr_auc", valid["pr_auc"])
    if promoted:
        client.set_registered_model_alias(MODEL, ALIAS, version)
    return int(version), promoted
