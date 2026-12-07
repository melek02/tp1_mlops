import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from .config import FEATURES, MLFLOW_URI, EXPERIMENT, SEED
from .data import load_data
from .train import train


def tracked_run(model_name, seed=SEED, run_name=None, **params):
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name or model_name) as run:
        model, info = train(model_name, seed, save=False, **params)
        # TODO (Exercice 6) : enregistrer dans MLflow
        mlflow.log_params({"model": model_name, "seed": seed, **params})
        mlflow.log_param("data_sha256", info["data_sha256"][:16])
        mlflow.log_metrics({**info["metrics"], **info["cv"]})

        X = load_data()[FEATURES].head(5)
        signature = infer_signature(X, model.predict(X))
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=X,
            serialization_format="cloudpickle",
        )
        return run.info.run_id, info
