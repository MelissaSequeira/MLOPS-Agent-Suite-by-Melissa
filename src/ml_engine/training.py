
import os
import uuid
import json
import joblib
import mlflow
import mlflow.sklearn

from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.ml_engine.algorithms import create_model, get_algorithms
from src.ml_engine.preprocessing import prepare_data
from src.ml_engine.tuning import tune_model


# --------------------------------------------------
# 1. MLFLOW CONFIGURATION
# --------------------------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("MLOps Agent Suite")


# --------------------------------------------------
# 2. MODEL STORAGE
# --------------------------------------------------

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


# --------------------------------------------------
# 3. TRAINING FUNCTION
# --------------------------------------------------

def train_models(
    file_path,
    target_column,
    problem_type,
    selected_algorithms,
    model_parameters=None,
    tuning_enabled=False,
    n_iter=10
):

    model_parameters = model_parameters or {}

    # Prepare dataset
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(
        file_path,
        target_column
    )

    # Get available algorithms
    available = get_algorithms(problem_type)

    available_ids = [
        item["algorithm_id"] for item in available
    ]

    # Train all or selected algorithms
    if "all" in selected_algorithms:
        algorithms_to_train = available_ids
    else:
        algorithms_to_train = selected_algorithms

    # Validate algorithm selection
    invalid_algorithms = [
        name for name in algorithms_to_train
        if name not in available_ids
    ]

    if invalid_algorithms:
        raise ValueError(
            f"Invalid algorithms: {invalid_algorithms}"
        )

    results = []

    # --------------------------------------------------
    # 4. TRAIN EACH ALGORITHM
    # --------------------------------------------------

    for algorithm_name in algorithms_to_train:

        try:

            with mlflow.start_run(run_name=algorithm_name):

                # Create model
                model = create_model(
                    problem_type,
                    algorithm_name
                )

                # Apply user-defined parameters
                custom_params = model_parameters.get(
                    algorithm_name,
                    {}
                )

                if custom_params:
                    model.set_params(**custom_params)

                # Create pipeline
                pipeline = Pipeline([
                    ("preprocessor", preprocessor),
                    ("model", model)
                ])

                # Log algorithm information
                mlflow.log_param(
                    "algorithm",
                    algorithm_name
                )

                mlflow.log_param(
                    "problem_type",
                    problem_type
                )

                mlflow.log_param(
                    "tuning_enabled",
                    tuning_enabled
                )

                mlflow.log_param(
                    "custom_parameters",
                    json.dumps(custom_params, default=str)
                )

                # --------------------------------------------------
                # 5. AUTOMATIC HYPERPARAMETER TUNING
                # --------------------------------------------------

                if tuning_enabled:

                    tuning_result = tune_model(
                        pipeline=pipeline,
                        algorithm_name=algorithm_name,
                        problem_type=problem_type,
                        X_train=X_train,
                        y_train=y_train,
                        n_iter=n_iter
                    )

                    # Use the best estimator
                    pipeline = tuning_result["best_model"]

                    best_parameters = tuning_result[
                        "best_parameters"
                    ]

                    cv_score = tuning_result["best_cv_score"]

                    mlflow.log_param(
                        "tuning_iterations",
                        n_iter
                    )

                    mlflow.log_metric(
                        "best_cv_score",
                        cv_score
                    )

                    # Log best tuning parameters
                    for key, value in best_parameters.items():

                        mlflow.log_param(
                            f"best_{key}",
                            str(value)
                        )

                else:

                    # Normal training without tuning
                    pipeline.fit(X_train, y_train)

                    best_parameters = {}
                    cv_score = None

                # --------------------------------------------------
                # 6. FINAL TEST EVALUATION
                # --------------------------------------------------

                predictions = pipeline.predict(X_test)

                if problem_type == "classification":

                    metrics = {
                        "accuracy": float(
                            accuracy_score(
                                y_test,
                                predictions
                            )
                        ),

                        "precision": float(
                            precision_score(
                                y_test,
                                predictions,
                                average="weighted",
                                zero_division=0
                            )
                        ),

                        "recall": float(
                            recall_score(
                                y_test,
                                predictions,
                                average="weighted",
                                zero_division=0
                            )
                        ),

                        "f1_score": float(
                            f1_score(
                                y_test,
                                predictions,
                                average="weighted",
                                zero_division=0
                            )
                        )
                    }

                    comparison_metric = "f1_score"

                else:

                    mse = mean_squared_error(
                        y_test,
                        predictions
                    )

                    metrics = {
                        "mae": float(
                            mean_absolute_error(
                                y_test,
                                predictions
                            )
                        ),

                        "rmse": float(mse ** 0.5),

                        "r2_score": float(
                            r2_score(
                                y_test,
                                predictions
                            )
                        )
                    }

                    comparison_metric = "r2_score"

                # Log final evaluation metrics
                mlflow.log_metrics(metrics)

                # --------------------------------------------------
                # 7. SAVE TRAINED MODEL
                # --------------------------------------------------

                model_id = str(uuid.uuid4())

                model_path = os.path.join(
                    MODEL_DIR,
                    f"{model_id}.joblib"
                )

                joblib.dump(
                    pipeline,
                    model_path
                )

                # Log model artifact to MLflow
                mlflow.sklearn.log_model(
                    pipeline,
                    artifact_path="model",
                    skops_trusted_types=[
                        "numpy.dtype",
                        "sklearn.tree._tree.Tree"
                    ]
                )

                # Store result
                result = {
                    "model_id": model_id,
                    "algorithm": algorithm_name,
                    "status": "success",
                    "tuning_enabled": tuning_enabled,
                    "custom_parameters": custom_params,
                    "best_parameters": best_parameters,
                    "best_cv_score": cv_score,
                    "metrics": metrics,
                    "comparison_metric": comparison_metric,
                    "comparison_score": metrics[
                        comparison_metric
                    ],
                    "model_path": model_path
                }

                results.append(result)

        except Exception as error:

            results.append({
                "algorithm": algorithm_name,
                "status": "failed",
                "error": str(error)
            })

    # --------------------------------------------------
    # 8. COMPARE MODELS
    # --------------------------------------------------

    successful_results = [
        result for result in results
        if result["status"] == "success"
    ]

    if not successful_results:

        return {
            "problem_type": problem_type,
            "results": results,
            "best_model": None,
            "message": "All model training attempts failed."
        }

    # Higher F1 or R2 is better
    best_model = max(
        successful_results,
        key=lambda item: item["comparison_score"]
    )

    # --------------------------------------------------
    # 9. FINAL RESPONSE
    # --------------------------------------------------

    return {
        "problem_type": problem_type,
        "tuning_enabled": tuning_enabled,
        "comparison_metric": comparison_metric,
        "total_algorithms": len(algorithms_to_train),
        "successful_models": len(successful_results),
        "failed_models": len(results) - len(successful_results),
        "results": results,
        "best_model": best_model,
        "message": "Training and comparison completed."
    }
