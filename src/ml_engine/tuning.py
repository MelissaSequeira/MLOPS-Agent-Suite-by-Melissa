
from sklearn.model_selection import RandomizedSearchCV


PARAMETER_SPACES = {
    "classification": {
        "random_forest": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_split": [2, 5, 10]
        },
        "decision_tree": {
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_split": [2, 5, 10],
            "model__criterion": ["gini", "entropy"]
        },
        "logistic_regression": {
            "model__C": [0.01, 0.1, 1, 10],
            "model__max_iter": [200, 500, 1000]
        },
        "knn": {
            "model__n_neighbors": [3, 5, 7, 9],
            "model__weights": ["uniform", "distance"]
        },
        "svm": {
            "model__C": [0.1, 1, 10],
            "model__kernel": ["linear", "rbf"]
        },
        "gradient_boosting": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.01, 0.1, 0.2],
            "model__max_depth": [2, 3, 5]
        },
        "naive_bayes": {
            "model__var_smoothing": [1e-9, 1e-8, 1e-7]
        }
    },

    "regression": {
        "random_forest": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_split": [2, 5, 10]
        },
        "decision_tree": {
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_split": [2, 5, 10]
        },
        "linear_regression": {
            "model__fit_intercept": [True, False]
        },
        "ridge": {
            "model__alpha": [0.01, 0.1, 1, 10, 100]
        },
        "knn": {
            "model__n_neighbors": [3, 5, 7, 9],
            "model__weights": ["uniform", "distance"]
        },
        "svm": {
            "model__C": [0.1, 1, 10],
            "model__kernel": ["linear", "rbf"]
        },
        "gradient_boosting": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.01, 0.1, 0.2],
            "model__max_depth": [2, 3, 5]
        }
    }
}


def tune_model(
    pipeline,
    algorithm_name,
    problem_type,
    X_train,
    y_train,
    n_iter=10
):

    parameter_space = PARAMETER_SPACES[problem_type].get(
        algorithm_name
    )

    if not parameter_space:
        raise ValueError(
            f"No tuning parameters available for {algorithm_name}"
        )

    scoring = (
        "f1_weighted"
        if problem_type == "classification"
        else "r2"
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_space,
        n_iter=n_iter,
        scoring=scoring,
        cv=3,
        random_state=42,
        n_jobs=-1,
        error_score="raise"
    )

    search.fit(X_train, y_train)

    return {
        "best_model": search.best_estimator_,
        "best_parameters": search.best_params_,
        "best_cv_score": float(search.best_score_),
        "all_results": search.cv_results_
    }
