from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.naive_bayes import GaussianNB


CLASSIFICATION_ALGORITHMS = {
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "knn": KNeighborsClassifier,
    "svm": SVC,
    "gradient_boosting": GradientBoostingClassifier,
    "naive_bayes": GaussianNB
}

REGRESSION_ALGORITHMS = {
    "linear_regression": LinearRegression,
    "ridge": Ridge,
    "decision_tree": DecisionTreeRegressor,
    "random_forest": RandomForestRegressor,
    "knn": KNeighborsRegressor,
    "svm": SVR,
    "gradient_boosting": GradientBoostingRegressor
}


def get_algorithms(problem_type):
    if problem_type == "classification":
        algorithms = CLASSIFICATION_ALGORITHMS
    elif problem_type == "regression":
        algorithms = REGRESSION_ALGORITHMS
    else:
        raise ValueError("Invalid problem type")

    return [
        {
            "algorithm_id": name,
            "algorithm_name": name.replace("_", " ").title()
        }
        for name in algorithms
    ]


def create_model(problem_type, algorithm_name):
    if problem_type == "classification":
        algorithms = CLASSIFICATION_ALGORITHMS
    elif problem_type == "regression":
        algorithms = REGRESSION_ALGORITHMS
    else:
        raise ValueError("Invalid problem type")

    if algorithm_name not in algorithms:
        raise ValueError("Algorithm not available for this problem type")

    return algorithms[algorithm_name]()