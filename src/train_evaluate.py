import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.preprocessing import build_preprocessor


def get_models(random_state: int = 42) -> dict:
    """Return class-weighted classifiers configured for imbalanced purchase prediction."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "SVM - RBF": SVC(
            kernel="rbf",
            class_weight="balanced",
            random_state=random_state,
        ),
        "SVM - Linear": SVC(
            kernel="linear",
            class_weight="balanced",
            random_state=random_state,
        ),
    }


def evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    use_pca: bool = False,
    variance_threshold: float = 0.90,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Train and evaluate all classifiers with or without PCA inside a Pipeline."""
    results = []
    trained_pipelines = {}
    approach_label = "With PCA (90% Var.)" if use_pca else "Without PCA"

    for name, classifier in get_models(random_state=random_state).items():
        steps = [("preprocessor", build_preprocessor())]

        if use_pca:
            # Z-score standardize encoded matrix before applying PCA
            steps.append(("pca_scaler", StandardScaler()))
            steps.append(("pca", PCA(n_components=variance_threshold, random_state=random_state)))

        steps.append(("classifier", classifier))
        pipeline = Pipeline(steps=steps)

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        results.append(
            {
                "Model": name,
                "Approach": approach_label,
                "Accuracy": round(accuracy_score(y_test, y_pred), 4),
                "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
                "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
                "F1-Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
                "Confusion_Matrix": confusion_matrix(y_test, y_pred).tolist(),
            }
        )
        trained_pipelines[name] = pipeline

    return pd.DataFrame(results), trained_pipelines