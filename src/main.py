import sys
from pathlib import Path

# Ensure the project root is on sys.path even when executed directly as `python src/main.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import argparse
import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, load_and_clean_data
from src.train_evaluate import evaluate_models


def run_pipeline(data_path: str, output_dir: str = "visuals") -> None:
    print(f"Loading and cleaning dataset from: {data_path}")
    df = load_and_clean_data(data_path)
    print(f"Deduplicated dataset shape: {df.shape}")

    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df["Revenue"]

    # 70:30 stratified split preserving ~84.5% / 15.5% class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    print(f"Train sessions: {len(X_train)} | Test sessions: {len(X_test)}")

    # 1. Evaluate models without PCA
    results_no_pca, pipelines_no_pca = evaluate_models(
        X_train, X_test, y_train, y_test, use_pca=False
    )

    # 2. Evaluate models with PCA (90% explained variance)
    results_pca, _ = evaluate_models(
        X_train, X_test, y_train, y_test, use_pca=True, variance_threshold=0.90
    )

    comparison_df = pd.concat([results_no_pca, results_pca], ignore_index=True)
    print("\n=== Classification Benchmark (Purchase Class = True) ===")
    print(comparison_df[["Model", "Approach", "Accuracy", "Precision", "Recall", "F1-Score"]].to_string(index=False))

    # Extract Top 10 Feature Importances from Random Forest (Without PCA)
    rf_pipe = pipelines_no_pca["Random Forest"]
    feature_names = rf_pipe.named_steps["preprocessor"].get_feature_names_out()
    importances = rf_pipe.named_steps["classifier"].feature_importances_

    feat_imp = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values(by="Importance", ascending=False)
        .head(10)
    )
    print("\n=== Top 10 Purchase Intent Drivers (Random Forest) ===")
    print(feat_imp.to_string(index=False))

    # Save summary table to visuals/
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(Path(output_dir) / "model_comparison_metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Clickstream Purchase Prediction Pipeline")
    parser.add_argument(
        "--data",
        type=str,
        default="data/online_shoppers_intention.csv",
        help="Path to UCI Online Shoppers Purchasing Intention CSV file",
    )
    args = parser.parse_args()
    run_pipeline(data_path=args.data)