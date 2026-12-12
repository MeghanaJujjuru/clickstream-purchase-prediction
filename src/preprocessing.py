import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Jan and Apr are missing from the dataset, so we map the remaining months to their numeric values for cyclical encoding.
MONTH_MAP = {
    "Feb": 2,
    "Mar": 3,
    "May": 5,
    "June": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}

NUMERICAL_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Avg_Page_Duration",
    "ProductView_Ratio",
    "Month_sin",
    "Month_cos",
    "Weekend",
]

CATEGORICAL_FEATURES = [
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
]


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """Load raw clickstream CSV, remove duplicate sessions, and engineer domain features."""
    df = pd.read_csv(filepath)

    # Remove 125 exact duplicate sessions (12,330 -> 12,205)
    df = df.drop_duplicates().reset_index(drop=True)

    # Cast boolean columns to integers (0/1)
    df["Weekend"] = df["Weekend"].astype(int)
    df["Revenue"] = df["Revenue"].astype(int)

    # Engineer behavioral depth ratios (omitting collinear Total_Page_Visits & Total_Duration)
    total_pages = df["Administrative"] + df["Informational"] + df["ProductRelated"]
    total_duration = (
        df["Administrative_Duration"]
        + df["Informational_Duration"]
        + df["ProductRelated_Duration"]
    )

    df["Avg_Page_Duration"] = np.where(total_pages > 0, total_duration / total_pages, 0.0)
    df["ProductView_Ratio"] = np.where(total_pages > 0, df["ProductRelated"] / total_pages, 0.0)

    # Cyclical encoding for Month (preserves proximity between Dec and Feb)
    month_num = df["Month"].map(MONTH_MAP)
    df["Month_sin"] = np.sin(2 * np.pi * month_num / 12.0)
    df["Month_cos"] = np.cos(2 * np.pi * month_num / 12.0)

    # Cast nominal codes as category dtype
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("category")

    return df


def build_preprocessor() -> ColumnTransformer:
    """Create a leakage-free ColumnTransformer producing the 63 standardized features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            (
                "cat",
                OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )