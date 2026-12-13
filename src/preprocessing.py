import pandas as pd
import numpy as np

LEAKAGE_COLS = ["Aggregate rating", "Rating color", "Rating text"]

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=["Cuisines"])
    df["is_rated"] = df["Aggregate rating"] > 0

    for col in ["City", "Locality", "Locality Verbose"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    df["cuisine_list"] = df["Cuisines"].str.split(", ")
    df["cuisine_count"] = df["cuisine_list"].apply(len)
    df["primary_cuisine"] = df["cuisine_list"].apply(lambda x: x[0] if x else "Unknown")

    binary_cols = ["Has Table booking", "Has Online delivery", "Is delivering now", "Switch to order menu"]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0}).astype(int)

    return df

def drop_leakage(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns])