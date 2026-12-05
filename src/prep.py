import numpy as np
import pandas as pd

SEC_PREFIXES = ("has_", "bureau_", "bb_", "inst_", "prev_", "cc_", "pos_")

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["DAYS_EMPLOYED_FLAG"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    df["AGE"] = -df["DAYS_BIRTH"] / 365
    df["CREDIT_INCOME"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["ANNUITY_INCOME"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["CREDIT_TERM"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"]
    df["EMPLOYED_AGE"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"]
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["EXT_MEAN"], df["EXT_MIN"], df["EXT_MAX"] = ext.mean(axis=1), ext.min(axis=1), ext.max(axis=1)
    df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"].replace(0, np.nan)
    return df.replace([np.inf, -np.inf], np.nan)

def cast_categories(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.select_dtypes(["object", "string"]).columns:
        df[c] = df[c].astype("category")
    return df