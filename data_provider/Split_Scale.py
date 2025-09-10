# data_split.py
import pandas as pd
from typing import Dict
from sklearn.preprocessing import MinMaxScaler

def split_and_scale_by_province(df: pd.DataFrame, train_frac=0.7, val_frac=0.15, test_frac=0.15) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Splits data by province into train/val/test and scales features using MinMaxScaler.
    Target 'Dengue_fever_rates' is NOT scaled.
    """
    province_splits = {}

    for province, province_data in df.groupby("province"):
        province_data = province_data.sort_values("year_month").reset_index(drop=True)
        n = len(province_data)

        train_end = int(n * train_frac)
        val_end = train_end + int(n * val_frac)

        train_df = province_data.iloc[:train_end].copy()
        val_df = province_data.iloc[train_end:val_end].copy()
        test_df = province_data.iloc[val_end:].copy()

        # Columns to scale (exclude year_month, province, target)
        cols_to_scale = [c for c in province_data.columns if c not in ["year_month", "province", "Dengue_fever_rates"]]

        scaler = MinMaxScaler()
        train_df[cols_to_scale] = scaler.fit_transform(train_df[cols_to_scale])
        val_df[cols_to_scale] = scaler.transform(val_df[cols_to_scale])
        test_df[cols_to_scale] = scaler.transform(test_df[cols_to_scale])

        province_splits[province] = {
            "train": train_df.reset_index(drop=True),
            "val": val_df.reset_index(drop=True),
            "test": test_df.reset_index(drop=True),
            "scaler": scaler
        }

    return province_splits
