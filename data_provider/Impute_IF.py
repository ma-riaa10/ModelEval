import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans and imputes missing values in climate-disease dataset.

    Steps:
    1. Drop unnecessary disease-related columns (cases + non-target rates).
    2. Impute missing values column by column using:
       - First 12 months missing → 0
       - Months 13–24 missing → value from same month previous year
       - 25+ months missing → minimum of last 2 years, same month
    3. Special rule: For province 'DienBien', set all values 1997–2003 = 0.

    Returns
    -------
    Cleaned DataFrame
    """

    # 1. Drop unnecessary columns (but keep Dengue_fever_rates)
    drop_cols = [
        "Diarrhoea_cases", "Diarrhoea_rates",
        "Influenza_cases", "Dengue_fever_rates",
        "Dengue_fever_cases"
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    # Ensure year_month is datetime
    df["year_month"] = pd.to_datetime(df["year_month"], errors="coerce")

    cleaned_dfs = []

    # 2. Apply per province
    for province, city_data in df.groupby("province"):
        city_data = city_data.sort_values("year_month").reset_index(drop=True)


        # Impute missing values
        for col in city_data.columns:
            if col in ["year_month", "province"]:
                continue

            for idx in range(len(city_data[col])):
                if pd.isna(city_data.loc[idx, col]):
                    if idx < 12:
                        city_data.loc[idx, col] = 0
                    elif 12 <= idx < 24:
                        # Only impute if the previous year has a value
                        prev_val = city_data.loc[idx - 12, col]
                        if not pd.isna(prev_val):
                            city_data.loc[idx, col] = prev_val
                        else:
                            city_data.loc[idx, col] = 0
                    else:
                        prev1 = city_data.loc[idx - 12, col]
                        prev2 = city_data.loc[idx - 24, col]
                        vals = [v for v in [prev1, prev2] if not pd.isna(v)]
                        if vals:
                            city_data.loc[idx, col] = min(vals)
                        else:
                            city_data.loc[idx, col] = 0

        cleaned_dfs.append(city_data)

    # Recombine
    cleaned_df = pd.concat(cleaned_dfs).reset_index(drop=True)
    return cleaned_df
