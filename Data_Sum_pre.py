import pandas as pd
import os

# Setup
output_dir = './Data_Trend_Plots_Preprocessing/'

# Load dataset
df = pd.read_csv("./DF_csv/Final_full_cleaned_dataset.csv")
df['year_month'] = pd.to_datetime(df['year_month'], errors='coerce')

# ===============================
# 1. General Summary
# ===============================
print("=== GENERAL SUMMARY ===")
print("Total rows:", len(df))
print("Date range:", df['year_month'].min(), "to", df['year_month'].max())
print("\nMissing values per column:\n", df.isna().sum())

# Save general summary
df.isna().sum().to_csv(os.path.join(output_dir, "missing_values_summary.csv"))

print("\nDataset-wide statistics:\n", df.describe())

# ===============================
# 2. Per-Province Summary
# ===============================
variables = [
    "Dengue_fever_rates",
    "Total_Evaporation", "Total_Rainfall", "Max_Daily_Rainfall", "n_raining_days",
    "Average_temperature", "Max_Average_Temperature", "Min_Average_Temperature",
    "Max_Asolute_Temperature", "Min_Asolute_Temperature",
    "Average_Humidity", "Min_Humudity", "n_hours_sunshine"
]

province_summary = df.groupby("province").agg(
    {var: ["min", "max", "mean", "count"] for var in variables} |
    {"year_month": ["min", "max"]}
)

province_summary.to_csv(os.path.join(output_dir, "province_summary.csv"))

missing_per_province = df.groupby("province")[variables].apply(lambda x: x.isna().sum())

# Save to CSV
missing_per_province.to_csv(os.path.join(output_dir, "missing_per_province.csv"))

