import pandas as pd
import os
from glob import glob



# Paths to your result directories
model_dirs = {
    "Linear": "./results_IF/results_linear/all_linear_metrics.csv",
    "RLinear": "./results_IF/results_rlinear/all_province_metrics.csv",
    "LSTM": "./results_IF/results_lstm/all_metrics.csv",
    "MLP": "./results_IF/results_mlp/all_provinces_metrics.csv",
    "Transformer": "./results_IF/results_transformer/all_provinces_metrics.csv",
    "PatchTST": "./results_IF/results_patchtst/all_provinces_metrics.csv",
    "SCINet": "./results_IF/results_scinet/all_provinces_metrics.csv"
}

all_dfs = []

for model, filepath in model_dirs.items():
    if os.path.exists(filepath):
        df = pd.read_csv(filepath)
        df["Model"] = model   # Add model column
        all_dfs.append(df)
    else:
        print(f"⚠️ File not found: {filepath}")

# Concatenate into one big dataframe
combined_df = pd.concat(all_dfs, ignore_index=True)

# Save to CSV
combined_df.to_csv("all_models_metrics_IF.csv", index=False)

print("✅ Combined file saved as all_models_metrics.csv")
