import pandas as pd
import os
from val_IF.Linear_IF_val import train_and_evaluate_linear

df = pd.read_csv("../DF_csv/cleaned_IF.csv")
all_provinces = df["province"].unique()
save_dir = "../results_IF/results_linear"
os.makedirs(save_dir, exist_ok=True)
# NEW CODE:
all_metrics = []
all_histories = []

for prov in all_provinces:
    province_df = df[df['province'] == prov].copy()
    metrics_df, history_df = train_and_evaluate_linear(province_df,
        seq_len=12,
        pred_len=1,
        batch_size=8,
        lr=0.001,
        epochs=50,
        early_stop_patience=10,
        save_dir=save_dir)
    all_metrics.append(metrics_df)
    all_histories.append(history_df)

# Concatenate all metrics and histories
all_metrics_df = pd.concat(all_metrics, ignore_index=True)
all_histories_df = pd.concat(all_histories, ignore_index=True)

# Save the combined results
all_metrics_df.to_csv("all_linear_metrics.csv", index=False)
all_histories_df.to_csv("all_linear_training_histories.csv", index=False)
print("Linear model training complete for all provinces.")