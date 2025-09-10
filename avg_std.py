import pandas as pd

# Load your combined file
df = pd.read_csv("all_models_metrics_IF.csv")

# Group by model and calculate mean and std for metrics
agg_metrics = df.groupby("Model")[["Val_MAE","Val_MSE","Val_RMSE","Test_MAE","Test_MSE","Test_RMSE"]].agg(['mean', 'std'])

# Flatten MultiIndex columns
agg_metrics.columns = [f"{metric}_{stat}" for metric, stat in agg_metrics.columns]

# Reset index to make 'Model' a column
agg_metrics = agg_metrics.reset_index()

# Save to new CSV
agg_metrics.to_csv("./results_IF/processed_results/avg_std_metrics_per_model.csv", index=False)

print("✅ Saved average + std metrics per model to avg_std_metrics_per_model.csv")
