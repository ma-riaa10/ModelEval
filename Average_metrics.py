import pandas as pd

# Load your combined file
df = pd.read_csv("all_models_metrics_IF.csv.csv")

# Group by model and calculate mean of metrics
avg_metrics = df.groupby("Model")[["Val_MAE","Val_MSE",	"Val_RMSE",	"Test_MAE",	"Test_MSE",	"Test_RMSE"]].mean().reset_index()

# Save to new CSV
avg_metrics.to_csv("./results_IF/processed_results/avg_metrics_per_model.csv", index=False)

print("✅ Saved average metrics per model to avg_metrics_per_model.csv")
