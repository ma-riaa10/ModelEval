import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load your averages file with mean and std
df = pd.read_csv("./results_IF/processed_results/avg_std_metrics_per_model.csv")

# Ensure models are ordered consistently
model_order = ["Linear","RLinear","LSTM","Transformer", "MLP","PatchTST","SCINet"]
df = df.set_index("Model").loc[model_order].reset_index()

# Prepare bar positions
x = np.arange(len(df))
width = 0.35

# Clip lower error bar at 0
val_lower = np.minimum(df["Val_RMSE_std"], df["Val_RMSE_mean"])
test_lower = np.minimum(df["Test_RMSE_std"], df["Test_RMSE_mean"])

# Plot
fig, ax = plt.subplots(figsize=(12,6))
ax.bar(x - width/2, df["Val_RMSE_mean"], width,
       yerr=[val_lower, df["Val_RMSE_std"]], capsize=5, label="Val RMSE", color='skyblue')
ax.bar(x + width/2, df["Test_RMSE_mean"], width,
       yerr=[test_lower, df["Test_RMSE_std"]], capsize=5, label="Test RMSE", color='orange')

ax.set_xticks(x)
ax.set_xticklabels(df["Model"])
ax.set_xlabel("Model")
ax.set_ylabel("RMSE")
ax.set_title("Average RMSE per Model Across All Provinces")
ax.legend()
plt.tight_layout()
plt.savefig("./results_IF/processed_results/avg_rmse_bar_with_error.png", dpi=300)
plt.show()
