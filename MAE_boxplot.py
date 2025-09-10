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
val_lower = np.minimum(df["Val_MAE_std"], df["Val_MAE_mean"])
test_lower = np.minimum(df["Test_MAE_std"], df["Test_MAE_mean"])

# Plot
fig, ax = plt.subplots(figsize=(12,6))
ax.bar(x - width/2, df["Val_MAE_mean"], width,
       yerr=[val_lower, df["Val_MAE_std"]], capsize=5, label="Val MAE", color='skyblue')
ax.bar(x + width/2, df["Test_MAE_mean"], width,
       yerr=[test_lower, df["Test_MAE_std"]], capsize=5, label="Test MAE", color='orange')

ax.set_xticks(x)
ax.set_xticklabels(df["Model"])
ax.set_xlabel("Model")
ax.set_ylabel("MAE")
ax.set_title("Average MAE per Model Across All Provinces")
ax.legend()
plt.tight_layout()
plt.savefig("./results_IF/processed_results/avg_mae_bar_with_error.png", dpi=300)
plt.show()
