import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load combined metrics file
df = pd.read_csv("all_models_metrics_IF.csv")

# Ensure consistent model order
model_order = ["Linear", "RLinear", "LSTM", "Transformer", "MLP", "PatchTST", "SCINet"]
df["Model"] = pd.Categorical(df["Model"], categories=model_order, ordered=True)

# -------------------------------
# 1. Heatmap: Test MAE per city per model
# -------------------------------
# Pivot table: rows=cities, columns=models, values=Test_MAE
heatmap_data = df.pivot(index="province", columns="Model", values="Test_RMSE")

plt.figure(figsize=(12, 10))
sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="coolwarm", cbar_kws={'label': 'Test RMSE'})
plt.title("Heatmap of Test RMSE per City per Model")
plt.xlabel("Model")
plt.ylabel("City")
plt.tight_layout()
plt.savefig("./results_IF/processed_results/heatmap_test_rmse.png", dpi=300)
plt.close()