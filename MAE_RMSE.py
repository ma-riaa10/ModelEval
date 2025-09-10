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
heatmap_data = df.pivot(index="province", columns="Model", values="Test_MAE")

plt.figure(figsize=(12, 10))
sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="coolwarm", cbar_kws={'label': 'Test MAE'})
plt.title("Heatmap of Test MAE per City per Model")
plt.xlabel("Model")
plt.ylabel("City")
plt.tight_layout()
plt.savefig("./results_IF/processed_results/heatmap_test_mae.png", dpi=300)
plt.close()

# -------------------------------
# 2. Scatter plot: Test RMSE vs Test MAE for all cities
# -------------------------------
plt.figure(figsize=(12, 7))
sns.scatterplot(data=df, x="Test_MAE", y="Test_RMSE", hue="Model", style="Model", s=100, palette="tab10")

# Find top 3 RMSE cities overall (from any model, e.g., Linear)
top_cities = df[df["Model"]=="Linear"].nlargest(3, "Test_RMSE")["province"].tolist()

# Annotate these cities across all models
for city in top_cities:
    city_df = df[df["province"]==city]
    for _, row in city_df.iterrows():
        plt.text(row["Test_MAE"] + 0.2, row["Test_RMSE"] + 0.2, row["province"], fontsize=9)

plt.xlabel("Test MAE")
plt.ylabel("Test RMSE")
plt.title("Scatter Plot of Test RMSE vs Test MAE per City per Model\nTop 3 RMSE Cities Annotated Across All Models")
plt.grid(True, alpha=0.3)
plt.legend(title="Model", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig("./results_IF/processed_results/scatter_rmse_vs_mae_top3_per_model.png", dpi=300)
plt.close()