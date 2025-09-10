import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Load your combined metrics file
df = pd.read_csv("all_models_metrics_IF.csv")

# Ensure models are ordered consistently
model_order = ["Linear","RLinear", "LSTM","MLP", "Transformer", "PatchTST","SCINet"]
df["Model"] = pd.Categorical(df["Model"], categories=model_order, ordered=True)

# -------------------------------
# 2. Boxplot comparing Val vs Test RMSE across models
# -------------------------------
# Melt into long format for seaborn
df_melt = df.melt(
    id_vars=["province", "Model"],
    value_vars=["Val_RMSE", "Test_RMSE"],
    var_name="Metric",
    value_name="RMSE"
)

plt.figure(figsize=(12, 6))
sns.boxplot(data=df_melt, x="Model", y="RMSE", hue="Metric", order=model_order)
plt.xlabel("Model")
plt.ylabel("RMSE")
plt.title("Validation vs Test RMSE Across Models (All Provinces)")
plt.legend(title="Metric", loc="upper right")
plt.tight_layout()
plt.savefig("./results_IF/processed_results/val_vs_test_rmse_boxplot.png", dpi=300)
plt.close()