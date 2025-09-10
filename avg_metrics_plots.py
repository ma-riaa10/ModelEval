import pandas as pd
import matplotlib.pyplot as plt
import os

# Load the averaged metrics file
avg_metrics = pd.read_csv("./results_DF/processed_results/avg_metrics_per_model.csv")

save_dir = "./results_DF/processed_results"

# --- Bar chart for RMSE ---
plt.figure(figsize=(8,5))
plt.bar(avg_metrics["Model"], avg_metrics["RMSE"])
plt.title("Average RMSE per Model (55 Provinces)")
plt.xlabel("Model")
plt.ylabel("Average RMSE")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "Avg_RMSE.png"))
plt.show()

# --- Bar chart for MAE ---
plt.figure(figsize=(8,5))
plt.bar(avg_metrics["Model"], avg_metrics["MAE"], color="orange")
plt.title("Average MAE per Model (55 Provinces)")
plt.xlabel("Model")
plt.ylabel("Average MAE")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "Avg_MAE.png"))
plt.show()

# --- Bar chart for MSE ---
plt.figure(figsize=(8,5))
plt.bar(avg_metrics["Model"], avg_metrics["MSE"], color="green")
plt.title("Average MSE per Model (55 Provinces)")
plt.xlabel("Model")
plt.ylabel("Average MSE")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "Avg_MSE.png"))
plt.show()
