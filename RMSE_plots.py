import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import os

save_dir = "./results_IF/processed_results"
os.makedirs(save_dir, exist_ok=True)

results = pd.read_csv("./all_models_metrics_IF.csv")
results_df = pd.DataFrame(results)

#RMSE per model per province
plt.figure(figsize=(14, 6))
sns.barplot(data=results_df, x="province", y="Test_RMSE", hue="Model")
plt.title("RMSE per Model per Province")
plt.xticks(rotation=45)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "RMSE_model_province.png"))
plt.show()


