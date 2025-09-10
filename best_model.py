import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


df = pd.read_csv("all_models_metrics_IF.csv")
save_dir = "./results_IF/processed_results"

best_models = df.loc[df.groupby("province")["Test_RMSE"].idxmin()]


plt.figure(figsize=(10, 6))
sns.countplot(data=best_models, x="Model", order=best_models["Model"].value_counts().index, color="skyblue")
plt.xticks(rotation=90)
plt.title("Most Frequently Best Performing Model- Influenza")
plt.ylabel("Number of Provinces")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "Best_Performing_model.png"))
plt.show()