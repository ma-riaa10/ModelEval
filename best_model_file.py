import pandas as pd
import os


df = pd.read_csv("all_models_metrics_IF.csv")
save_dir = "./results_IF/processed_results"

best_models = df.loc[df.groupby("province")["Test_RMSE"].idxmin()]

best_models.to_csv(os.path.join(save_dir, "best_models.csv"))