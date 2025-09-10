import pandas as pd
from types import SimpleNamespace
from val_IF.RLinear_IF_val import train_and_evaluate_rlinear
import os

# Load dataset
df = pd.read_csv("C:/Users/jelje/OneDrive - Queen's University Belfast/ModelEval//DF_csv/cleaned_IF.csv")
all_provinces = df["province"].unique()
save_dir = "./results_IF/results_rlinear2"
os.makedirs(save_dir, exist_ok=True)

all_metrics = []
all_histories = []


for prov in all_provinces:
    province_data = df[df["province"] == prov].reset_index(drop=True)
    print(f"\nTraining province: {prov}")


    # Configs
    configs = SimpleNamespace(
        seq_len=12,
        pred_len=1,
        batch_size=8,
        lr=0.001,
        epochs=50,
        early_stop_patience=10,
    )

    # Train & evaluate
    metrics_df,history_df = train_and_evaluate_rlinear(
        province_df=province_data,
        seq_len=configs.seq_len,
        pred_len=configs.pred_len,
        batch_size=configs.batch_size,
        lr=configs.lr,
        epochs=configs.epochs,
        early_stop_patience=configs.early_stop_patience,
        save_dir=os.path.join(save_dir, prov),
    )

    all_metrics.append(metrics_df)
    all_histories.append(history_df)

# Combine metrics
all_metrics_df = pd.concat(all_metrics, ignore_index=True)
all_histories_df = pd.concat(all_histories, ignore_index=True)

all_metrics_df.to_csv("all_province_metrics.csv", index=False)
all_histories_df.to_csv("all_province_training_histories.csv", index=False)
print("\nTraining complete. Metrics saved.")
