import pandas as pd
from types import SimpleNamespace
from val_IF.PatchTST_IF_val import train_and_evaluate_patchtst
import os

# Load dataset
df = pd.read_csv("../DF_csv/cleaned_IF.csv")
all_provinces = df["province"].unique()
save_dir = "../results_IF/results_patchtst"
os.makedirs(save_dir, exist_ok=True)

all_metrics = []

for prov in all_provinces:
    province_data = df[df["province"] == prov].reset_index(drop=True)
    print(f"\nTraining province: {prov}")

    # Configs - PatchTST specific
    configs = SimpleNamespace(
        seq_len=36,  # Longer sequence for patching
        pred_len=1,
        batch_size=8,
        lr=0.0001,
        epochs=100,
        early_stop_patience=15,
        d_model=64,
        n_heads=4,
        e_layers=2,
        d_ff=256,
        dropout=0.1,
        activation='gelu',
        patch_len=8,  # Patch length
        stride=4,  # Stride between patches
        task_name='long_term_forecast'
    )

    # Train & evaluate
    metrics_df = train_and_evaluate_patchtst(
        province_df=province_data,
        seq_len=configs.seq_len,
        pred_len=configs.pred_len,
        batch_size=configs.batch_size,
        lr=configs.lr,
        epochs=configs.epochs,
        early_stop_patience=configs.early_stop_patience,
        save_dir=os.path.join(save_dir, prov),
        d_model=configs.d_model,
        n_heads=configs.n_heads,
        e_layers=configs.e_layers,
        d_ff=configs.d_ff,
        dropout=configs.dropout,
        activation=configs.activation,
        patch_len=configs.patch_len,
        stride=configs.stride,
        task_name=configs.task_name
    )

    metrics_df["province"] = prov
    all_metrics.append(metrics_df)

# Combine metrics
all_metrics_df = pd.concat(all_metrics, ignore_index=True)
all_metrics_df.to_csv(os.path.join(save_dir, "all_provinces_metrics.csv"), index=False)
print("\nTraining complete. Metrics saved.")