# run_mlp.py
import pandas as pd
from types import SimpleNamespace
from val_IF.MLP_IF_val import train_and_evaluate_mlp  # Import the MLP training function
import os

# ------------------------
# Load dataset
# ------------------------
df = pd.read_csv("../DF_csv/cleaned_IF.csv")
all_provinces = df["province"].unique()
save_dir = "../results_IF/results_mlp"
os.makedirs(save_dir, exist_ok=True)

all_metrics = []

# ------------------------
# Loop through provinces
# ------------------------
for prov in all_provinces:
    province_data = df[df["province"] == prov].reset_index(drop=True)
    print(f"\nTraining province: {prov}")

    # ------------------------
    # Configs - Adjusted for MLP
    # ------------------------
    # run_mlp.py (updated config)
    configs = SimpleNamespace(
        seq_len=1,  # Using only current time step
        pred_len=1,
        d_model=64,  # Hidden layer size
        dropout=0.2,
        enc_in=len([c for c in province_data.columns if c not in ["Influenza_rates", "year_month", "province"]]),
        # Training parameters
        batch_size=8,
        lr=0.001,
        epochs=50,
        early_stop_patience=10
    )

    # ------------------------
    # Train & evaluate
    # ------------------------
    metrics_df = train_and_evaluate_mlp(
        configs,
        province_df=province_data,
        batch_size=configs.batch_size,
        lr=configs.lr,
        epochs=configs.epochs,
        early_stop_patience=configs.early_stop_patience,
        save_dir=os.path.join(save_dir, prov),
        d_model=configs.d_model,
        dropout=configs.dropout,
        enc_in=configs.enc_in,
        pred_len=configs.pred_len,
        seq_len=configs.seq_len,
        ch_ind=False
    )

    # Store metrics
    metrics_df["province"] = prov
    all_metrics.append(metrics_df)

    # Save individual province metrics
    metrics_df.to_csv(os.path.join(save_dir, prov, f"{prov}_mlp_metrics.csv"), index=False)

# ------------------------
# Combine metrics across all provinces
# ------------------------
all_metrics_df = pd.concat(all_metrics, ignore_index=True)
all_metrics_df.to_csv(os.path.join(save_dir, "all_provinces_metrics.csv"), index=False)
print("\nAll provinces trained. Metrics combined in 'all_provinces_metrics.csv'.")

