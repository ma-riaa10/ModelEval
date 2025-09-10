# run_scinet.py
import pandas as pd
from types import SimpleNamespace
from val_DF.SCINet_val import train_and_evaluate_scinet
import os

# Load dataset
df = pd.read_csv("./DF_csv/cleaned.csv")
all_provinces = df["province"].unique()
save_dir = "./results_SCINet"
os.makedirs(save_dir, exist_ok=True)

all_metrics = []

for prov in all_provinces:
    province_data = df[df["province"] == prov].reset_index(drop=True)
    print(f"\nTraining SCINet for province: {prov}")

    # Configs - SCINet specific parameters
    configs = SimpleNamespace(
        seq_len=12,               # Input sequence length
        pred_len=1,               # Prediction length
        batch_size=8,             # Batch size
        lr=0.001,                 # Learning rate
        epochs=50,                # Maximum training epochs
        early_stop_patience=10,   # Early stopping patience
        d_layers=1,               # Number of SCINet stacks (1 or 2)
        dropout=0.1,              # Dropout rate
        enc_in=13                 # Number of input features
    )

    # Train & evaluate - results will be saved automatically by train_evaluate_scinet
    metrics_df = train_and_evaluate_scinet(
        province_df=province_data,
        seq_len=configs.seq_len,
        pred_len=configs.pred_len,
        batch_size=configs.batch_size,
        lr=configs.lr,
        epochs=configs.epochs,
        early_stop_patience=configs.early_stop_patience,
        d_layers=configs.d_layers,
        dropout=configs.dropout,
        enc_in=configs.enc_in,
        save_dir=os.path.join(save_dir, prov)  # Province-specific subdirectory
    )

    # Add province name and collect metrics
    metrics_df["province"] = prov
    all_metrics.append(metrics_df)

# Combine and save all metrics
all_metrics_df = pd.concat(all_metrics, ignore_index=True)
all_metrics_df.to_csv(os.path.join(save_dir, "all_provinces_metrics.csv"), index=False)

# Print summary statistics
print("\nTraining complete. Summary statistics:")
print(all_metrics_df[['MAE', 'MSE', 'RMSE']].mean())
print(f"\nResults saved to: {save_dir}")