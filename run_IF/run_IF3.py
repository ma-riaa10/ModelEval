import os
import pandas as pd
from val_IF.LSTM_IF_val import train_and_evaluate_lstm

# Load your dataset
df = pd.read_csv("../DF_csv/cleaned_IF.csv")

# Provinces
all_provinces = df["province"].unique()

# Directory to save results
save_dir = "../results_IF/results_lstm"
os.makedirs(save_dir, exist_ok=True)



all_metrics = []

for prov in all_provinces:
    province_data = df[df["province"] == prov].reset_index(drop=True)
    configs = type(
            "Config", (), {
                "seq_len": 12,
                "pred_len": 1,
                "e_layers": 1,       # number of LSTM layers
                "d_model": 64,  # hidden size
                "dropout": 0.2,
                "enc_in": len([c for c in province_data.columns if c not in ["year_month", "province"]])
            }
        )()

    metrics_df = train_and_evaluate_lstm(
            province_df=province_data,
            seq_len=configs.seq_len,
            pred_len=configs.pred_len,
            batch_size=8,
            lr=0.001,
            epochs=50,
            early_stop_patience=10,
            save_dir=os.path.join(save_dir, prov),  # separate dir per setting
            d_model=configs.d_model,
            e_layers=configs.e_layers,
            dropout=configs.dropout,
            enc_in=configs.enc_in
        )


    all_metrics.append(metrics_df)

# Combine all metrics into one big table
all_metrics_df = pd.concat(all_metrics, ignore_index=True)



# Save both files
all_metrics_df.to_csv(os.path.join(save_dir, "all_metrics.csv"), index=False)
print(f"   - Full results: {os.path.join(save_dir, 'all_metrics.csv')}")

