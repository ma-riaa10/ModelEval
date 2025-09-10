# train_evaluate_lstm.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from Models.LSTM import LSTM  # your LSTM model file

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_sequences(data, seq_len, pred_len, target_index):
    X, y = [], []
    for i in range(len(data) - seq_len - pred_len + 1):
        X.append(data[i:i + seq_len, :])
        y.append(data[i + seq_len:i + seq_len + pred_len, target_index])
    return np.array(X), np.array(y)


def train_and_evaluate_lstm(
        province_df,
        seq_len=12,
        pred_len=1,
        batch_size=8,
        lr=0.001,
        epochs=50,
        early_stop_patience=10,
        save_dir="results_lstm",
        d_model=32,
        e_layers=1,
        dropout=0.1,
        enc_in=13
):
    os.makedirs(save_dir, exist_ok=True)

    # 1. Scale data
    feature_cols = [c for c in province_df.columns if c not in ["Dengue_fever_rates", "province", "year_month"]]
    target_col = "Dengue_fever_rates"
    data = province_df[feature_cols + [target_col]].values
    target_index = len(feature_cols)

    # normalize features
    data_min = data.min(axis=0)
    data_max = data.max(axis=0)
    scaled_data = (data - data_min) / (data_max - data_min + 1e-8)

    # 2. Train/val/test split (70/15/15 with overlap)
    n = len(scaled_data)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_data = scaled_data[:train_end]
    val_data = scaled_data[train_end - seq_len:val_end]  # overlap
    test_data = scaled_data[val_end - seq_len:]

    # 3. Create sequences
    X_train, y_train = create_sequences(train_data, seq_len, pred_len, target_index)
    X_val, y_val = create_sequences(val_data, seq_len, pred_len, target_index)
    X_test, y_test = create_sequences(test_data, seq_len, pred_len, target_index)

    # 4. Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).to(device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).to(device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).to(device)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)

    # 5. Config class for LSTM
    configs = type('Config', (), {})()
    configs.seq_len = seq_len
    configs.pred_len = pred_len
    configs.d_model = d_model
    configs.e_layers = e_layers
    configs.dropout = dropout
    configs.enc_in = enc_in

    # 6. Model, loss, optimizer
    model = LSTM(configs).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 7. Training loop with early stopping (unchanged except val_loss added)
    best_loss = float('inf')
    patience_counter = 0
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb).squeeze(-1)
            loss = criterion(pred.squeeze(-1), yb.squeeze(-1))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        epoch_loss /= len(train_loader)

        # validation loss
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t).squeeze(-1)
            val_loss = criterion(val_pred, y_val_t.squeeze(-1)).item()

        train_losses.append(epoch_loss)
        val_losses.append(val_loss)

        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(save_dir, f"{province_df['province'][0]}_best_lstm.pth"))
        else:
            patience_counter += 1

        if patience_counter >= early_stop_patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    # 8. Load best model and predict
    model.load_state_dict(torch.load(os.path.join(save_dir, f"{province_df['province'][0]}_best_lstm.pth")))
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_t).cpu().numpy().squeeze()
        y_val_pred = model(X_val_t).cpu().numpy().squeeze()

    # 9. Inverse scaling
    y_pred_orig = y_pred * (data_max[target_index] - data_min[target_index]) + data_min[target_index]
    y_test_orig = y_test * (data_max[target_index] - data_min[target_index]) + data_min[target_index]

    y_val_pred_orig = y_val_pred * (data_max[target_index] - data_min[target_index]) + data_min[target_index]
    y_val_orig = y_val * (data_max[target_index] - data_min[target_index]) + data_min[target_index]

    # 10. Metrics
    mae_test = np.mean(np.abs(y_pred_orig - y_test_orig))
    mse_test = np.mean((y_pred_orig - y_test_orig) ** 2)
    rmse_test = np.sqrt(mse_test)

    mae_val = np.mean(np.abs(y_val_pred_orig - y_val_orig))
    mse_val = np.mean((y_val_pred_orig - y_val_orig) ** 2)
    rmse_val = np.sqrt(mse_val)

    metrics_df = pd.DataFrame([{
        "province": province_df['province'][0],
        "Val_MAE": mae_val,
        "Val_MSE": mse_val,
        "Val_RMSE": rmse_val,
        "Test_MAE": mae_test,
        "Test_MSE": mse_test,
        "Test_RMSE": rmse_test
    }])

    # Plot results
    plt.figure(figsize=(15, 10))

    # 1. Test predictions
    plt.subplot(2, 1, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title(f"Train vs Val Loss - {province_df['province'][0]}")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Best epoch line
    best_epoch = np.argmin(val_losses) + 1
    plt.axvline(x=best_epoch, color='r', linestyle='--', alpha=0.7, label=f"Best Epoch: {best_epoch}")
    plt.legend()
    plt.tight_layout()


    # 11b. Predictions plot
    plt.subplot(2, 1, 2)
    plt.plot(province_df["year_month"].iloc[val_end:], y_test_orig, label="Actual", marker='o')
    plt.plot(province_df["year_month"].iloc[val_end:], y_pred_orig, label="Predicted", marker='x')
    plt.xlabel("Date")
    plt.ylabel("Dengue Fever Rates")
    plt.title(f"LSTM Predictions - {province_df['province'][0]}")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{province_df['province'][0]}_lstm_results.png"))
    plt.close()

    # Save metrics
    metrics_df.to_csv(os.path.join(save_dir, f"{province_df['province'][0]}_lstm_metrics.csv"), index=False)

    return metrics_df
