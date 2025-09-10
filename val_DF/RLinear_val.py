import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from Models.RLinear import RLinear

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# 1. Create sequences function
# -----------------------------
def create_sequences(data, seq_len, pred_len, target_index):
    X, y = [], []
    for i in range(len(data) - seq_len - pred_len + 1):
        X.append(data[i:i + seq_len])
        y.append(data[i + seq_len:i + seq_len + pred_len, target_index])
    return np.array(X), np.array(y)

# -----------------------------
# 2. Train and evaluate function
# -----------------------------
def train_and_evaluate_rlinear(province_df,
                               seq_len=12,
                               pred_len=1,
                               batch_size=8,
                               lr=0.001,
                               epochs=50,
                               early_stop_patience=10,
                               save_dir="results_rlinear"):
    os.makedirs(save_dir, exist_ok=True)

    # Prepare data
    feature_cols = [c for c in province_df.columns if c not in ["Dengue_fever_rates", "province", "year_month"]]
    target_col = "Dengue_fever_rates"
    data = province_df[feature_cols + [target_col]].values
    target_index = len(feature_cols)

    # Min-Max scaling
    data_min = data.min(axis=0)
    data_max = data.max(axis=0)
    scaled_data = (data - data_min) / (data_max - data_min + 1e-8)

    # Train/val/test split first (temporal)
    n = len(scaled_data)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_data = scaled_data[:train_end]
    val_data = scaled_data[train_end - seq_len:val_end]  # overlap
    test_data = scaled_data[val_end - seq_len:]

    # Create sequences for each split
    X_train, y_train = create_sequences(train_data, seq_len, pred_len, target_index)
    X_val, y_val = create_sequences(val_data, seq_len, pred_len, target_index)
    X_test, y_test = create_sequences(test_data, seq_len, pred_len, target_index)

    print(f"Data split: {len(X_train)} train, {len(X_val)} val, {len(X_test)} test sequences")

    # Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).to(device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).to(device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).to(device)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=batch_size, shuffle=False)

    # Model configuration
    class Config:
        def __init__(self):
            self.seq_len = seq_len
            self.pred_len = pred_len
            self.enc_in = len(feature_cols) + 1

    configs = Config()
    model = RLinear(configs, num_previous_layers=0).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Training loop with validation
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        train_epoch_loss = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)[:, :, -1]
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            train_epoch_loss += loss.item()
        train_epoch_loss /= len(train_loader)
        train_losses.append(train_epoch_loss)

        # Validation
        model.eval()
        val_epoch_loss = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                pred = model(xb)[:, :, -1]
                loss = criterion(pred, yb)
                val_epoch_loss += loss.item()
        val_epoch_loss /= len(val_loader)
        val_losses.append(val_epoch_loss)

        # Early stopping
        if val_epoch_loss < best_val_loss:
            best_val_loss = val_epoch_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(save_dir, f"{province_df['province'][0]}_best_rlinear.pth"))
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    # Load best model and evaluate on test
    model.load_state_dict(torch.load(os.path.join(save_dir, f"{province_df['province'][0]}_best_rlinear.pth")))
    model.eval()
    with torch.no_grad():
        y_test_pred = model(X_test_t)[:, :, -1].cpu().numpy()
        y_val_pred = model(X_val_t)[:, :, -1].cpu().numpy()

    # Inverse scaling
    scale_factor = data_max[target_index] - data_min[target_index]
    y_test_pred_orig = y_test_pred * scale_factor + data_min[target_index]
    y_test_orig = y_test * scale_factor + data_min[target_index]
    y_val_pred_orig = y_val_pred * scale_factor + data_min[target_index]
    y_val_orig = y_val * scale_factor + data_min[target_index]

    # Metrics
    def calculate_metrics(y_true, y_pred):
        mae = np.mean(np.abs(y_pred - y_true))
        mse = np.mean((y_pred - y_true) ** 2)
        rmse = np.sqrt(mse)
        return mae, mse, rmse

    val_mae, val_mse, val_rmse = calculate_metrics(y_val_orig, y_val_pred_orig)
    test_mae, test_mse, test_rmse = calculate_metrics(y_test_orig, y_test_pred_orig)

    metrics_df = pd.DataFrame([{
        "province": province_df['province'][0],
        "Val_MAE": val_mae,
        "Val_MSE": val_mse,
        "Val_RMSE": val_rmse,
        "Test_MAE": test_mae,
        "Test_MSE": test_mse,
        "Test_RMSE": test_rmse,
        "Best_Val_Loss": best_val_loss
    }])

    # -----------------------------
    # Plotting test predictions
    # -----------------------------
    plt.figure(figsize=(15, 10))

    # Get dates for test set
    test_start_idx = len(train_data) + len(val_data) - seq_len
    test_dates = province_df["year_month"].iloc[test_start_idx:test_start_idx + len(y_test_orig)]

    # Test predictions plot
    plt.subplot(2, 1, 1)
    plt.plot(test_dates, y_test_orig.squeeze(), label="Actual", marker='o', markersize=3)
    plt.plot(test_dates, y_test_pred_orig.squeeze(), label="Predicted", marker='x', markersize=3)
    plt.xlabel("Date")
    plt.ylabel("Dengue Fever Rates")
    plt.title(f"RLinear Test Predictions - {province_df['province'][0]}")
    plt.legend()
    plt.xticks(rotation=45)

    # Training vs Validation Loss
    plt.subplot(2, 1, 2)
    plt.plot(range(1, len(train_losses)+1), train_losses, label="Training Loss", linewidth=2)
    plt.plot(range(1, len(val_losses)+1), val_losses, label="Validation Loss", linewidth=2)
    best_epoch = np.argmin(val_losses) + 1
    plt.axvline(best_epoch, color='r', linestyle='--', alpha=0.7, label=f"Best Epoch: {best_epoch}")
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.title(f"Training vs Validation Loss - {province_df['province'][0]}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{province_df['province'][0]}_rlinear_results.png"))
    plt.close()

    # Save training history
    history_df = pd.DataFrame({
        "epoch": range(1, len(train_losses)+1),
        "train_loss": train_losses,
        "val_loss": val_losses
    })
    history_df.to_csv(os.path.join(save_dir, f"{province_df['province'][0]}_training_history.csv"), index=False)
    metrics_df.to_csv(os.path.join(save_dir, f"{province_df['province'][0]}_rlinear_metrics.csv"), index=False)

    return metrics_df, history_df
