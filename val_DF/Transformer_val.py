# train_evaluate_transformer_split.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from Models.Transformer import Transformer  # Your Transformer model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_sequences(data, seq_len, pred_len, target_index):
    X, y = [], []
    for i in range(len(data) - seq_len - pred_len + 1):
        X.append(data[i:i + seq_len, :])
        y.append(data[i + seq_len:i + seq_len + pred_len, target_index])
    return np.array(X), np.array(y)

def train_and_evaluate_transformer(
        province_df,
        seq_len=12,
        pred_len=1,
        batch_size=8,
        lr=0.0001,
        epochs=100,
        early_stop_patience=15,
        save_dir="results_transformer",
        d_model=64,
        n_heads=4,
        e_layers=2,
        d_layers=1,
        d_ff=256,
        dropout=0.1,
        activation='gelu',
        embed='fixed',
        freq='m',
        task_name='long_term_forecast'
):
    os.makedirs(save_dir, exist_ok=True)

    # 1. Prepare data
    feature_cols = [c for c in province_df.columns if c not in ["Dengue_fever_rates", "province", "year_month"]]
    target_col = "Dengue_fever_rates"
    data = province_df[feature_cols + [target_col]].values
    target_index = len(feature_cols)

    # Normalize
    data_min = data.min(axis=0)
    data_max = data.max(axis=0)
    scaled_data = (data - data_min) / (data_max - data_min + 1e-8)

    # 2. Create sequences
    X, y = create_sequences(scaled_data, seq_len, pred_len, target_index)

    # 3. Train/val/test split
    n = len(X)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    # Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).to(device).unsqueeze(-1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).to(device).unsqueeze(-1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).to(device).unsqueeze(-1)

    # Decoder inputs
    def make_dec_inp(X_enc, y_true):
        dec_inp = torch.zeros(y_true.shape[0], pred_len, X_enc.shape[-1]).to(device)
        dec_inp[:, 0, :] = X_enc[:, -1, :]
        return dec_inp

    dec_inp_train = make_dec_inp(X_train_t, y_train_t)
    dec_inp_val = make_dec_inp(X_val_t, y_val_t)
    dec_inp_test = make_dec_inp(X_test_t, y_test_t)

    train_loader = DataLoader(TensorDataset(X_train_t, dec_inp_train, y_train_t),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, dec_inp_val, y_val_t),
                            batch_size=batch_size, shuffle=False)

    # Config
    class Config:
        def __init__(self):
            self.task_name = task_name
            self.seq_len = seq_len
            self.pred_len = pred_len
            self.enc_in = len(feature_cols) + 1
            self.dec_in = len(feature_cols) + 1
            self.c_out = 1
            self.d_model = d_model
            self.n_heads = n_heads
            self.e_layers = e_layers
            self.d_layers = d_layers
            self.d_ff = d_ff
            self.dropout = dropout
            self.activation = activation
            self.embed = embed
            self.freq = freq
            self.factor = 3
            self.output_attention = False

    configs = Config()
    model = Transformer(configs).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)

    # Training
    best_loss = float('inf')
    patience_counter = 0
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        epoch_train_loss = 0
        for xb, dec_inp, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb, None, dec_inp, None)
            loss = criterion(pred.squeeze(), yb.squeeze())
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
        epoch_train_loss /= len(train_loader)

        # Validation loss
        model.eval()
        epoch_val_loss = 0
        with torch.no_grad():
            for xb, dec_inp, yb in val_loader:
                pred = model(xb, None, dec_inp, None)
                val_loss = criterion(pred.squeeze(), yb.squeeze())
                epoch_val_loss += val_loss.item()
        epoch_val_loss /= len(val_loader)

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        scheduler.step(epoch_val_loss)

        if epoch_val_loss < best_loss:
            best_loss = epoch_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(save_dir, f"{province_df['province'][0]}_best_transformer.pth"))
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Load best model
    model.load_state_dict(torch.load(os.path.join(save_dir, f"{province_df['province'][0]}_best_transformer.pth")))
    model.eval()

    # --- Predictions ---
    with torch.no_grad():
        # Test
        y_pred_test = model(X_test_t, None, dec_inp_test, None).cpu().numpy().squeeze()
        # Val
        y_pred_val = model(X_val_t, None, dec_inp_val, None).cpu().numpy().squeeze()

    # --- Inverse scaling ---
    # Test
    y_pred_test_orig = y_pred_test * (data_max[target_index] - data_min[target_index]) + data_min[target_index]
    y_test_orig = y_test * (data_max[target_index] - data_min[target_index]) + data_min[target_index]

    # Val
    y_pred_val_orig = y_pred_val * (data_max[target_index] - data_min[target_index]) + data_min[target_index]
    y_val_orig = y_val * (data_max[target_index] - data_min[target_index]) + data_min[target_index]

    # --- Metrics ---
    test_mae = np.mean(np.abs(y_pred_test_orig - y_test_orig))
    test_mse = np.mean((y_pred_test_orig - y_test_orig) ** 2)
    test_rmse = np.sqrt(test_mse)

    val_mae = np.mean(np.abs(y_pred_val_orig - y_val_orig))
    val_mse = np.mean((y_pred_val_orig - y_val_orig) ** 2)
    val_rmse = np.sqrt(val_mse)

    metrics_df = pd.DataFrame([{
        "province": province_df['province'][0],
        "Val_MAE": val_mae,
        "Val_MSE": val_mse,
        "Val_RMSE": val_rmse,
        "Test_MAE": test_mae,
        "Test_MSE": test_mse,
        "Test_RMSE": test_rmse
    }])

    # --- Plot results ---
    plt.figure(figsize=(15, 10))

    # 1. Test predictions
    plt.subplot(2, 1, 1)
    test_dates = province_df["year_month"].iloc[-len(y_test_orig):]
    plt.plot(test_dates, y_test_orig, label="Actual", marker='o')
    plt.plot(test_dates, y_pred_test_orig, label="Predicted", marker='x')
    plt.xlabel("Date")
    plt.ylabel("Dengue Fever Rate")
    plt.title(f"Transformer Test Predictions - {province_df['province'][0]}")
    plt.legend()
    plt.xticks(rotation=45)

    # 2. Training vs Validation Loss
    plt.subplot(2, 1, 2)
    epochs_range = range(1, len(train_losses) + 1)
    plt.plot(epochs_range, train_losses, label="Training Loss", linewidth=2)
    plt.plot(epochs_range, val_losses, label="Validation Loss", linewidth=2)
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.title(f"Training vs Validation Loss - {province_df['province'][0]}")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Mark best epoch
    best_epoch = np.argmin(val_losses) + 1
    plt.axvline(x=best_epoch, color='r', linestyle='--', alpha=0.7, label=f"Best Epoch: {best_epoch}")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{province_df['province'][0]}_transformer_results.png"))
    plt.close()

    # Save metrics
    metrics_df.to_csv(os.path.join(save_dir, f"{province_df['province'][0]}_transformer_metrics.csv"), index=False)

    return metrics_df
