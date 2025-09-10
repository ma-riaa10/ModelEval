# train_evaluate_mlp_clean.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from Models.MLP import MLP  # Your MLP model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- Helper functions ---
def prepare_mlp_data(data, target_index):
    """Prepare data for MLP (using current time step features)."""
    X = data[:, :-1]  # all features except target
    y = data[:, target_index:target_index + 1]  # target (keep 2D for consistency)
    return X, y


def calculate_metrics(y_true, y_pred):
    mae = np.mean(np.abs(y_pred - y_true))
    mse = np.mean((y_pred - y_true) ** 2)
    rmse = np.sqrt(mse)
    return mae, mse, rmse


# --- Main training function ---
def train_and_evaluate_mlp(
        configs,
        province_df,
        batch_size=8,
        lr=0.001,
        epochs=50,
        early_stop_patience=10,
        save_dir="results_mlp",
        d_model=64,
        dropout=0.1,
        enc_in=13,
        val_split=0.15,
        **kwargs
):
    os.makedirs(save_dir, exist_ok=True)

    # 1. Prepare data
    feature_cols = [c for c in province_df.columns if c not in ["Dengue_fever_rates", "province", "year_month"]]
    target_col = "Dengue_fever_rates"
    data = province_df[feature_cols + [target_col]].values
    target_index = len(feature_cols)

    # 2. Normalize features
    data_min = data.min(axis=0)
    data_max = data.max(axis=0)
    scaled_data = (data - data_min) / (data_max - data_min + 1e-8)

    # 3. Train/val/test split
    n = len(scaled_data)
    train_end = int(n * (1 - val_split*2))  # ~70% train
    val_end = int(n * (1 - val_split))      # ~15% val

    train_data = scaled_data[:train_end]
    val_data = scaled_data[train_end:val_end]
    test_data = scaled_data[val_end:]

    # 4. Prepare MLP data
    X_train, y_train = prepare_mlp_data(train_data, target_index)
    X_val, y_val = prepare_mlp_data(val_data, target_index)
    X_test, y_test = prepare_mlp_data(test_data, target_index)

    # 5. Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1).to(device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(device)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=batch_size, shuffle=False)

    # 6. Initialize model
    model = MLP(configs).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 7. Training loop with validation
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        epoch_train_loss = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb, None, None, None)
            loss = criterion(pred.squeeze(), yb.squeeze())
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
        epoch_train_loss /= len(train_loader)
        train_losses.append(epoch_train_loss)

        # Validation
        model.eval()
        epoch_val_loss = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                pred = model(xb, None, None, None)
                val_loss = criterion(pred.squeeze(), yb.squeeze())
                epoch_val_loss += val_loss.item()
        epoch_val_loss /= len(val_loader)
        val_losses.append(epoch_val_loss)

        # Save best model
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(save_dir, f"{province_df['province'][0]}_best_mlp.pth"))
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    # 8. Load best model and predict
    model.load_state_dict(torch.load(os.path.join(save_dir, f"{province_df['province'][0]}_best_mlp.pth")))
    model.eval()
    with torch.no_grad():
        y_pred_val = model(X_val_t, None, None, None).cpu().numpy().squeeze()
        y_pred_test = model(X_test_t, None, None, None).cpu().numpy().squeeze()

    # 9. Inverse scaling
    scale_factor = data_max[target_index] - data_min[target_index]
    y_val_orig = y_val.squeeze() * scale_factor + data_min[target_index]
    y_pred_val_orig = y_pred_val * scale_factor + data_min[target_index]
    y_test_orig = y_test.squeeze() * scale_factor + data_min[target_index]
    y_pred_test_orig = y_pred_test * scale_factor + data_min[target_index]

    # 10. Metrics
    val_mae, val_mse, val_rmse = calculate_metrics(y_val_orig, y_pred_val_orig)
    test_mae, test_mse, test_rmse = calculate_metrics(y_test_orig, y_pred_test_orig)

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

    # 11. Plot predictions and training/validation loss
    plt.figure(figsize=(15, 10))

    # Test predictions subplot
    plt.subplot(2, 1, 1)
    test_dates = province_df["year_month"].iloc[-len(y_test_orig):]
    plt.plot(test_dates, y_test_orig, label="Actual", marker='o')
    plt.plot(test_dates, y_pred_test_orig, label="Predicted", marker='x')
    plt.xlabel("Date")
    plt.ylabel("Dengue Fever Rate")
    plt.title(f"MLP Test Predictions - {province_df['province'][0]}")
    plt.legend()
    plt.xticks(rotation=45)

    # Training vs Validation loss subplot
    plt.subplot(2, 1, 2)
    epochs_range = range(1, len(train_losses) + 1)
    plt.plot(epochs_range, train_losses, label="Training Loss", linewidth=2)
    plt.plot(epochs_range, val_losses, label="Validation Loss", linewidth=2)
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.title(f"Training vs Validation Loss - {province_df['province'][0]}")
    plt.legend()
    plt.grid(True, alpha=0.3)

    best_epoch = np.argmin(val_losses) + 1
    plt.axvline(x=best_epoch, color='r', linestyle='--', alpha=0.7, label=f"Best Epoch: {best_epoch}")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{province_df['province'][0]}_mlp_results.png"))
    plt.close()

    # Save metrics
    metrics_df.to_csv(os.path.join(save_dir, f"{province_df['province'][0]}_mlp_metrics.csv"), index=False)

    return metrics_df
