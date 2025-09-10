# train_linear_subset.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from Models.Linear import Linear  # your Linear model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_sequences(data, seq_len, pred_len, target_index):
    X, y = [], []
    for i in range(len(data) - seq_len - pred_len + 1):
        X.append(data[i:i + seq_len, :])
        y.append(data[i + seq_len:i + seq_len + pred_len, target_index])
    return np.array(X), np.array(y)


def train_and_evaluate_linear(province_df, seq_len=12, pred_len=1,
                              batch_size=8, lr=0.001, epochs=50,
                              early_stop_patience=10, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)

    # Features/target
    feature_cols = [c for c in province_df.columns if c not in ["province", "year_month", "Influenza_rates"]]
    target_col = "Influenza_rates"

    # Scaling
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(province_df[feature_cols + [target_col]])
    target_index = len(feature_cols)

    # Train/Val/Test split
    n = len(scaled_data)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    train_data = scaled_data[:train_end]
    val_data = scaled_data[train_end - seq_len:val_end]  # include seq_len overlap
    test_data = scaled_data[val_end - seq_len:]

    # Sequences
    X_train, y_train = create_sequences(train_data, seq_len, pred_len, target_index)
    X_val, y_val = create_sequences(val_data, seq_len, pred_len, target_index)
    X_test, y_test = create_sequences(test_data, seq_len, pred_len, target_index)

    # Tensors
    X_train_t, y_train_t = torch.tensor(X_train, dtype=torch.float32).to(device), torch.tensor(y_train,
                                                                                               dtype=torch.float32).to(
        device)
    X_val_t, y_val_t = torch.tensor(X_val, dtype=torch.float32).to(device), torch.tensor(y_val, dtype=torch.float32).to(
        device)
    X_test_t, y_test_t = torch.tensor(X_test, dtype=torch.float32).to(device), torch.tensor(y_test,
                                                                                            dtype=torch.float32).to(
        device)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=batch_size, shuffle=False)

    # Model
    configs = type('Config', (), {'seq_len': seq_len, 'pred_len': pred_len})()
    model = Linear(configs).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Training with early stopping on validation
    best_val_loss = float('inf')
    patience_counter = 0
    province_name = province_df['province'].iloc[0]
    best_model_path = os.path.join(save_dir, f"{province_name}_linear_best.pth")

    # Track losses for plotting
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        # Training
        model.train()
        epoch_loss = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb).squeeze(-1)
            loss = criterion(pred, yb.view(-1))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        epoch_loss /= len(train_loader)
        train_losses.append(epoch_loss)

        # Validation
        model.eval()
        val_epoch_loss = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                pred = model(xb).squeeze(-1)
                loss = criterion(pred, yb.view(-1))
                val_epoch_loss += loss.item()
        val_epoch_loss /= len(val_loader)
        val_losses.append(val_epoch_loss)

        print(f'Epoch {epoch + 1}/{epochs}, Train Loss: {epoch_loss:.4f}, Val Loss: {val_epoch_loss:.4f}')

        if val_epoch_loss < best_val_loss:
            best_val_loss = val_epoch_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping at epoch {epoch + 1} for {province_name}")
                break

    # Load best model and predict on test
    model.load_state_dict(torch.load(best_model_path))
    model.eval()

    with torch.no_grad():
        # Test predictions
        y_pred_test = model(X_test_t).cpu().numpy().squeeze()
        # Validation predictions
        y_pred_val = model(X_val_t).cpu().numpy().squeeze()

    # Inverse scale
    y_pred_test_orig = y_pred_test * (scaler.data_max_[target_index] - scaler.data_min_[target_index]) + \
                       scaler.data_min_[target_index]
    y_test_orig = y_test * (scaler.data_max_[target_index] - scaler.data_min_[target_index]) + scaler.data_min_[
        target_index]

    y_pred_val_orig = y_pred_val * (scaler.data_max_[target_index] - scaler.data_min_[target_index]) + scaler.data_min_[
        target_index]
    y_val_orig = y_val * (scaler.data_max_[target_index] - scaler.data_min_[target_index]) + scaler.data_min_[
        target_index]

    # Metrics function
    def compute_metrics(y_true, y_pred):
        mae = np.mean(np.abs(y_pred - y_true))
        mse = np.mean((y_pred - y_true) ** 2)
        rmse = np.sqrt(mse)
        return mae, mse, rmse

    # Compute metrics
    mae_test, mse_test, rmse_test = compute_metrics(y_test_orig, y_pred_test_orig)
    mae_val, mse_val, rmse_val = compute_metrics(y_val_orig, y_pred_val_orig)

    metrics_df = pd.DataFrame([{
        "province": province_name,
        "MAE_val": mae_val, "MSE_val": mse_val, "RMSE_val": rmse_val,
        "MAE_test": mae_test, "MSE_test": mse_test, "RMSE_test": rmse_test,
        "Best_Val_Loss": best_val_loss
    }])
    metrics_df.to_csv(os.path.join(save_dir, f"{province_name}_linear_metrics.csv"), index=False)

    # Create two plots: Test predictions and Training vs Validation Loss
    plt.figure(figsize=(15, 10))

    # Test predictions plot
    plt.subplot(2, 1, 1)
    # Take last len(y_test_orig) months for x-axis
    plt.plot(province_df["year_month"].iloc[-len(y_pred_test):], y_pred_test_orig, label="Predicted", marker='x')
    plt.plot(province_df["year_month"].iloc[-len(y_test_orig):], y_test_orig, label="Actual", marker='o')
    plt.xlabel("Date")
    plt.ylabel("Influenza rates")
    plt.title(f"Linear Test Predictions - {province_name}")
    plt.legend()
    plt.xticks(rotation=45)

    # Training vs Validation Loss plot
    plt.subplot(2, 1, 2)
    epochs_range = range(1, len(train_losses) + 1)
    plt.plot(epochs_range, train_losses, label='Training Loss', linewidth=2)
    plt.plot(epochs_range, val_losses, label='Validation Loss', linewidth=2)
    plt.xlabel('Epochs')
    plt.ylabel('MSE Loss')
    plt.title(f'Training vs Validation Loss - {province_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Mark the best validation loss point
    best_epoch = np.argmin(val_losses) + 1
    plt.axvline(x=best_epoch, color='r', linestyle='--', alpha=0.7, label=f'Best Epoch: {best_epoch}')
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{province_name}_linear_results.png"))
    plt.close()

    # Save training history
    history_df = pd.DataFrame({
        'epoch': range(1, len(train_losses) + 1),
        'train_loss': train_losses,
        'val_loss': val_losses
    })
    history_df.to_csv(os.path.join(save_dir, f"{province_name}_linear_training_history.csv"), index=False)

    return metrics_df, history_df