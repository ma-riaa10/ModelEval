import numpy as np


def RSE(pred, true):
    pred, true = _reshape_for_metrics(pred, true)
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    pred, true = _reshape_for_metrics(pred, true)
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    pred, true = _reshape_for_metrics(pred, true)
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    pred, true = _reshape_for_metrics(pred, true)
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    pred, true = _reshape_for_metrics(pred, true)
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    pred, true = _reshape_for_metrics(pred, true)
    return np.mean(np.abs((pred - true) / true))


def MSPE(pred, true):
    pred, true = _reshape_for_metrics(pred, true)
    return np.mean(np.square((pred - true) / true))


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)

    return mae, mse, rmse, mape, mspe

def _reshape_for_metrics(pred, true):
    """Reshape inputs to compatible shapes for metric calculation"""
    # Flatten all dimensions except the first (batch)
    pred = pred.reshape(pred.shape[0], -1)
    true = true.reshape(true.shape[0], -1)
    return pred, true

