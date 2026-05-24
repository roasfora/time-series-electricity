"""
utils.py
--------
Shared helper functions for the electricity load forecasting project.

This module centralises:
  - logging directory creation (one folder per run for TensorBoard)
  - Keras callbacks (EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard)
  - regression metrics (MAE, RMSE, MAPE)
  - experiment tracking helpers (append a row to experiments.csv)
  - simple matplotlib plots (loss curves, actual vs predicted)

Keeping all of this in one file means train.py, app.py and the notebooks
share the exact same behaviour — which is what makes the project
"production-style" instead of a pile of scripts.
"""

from __future__ import annotations

import os
import csv
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
)


# ----------------------------------------------------------------------
# Project paths
# ----------------------------------------------------------------------

# Anchor every relative path to the folder containing this file so the
# project behaves the same whether you run train.py, app.py or a notebook.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
LOGS_DIR = os.path.join(PROJECT_DIR, "logs")
MODELS_DIR = os.path.join(PROJECT_DIR, "saved_models")
EXPERIMENTS_CSV = os.path.join(PROJECT_DIR, "experiments.csv")


def ensure_dirs() -> None:
    """Create the standard project folders if they don't already exist."""
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


# ----------------------------------------------------------------------
# Run naming
# ----------------------------------------------------------------------

def make_run_name(model_type: str) -> str:
    """Return a unique, sortable run name like 'lstm_20260524_143015'."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{model_type}_{stamp}"


def get_log_dir(run_name: str) -> str:
    """Return a per-run TensorBoard log directory."""
    ensure_dirs()
    return os.path.join(LOGS_DIR, run_name)


def get_checkpoint_path(run_name: str) -> str:
    """Return a per-run path for the best-model checkpoint."""
    ensure_dirs()
    return os.path.join(MODELS_DIR, f"{run_name}.keras")


# ----------------------------------------------------------------------
# Callbacks
# ----------------------------------------------------------------------

def build_callbacks(run_name: str, patience: int = 5) -> list:
    """
    Build the standard set of Keras callbacks used for every run.

    - TensorBoard:        writes scalars + histograms to logs/<run_name>/
                          so you can compare runs side by side.
    - EarlyStopping:      stops training once val_loss stops improving;
                          prevents wasted epochs and overfitting.
    - ReduceLROnPlateau:  shrinks the learning rate when val_loss plateaus,
                          which often unlocks a few more decimals of accuracy.
    - ModelCheckpoint:    saves the best weights (lowest val_loss) so the
                          final evaluation uses the best model, not the
                          last (possibly overfit) one.
    """
    log_dir = get_log_dir(run_name)
    ckpt_path = get_checkpoint_path(run_name)

    return [
        TensorBoard(log_dir=log_dir, histogram_freq=1),
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, patience // 2),
            min_lr=1e-6,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=ckpt_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute MAE, RMSE and MAPE for forecasting.

    MAPE is masked: rows where |y_true| < 1e-8 are dropped before averaging,
    because dividing by ~0 produces a meaningless infinity that would
    dominate the mean.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    mask = np.abs(y_true) > 1e-8
    if mask.any():
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)
    else:
        mape = float("nan")

    return {"mae": mae, "rmse": rmse, "mape": mape}


# ----------------------------------------------------------------------
# Experiment tracking (experiments.csv)
# ----------------------------------------------------------------------

EXPERIMENT_FIELDS: List[str] = [
    "timestamp",
    "run_name",
    "model_type",
    "window_size",
    "epochs",
    "batch_size",
    "learning_rate",
    "num_series",
    "train_loss",
    "val_loss",
    "test_mae",
    "test_rmse",
    "test_mape",
    "log_dir",
    "checkpoint_path",
]


def log_experiment(row: Dict[str, object]) -> None:
    """
    Append one row to experiments.csv, creating the file (with header)
    on the first call. Missing fields are written as empty cells so the
    schema is always stable.
    """
    ensure_dirs()
    file_exists = os.path.exists(EXPERIMENTS_CSV)
    safe_row = {k: row.get(k, "") for k in EXPERIMENT_FIELDS}

    with open(EXPERIMENTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EXPERIMENT_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(safe_row)


def load_experiments() -> pd.DataFrame:
    """Load experiments.csv as a DataFrame (empty if the file doesn't exist)."""
    if not os.path.exists(EXPERIMENTS_CSV):
        return pd.DataFrame(columns=EXPERIMENT_FIELDS)
    return pd.read_csv(EXPERIMENTS_CSV)


# ----------------------------------------------------------------------
# Plotting helpers
# ----------------------------------------------------------------------

def plot_history(history: tf.keras.callbacks.History, title: str = "Training history"):
    """Plot training vs validation loss curves from a Keras History object."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history.history.get("loss", []), label="train loss")
    if "val_loss" in history.history:
        ax.plot(history.history["val_loss"], label="val loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (MSE)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n: int = 200,
    title: str = "Actual vs predicted",
):
    """Plot the first `n` points of actual vs predicted values."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    n = min(n, len(y_true))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y_true[:n], label="actual", linewidth=1.5)
    ax.plot(y_pred[:n], label="predicted", linewidth=1.5, alpha=0.8)
    ax.set_xlabel("time step (hours)")
    ax.set_ylabel("load")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def set_global_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and TensorFlow for reproducible runs."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
