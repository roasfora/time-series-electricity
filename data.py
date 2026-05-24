"""
data.py
-------
Dataset loading and windowing for the electricity load forecasting project.

Pipeline implemented here:

    1. Load the Monash 'electricity_load_hourly_dataset' from Hugging Face.
    2. Extract raw time series values from the (somewhat irregular) HF schema.
    3. Concatenate a chosen number of series into one long training corpus.
    4. Split into train / val / test in chronological order.
    5. Scale with a StandardScaler fitted ONLY on the training portion
       (avoids leaking statistics from the future into the past).
    6. Build sliding windows: past `window_size` hours -> next 1 hour.
    7. Reshape into the format each model family expects:
         - Dense:  (n_samples, window_size)              <- flat vector
         - RNN/LSTM/GRU: (n_samples, window_size, 1)     <- (time, features)

The reason we ship two shapes is the central teaching point of this
project: a Dense network sees the window as a static bag of numbers,
while recurrent networks consume it step by step along the time axis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
from sklearn.preprocessing import StandardScaler


# ----------------------------------------------------------------------
# Data container
# ----------------------------------------------------------------------

@dataclass
class TimeSeriesData:
    """Bundle of arrays + scaler returned by `prepare_dataset`."""
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    window_size: int
    model_type: str

    @property
    def input_shape(self) -> Tuple[int, ...]:
        """Shape of a single training example (excludes batch dim)."""
        return self.X_train.shape[1:]


# ----------------------------------------------------------------------
# Hugging Face loading
# ----------------------------------------------------------------------

def load_raw_series(num_series: int = 5, split: str = "train") -> List[np.ndarray]:
    """
    Download the Monash electricity load dataset and return a list of
    1-D float arrays — one array per individual time series.

    The original Hugging Face repo `monash_time_series_forecasting/
    electricity_load_hourly_dataset` was a script-based loader, which
    `datasets>=4.0` removed. The same data is now mirrored as parquet
    under `autogluon/chronos_datasets` with config `monash_electricity_hourly`.
    Schema: each row has columns `id`, `timestamp`, `target` — we use `target`.
    """
    # Imported lazily so that `import data` is cheap when you only want
    # the windowing helpers (e.g. in unit tests).
    from datasets import load_dataset

    ds = load_dataset(
        "autogluon/chronos_datasets",
        "monash_electricity_hourly",
        split=split,
    )

    # Figure out which column holds the values.
    candidate_cols = ("target", "series_value", "values")
    value_col: Optional[str] = next((c for c in candidate_cols if c in ds.column_names), None)
    if value_col is None:
        raise KeyError(
            f"Couldn't find a values column in {ds.column_names}. "
            f"Expected one of {candidate_cols}."
        )

    num_series = max(1, min(num_series, len(ds)))
    series_list: List[np.ndarray] = []
    for i in range(num_series):
        values = np.asarray(ds[i][value_col], dtype=np.float32)
        # Drop NaNs that occasionally appear at the head/tail of HF series.
        values = values[~np.isnan(values)]
        if values.size > 0:
            series_list.append(values)

    if not series_list:
        raise RuntimeError("All requested series were empty after cleaning.")
    return series_list


def concatenate_series(series_list: List[np.ndarray]) -> np.ndarray:
    """
    Concatenate multiple series into one long 1-D array.

    This is a simple trick that gives the model more data without
    having to engineer multi-series batching. Note: windows that
    straddle a join point bleed information across series — fine for
    a classroom demo but worth flagging to students.
    """
    return np.concatenate(series_list, axis=0).astype(np.float32)


# ----------------------------------------------------------------------
# Sliding windows
# ----------------------------------------------------------------------

def make_windows(series: np.ndarray, window_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build supervised (X, y) pairs from a 1-D series.

    For each index i, X[i] = series[i : i+window_size] and
    y[i] = series[i+window_size]. Output:
        X: (n, window_size)
        y: (n,)
    """
    series = np.asarray(series, dtype=np.float32).ravel()
    n = len(series) - window_size
    if n <= 0:
        raise ValueError(
            f"Series is too short ({len(series)}) for window_size={window_size}."
        )

    X = np.lib.stride_tricks.sliding_window_view(series, window_shape=window_size)[:n]
    y = series[window_size : window_size + n]
    # sliding_window_view returns a view — copy so downstream slicing is safe.
    return X.copy(), y.copy()


# ----------------------------------------------------------------------
# End-to-end pipeline
# ----------------------------------------------------------------------

def prepare_dataset(
    num_series: int = 5,
    window_size: int = 24,
    model_type: str = "dense",
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> TimeSeriesData:
    """
    Run the full pipeline and return a `TimeSeriesData` bundle ready
    to drop into `model.fit(...)`.

    The split is chronological — never shuffled — so the model is always
    asked to predict the future given the past, never the other way around.
    """
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be in (0, 1)")
    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac must be in (0, 1)")
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac must be < 1 (need room for test)")

    series_list = load_raw_series(num_series=num_series)
    series = concatenate_series(series_list)

    # 1) chronological split BEFORE scaling, so the scaler never peeks
    n = len(series)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train_raw = series[:n_train]
    val_raw = series[n_train : n_train + n_val]
    test_raw = series[n_train + n_val :]

    # 2) fit scaler on train only
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw.reshape(-1, 1)).ravel()
    val_scaled = scaler.transform(val_raw.reshape(-1, 1)).ravel()
    test_scaled = scaler.transform(test_raw.reshape(-1, 1)).ravel()

    # 3) windowing — done independently for each split so windows
    #    never cross split boundaries
    X_train, y_train = make_windows(train_scaled, window_size)
    X_val, y_val = make_windows(val_scaled, window_size)
    X_test, y_test = make_windows(test_scaled, window_size)

    # 4) reshape according to the consuming model family
    if model_type.lower() in {"rnn", "lstm", "gru"}:
        X_train = X_train[..., np.newaxis]   # (n, window, 1)
        X_val = X_val[..., np.newaxis]
        X_test = X_test[..., np.newaxis]
    # Dense keeps the flat (n, window) shape.

    return TimeSeriesData(
        X_train=X_train.astype(np.float32),
        y_train=y_train.astype(np.float32),
        X_val=X_val.astype(np.float32),
        y_val=y_val.astype(np.float32),
        X_test=X_test.astype(np.float32),
        y_test=y_test.astype(np.float32),
        scaler=scaler,
        window_size=window_size,
        model_type=model_type.lower(),
    )


def inverse_transform(data: TimeSeriesData, values: np.ndarray) -> np.ndarray:
    """Undo the StandardScaler — useful for plotting predictions on the original scale."""
    values = np.asarray(values).reshape(-1, 1)
    return data.scaler.inverse_transform(values).ravel()
