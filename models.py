"""
models.py
---------
Keras model factory for the electricity forecasting project.

Four architectures are exposed through a single `build_model` entry point:

    dense  : Multi-layer perceptron. Treats the input window as a flat
             vector of `window_size` numbers. Knows nothing about order
             — if you shuffled the time steps, training would behave
             identically. Cheap, fast, surprisingly hard to beat on
             short horizons.

    rnn    : SimpleRNN. Walks the window one step at a time and keeps a
             hidden state. In theory it can model arbitrary temporal
             dependencies; in practice it suffers from vanishing /
             exploding gradients on long sequences (~> 50 steps).

    lstm   : Long Short-Term Memory. An RNN with input/forget/output
             gates and a separate cell state. The gates let gradient
             flow through long sequences, which is why LSTM dominates
             once windows get to 100+ steps (e.g. weekly = 168 hours).

    gru    : Gated Recurrent Unit. A lighter cousin of the LSTM — fewer
             parameters, often comparable accuracy, faster to train.

Each model is compiled with MSE loss and Adam; we report MAE as a
human-readable metric during training.
"""

from __future__ import annotations

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models


# ----------------------------------------------------------------------
# Individual builders
# ----------------------------------------------------------------------

def _build_dense(input_shape: Tuple[int, ...]) -> tf.keras.Model:
    """
    Dense MLP. `input_shape` is (window_size,) — a flat vector.
    Two hidden layers with ReLU is a healthy default for tabular-style
    regression and runs in milliseconds per epoch.
    """
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Dense(64, activation="relu"),
            layers.Dense(32, activation="relu"),
            layers.Dense(1),
        ],
        name="dense_forecaster",
    )
    return model


def _build_rnn(input_shape: Tuple[int, ...]) -> tf.keras.Model:
    """
    SimpleRNN. `input_shape` is (window_size, 1).
    32 hidden units is enough for daily/weekly seasonality at this scale.
    """
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.SimpleRNN(32, activation="tanh"),
            layers.Dense(1),
        ],
        name="rnn_forecaster",
    )
    return model


def _build_lstm(input_shape: Tuple[int, ...]) -> tf.keras.Model:
    """LSTM with 64 units — the workhorse model in this project."""
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.LSTM(64),
            layers.Dense(1),
        ],
        name="lstm_forecaster",
    )
    return model


def _build_gru(input_shape: Tuple[int, ...]) -> tf.keras.Model:
    """GRU with 64 units — usually trains faster than the LSTM."""
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.GRU(64),
            layers.Dense(1),
        ],
        name="gru_forecaster",
    )
    return model


# ----------------------------------------------------------------------
# Public factory
# ----------------------------------------------------------------------

_BUILDERS = {
    "dense": _build_dense,
    "rnn": _build_rnn,
    "lstm": _build_lstm,
    "gru": _build_gru,
}


def build_model(
    model_type: str,
    input_shape: Tuple[int, ...],
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """
    Build and compile a forecasting model.

    Parameters
    ----------
    model_type : {'dense', 'rnn', 'lstm', 'gru'}
    input_shape : tuple
        For 'dense':            (window_size,)
        For 'rnn'/'lstm'/'gru': (window_size, 1)
    learning_rate : float
        Adam learning rate.
    """
    key = model_type.lower()
    if key not in _BUILDERS:
        raise ValueError(
            f"Unknown model_type {model_type!r}. Choose from {list(_BUILDERS)}."
        )

    model = _BUILDERS[key](input_shape)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def available_model_types() -> list:
    """List of supported model_type strings."""
    return list(_BUILDERS)
