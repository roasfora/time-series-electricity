"""
app.py
------
Streamlit frontend for the electricity load forecasting project.

Run with:
    streamlit run app.py

Features
    - Sidebar widgets to pick model type, window size, epochs, batch size,
      learning rate, and the number of HF time series to concatenate.
    - 'Train Model' button that runs one full experiment in-process.
    - Results panel: final metrics, training-curve plot, actual vs
      predicted plot, and a table of all past experiments.
    - TensorBoard launch instructions (Streamlit can't embed TB cleanly,
      so we show the exact command instead).
"""

from __future__ import annotations

import argparse

import numpy as np
import streamlit as st

from data import prepare_dataset, inverse_transform
from models import build_model, available_model_types
from utils import (
    EXPERIMENTS_CSV,
    LOGS_DIR,
    build_callbacks,
    get_checkpoint_path,
    get_log_dir,
    load_experiments,
    log_experiment,
    make_run_name,
    plot_history,
    plot_predictions,
    regression_metrics,
    set_global_seed,
)


# ----------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------

st.set_page_config(
    page_title="Electricity Load Forecasting Lab",
    layout="wide",
)

st.title("Electricity Load Forecasting Lab")
st.caption(
    "Compare Dense, RNN, LSTM and GRU on the Monash "
    "`electricity_load_hourly_dataset`. Each click of *Train Model* runs "
    "one full experiment and logs everything to TensorBoard + experiments.csv."
)


# ----------------------------------------------------------------------
# Sidebar — hyperparameters
# ----------------------------------------------------------------------

with st.sidebar:
    st.header("Experiment configuration")

    model_type = st.selectbox(
        "Model type",
        options=available_model_types(),
        index=available_model_types().index("lstm"),
        help=(
            "Dense = flat MLP. RNN = SimpleRNN. "
            "LSTM/GRU = gated recurrent networks for longer dependencies."
        ),
    )

    window_size = st.selectbox(
        "Window size (hours of history)",
        options=[24, 48, 168],
        index=0,
        help="24 = 1 day, 48 = 2 days, 168 = 1 week.",
    )

    epochs = st.slider("Epochs", min_value=1, max_value=100, value=10)
    batch_size = st.select_slider(
        "Batch size", options=[16, 32, 64, 128, 256], value=32,
    )
    learning_rate = st.select_slider(
        "Learning rate",
        options=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
        value=1e-3,
        format_func=lambda v: f"{v:.0e}",
    )
    num_series = st.slider(
        "Number of time series to concatenate",
        min_value=1, max_value=50, value=5,
        help="More series = more data but also more cross-series jumps.",
    )
    patience = st.slider(
        "EarlyStopping patience", min_value=1, max_value=20, value=5,
    )

    train_clicked = st.button("Train Model", type="primary", use_container_width=True)


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------

def _run_training():
    """Single end-to-end experiment, mirroring train.train_once()."""
    set_global_seed(42)

    with st.status("Preparing dataset...", expanded=False) as status:
        data = prepare_dataset(
            num_series=num_series,
            window_size=window_size,
            model_type=model_type,
        )
        status.update(label="Dataset ready", state="complete")

    st.write(
        f"**Shapes** — train: `{data.X_train.shape}`, "
        f"val: `{data.X_val.shape}`, test: `{data.X_test.shape}`"
    )

    model = build_model(
        model_type=model_type,
        input_shape=data.input_shape,
        learning_rate=learning_rate,
    )

    run_name = make_run_name(model_type)
    callbacks = build_callbacks(run_name, patience=patience)

    progress_text = st.empty()
    progress_bar = st.progress(0.0)

    class StreamlitProgress(__import__("tensorflow").keras.callbacks.Callback):
        """Tiny callback that pushes per-epoch progress to the Streamlit UI."""
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            frac = (epoch + 1) / max(1, epochs)
            progress_bar.progress(min(1.0, frac))
            progress_text.write(
                f"Epoch {epoch + 1}/{epochs} — "
                f"loss: {logs.get('loss', float('nan')):.4f} | "
                f"val_loss: {logs.get('val_loss', float('nan')):.4f}"
            )

    callbacks.append(StreamlitProgress())

    with st.spinner("Training..."):
        history = model.fit(
            data.X_train, data.y_train,
            validation_data=(data.X_val, data.y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=0,
        )

    progress_bar.progress(1.0)

    # Evaluation
    y_pred = model.predict(data.X_test, verbose=0).ravel()
    metrics = regression_metrics(data.y_test, y_pred)

    train_loss = float(history.history["loss"][-1])
    val_loss = float(history.history.get("val_loss", [float("nan")])[-1])

    from datetime import datetime
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": run_name,
        "model_type": model_type,
        "window_size": window_size,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "num_series": num_series,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "test_mae": metrics["mae"],
        "test_rmse": metrics["rmse"],
        "test_mape": metrics["mape"],
        "log_dir": get_log_dir(run_name),
        "checkpoint_path": get_checkpoint_path(run_name),
    }
    log_experiment(row)

    return data, history, y_pred, row


if train_clicked:
    data, history, y_pred, row = _run_training()

    st.success(f"Run **{row['run_name']}** finished.")

    # ---- metrics ----
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train loss (MSE)", f"{row['train_loss']:.4f}")
    c2.metric("Val loss (MSE)",   f"{row['val_loss']:.4f}")
    c3.metric("Test MAE",         f"{row['test_mae']:.4f}")
    c4.metric("Test RMSE",        f"{row['test_rmse']:.4f}")
    st.metric("Test MAPE", f"{row['test_mape']:.2f} %")

    # ---- plots ----
    left, right = st.columns(2)
    with left:
        st.subheader("Training curves")
        st.pyplot(plot_history(history, title=f"{model_type.upper()} — train vs val loss"))
    with right:
        st.subheader("Actual vs predicted (first 200 test points)")
        # Plot on the original load scale, not the scaled values.
        y_true_orig = inverse_transform(data, data.y_test)
        y_pred_orig = inverse_transform(data, y_pred)
        st.pyplot(plot_predictions(
            y_true_orig, y_pred_orig, n=200,
            title=f"{model_type.upper()} — window={window_size}h",
        ))


# ----------------------------------------------------------------------
# Experiment history
# ----------------------------------------------------------------------

st.divider()
st.subheader("Experiment history")
exp_df = load_experiments()
if exp_df.empty:
    st.info("No experiments yet — train your first model from the sidebar.")
else:
    show_cols = [
        "timestamp", "model_type", "window_size", "epochs", "batch_size",
        "learning_rate", "num_series",
        "train_loss", "val_loss",
        "test_mae", "test_rmse", "test_mape",
        "run_name",
    ]
    show_cols = [c for c in show_cols if c in exp_df.columns]
    st.dataframe(
        exp_df[show_cols].sort_values("timestamp", ascending=False),
        use_container_width=True,
    )
    st.caption(f"Raw file: `{EXPERIMENTS_CSV}`")


# ----------------------------------------------------------------------
# TensorBoard hint
# ----------------------------------------------------------------------

st.divider()
st.subheader("TensorBoard")
st.markdown(
    f"""
Open a separate terminal in this project folder and run:

```bash
tensorboard --logdir logs
```

Then visit **http://localhost:6006** in your browser.

In Colab / Jupyter:

```python
%load_ext tensorboard
%tensorboard --logdir logs
```

Each run lives in its own subfolder under `{LOGS_DIR}`, so the TensorBoard
*Runs* selector lets you overlay Dense vs RNN vs LSTM vs GRU.
"""
)
