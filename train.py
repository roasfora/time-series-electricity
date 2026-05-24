"""
train.py
--------
Command-line entry point for training a single forecasting model.

Example
-------
    python train.py --model_type lstm --window_size 48 --epochs 20 \\
                    --batch_size 32 --learning_rate 0.001 --num_series 5

What this script does, end to end:
    1. Parse CLI args.
    2. Build the data pipeline (data.prepare_dataset).
    3. Build & compile the requested model (models.build_model).
    4. Train with the standard callback set (utils.build_callbacks):
         TensorBoard, EarlyStopping, ReduceLROnPlateau, ModelCheckpoint.
    5. Evaluate on the held-out test set.
    6. Append a row to experiments.csv.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from typing import Dict

from data import prepare_dataset
from models import build_model, available_model_types
from utils import (
    build_callbacks,
    get_checkpoint_path,
    get_log_dir,
    log_experiment,
    make_run_name,
    regression_metrics,
    set_global_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a model on the Monash electricity load dataset."
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="lstm",
        choices=available_model_types(),
        help="Architecture to train.",
    )
    parser.add_argument("--window_size", type=int, default=24,
                        help="Input window length in hours (e.g. 24, 48, 168).")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--num_series", type=int, default=5,
                        help="How many series from the dataset to concatenate.")
    parser.add_argument("--patience", type=int, default=5,
                        help="EarlyStopping patience (epochs without val_loss improvement).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", type=int, default=1, choices=[0, 1, 2])
    return parser.parse_args()


def train_once(args: argparse.Namespace) -> Dict[str, object]:
    """
    Run one training experiment. Returns a dict of metrics + metadata
    (the same dict written to experiments.csv).
    """
    set_global_seed(args.seed)

    # 1) data
    data = prepare_dataset(
        num_series=args.num_series,
        window_size=args.window_size,
        model_type=args.model_type,
    )

    # 2) model
    model = build_model(
        model_type=args.model_type,
        input_shape=data.input_shape,
        learning_rate=args.learning_rate,
    )
    if args.verbose:
        model.summary()

    # 3) callbacks (TensorBoard, EarlyStopping, ReduceLROnPlateau, Checkpoint)
    run_name = make_run_name(args.model_type)
    callbacks = build_callbacks(run_name, patience=args.patience)

    # 4) train
    history = model.fit(
        data.X_train, data.y_train,
        validation_data=(data.X_val, data.y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=args.verbose,
    )

    # 5) evaluate on test
    y_pred = model.predict(data.X_test, verbose=0).ravel()
    metrics = regression_metrics(data.y_test, y_pred)

    train_loss = float(history.history["loss"][-1])
    val_loss = float(history.history.get("val_loss", [float("nan")])[-1])

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": run_name,
        "model_type": args.model_type,
        "window_size": args.window_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "num_series": args.num_series,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "test_mae": metrics["mae"],
        "test_rmse": metrics["rmse"],
        "test_mape": metrics["mape"],
        "log_dir": get_log_dir(run_name),
        "checkpoint_path": get_checkpoint_path(run_name),
    }

    # 6) persist
    log_experiment(row)

    print("\n=== Experiment finished ===")
    for k, v in row.items():
        print(f"  {k}: {v}")
    print("\nTensorBoard:  tensorboard --logdir logs")

    return row


def main() -> None:
    args = parse_args()
    train_once(args)


if __name__ == "__main__":
    main()
