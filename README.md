# Electricity Load Forecasting Lab

A production-style, classroom-friendly deep learning project for **hourly electricity load forecasting**, built with **TensorFlow/Keras**, **TensorBoard**, **Hugging Face Datasets**, and a **Streamlit** frontend.

The goal is to give students a realistic ML-engineering workflow — modular code, sliding-window data prep, multiple architectures, callbacks, TensorBoard logs, and a CSV-based experiment tracker — while making it easy to compare **Dense vs RNN vs LSTM vs GRU**.

---

## 1. Project structure

```
electricity_forecasting_project/
├── app.py              # Streamlit frontend
├── train.py            # CLI training entry point
├── data.py             # HF loading, scaling, sliding windows
├── models.py           # build_model('dense'|'rnn'|'lstm'|'gru', input_shape)
├── utils.py            # callbacks, metrics, experiment tracking, plots
├── requirements.txt
├── README.md
│
├── configs/            # example YAML config (illustrative)
├── logs/               # one subfolder per run for TensorBoard
├── saved_models/       # best-checkpoint .keras files
└── notebooks/
    └── 01_compare_models.ipynb
```

Each run is fully self-contained: `logs/<model>_<timestamp>/` for TensorBoard, `saved_models/<model>_<timestamp>.keras` for the best checkpoint, and one new row in `experiments.csv`.

---

## 2. Dataset

We use the **Monash Time Series Forecasting Repository**'s hourly electricity load dataset via Hugging Face. The original repo `monash_time_series_forecasting/electricity_load_hourly_dataset` was script-based and stopped working with `datasets>=4.0`, so we load the parquet mirror from `autogluon/chronos_datasets`:

```python
from datasets import load_dataset
ds = load_dataset("autogluon/chronos_datasets", "monash_electricity_hourly", split="train")
# columns: id, timestamp, target   |   321 series of 26 304 hourly points each
```

Each row is one client's hourly load (the `target` column is a list of floats). `data.py` concatenates the first `num_series` rows into one long 1-D series, splits it chronologically (70% train / 15% val / 15% test), fits a `StandardScaler` **on the training portion only** (no leakage), and builds sliding windows.

---

## 3. Setup

```bash
# clone / cd into the project, then:
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

First run downloads the dataset (~tens of MB) and caches it under `~/.cache/huggingface/`.

---

## 4. Train from the CLI

```bash
python train.py --model_type lstm --window_size 48 --epochs 20 \
                --batch_size 32 --learning_rate 0.001 --num_series 5
```

Arguments:

| Flag | Default | Notes |
|------|---------|-------|
| `--model_type`     | `lstm` | one of `dense`, `rnn`, `lstm`, `gru` |
| `--window_size`    | `24`   | 24 (1 day), 48 (2 days), 168 (1 week) |
| `--epochs`         | `20`   | EarlyStopping usually halts well before this |
| `--batch_size`     | `32`   |  |
| `--learning_rate`  | `1e-3` |  |
| `--num_series`     | `5`    | number of HF series to concatenate |
| `--patience`       | `5`    | EarlyStopping patience |
| `--seed`           | `42`   | for reproducibility |

When training finishes, `train.py` prints the final metrics and appends them to `experiments.csv`.

---

## 5. Run the Streamlit frontend

```bash
streamlit run app.py
```

The UI lets you:

- pick model, window size, epochs, batch size, learning rate, number of series
- click **Train Model** to run an experiment
- see the final metrics, the loss curves, an actual-vs-predicted plot
- browse the full `experiments.csv` history
- read the exact TensorBoard launch command

---

## 6. Launch TensorBoard

In a separate terminal **inside the project folder**:

```bash
tensorboard --logdir logs
```

Then open <http://localhost:6006>.

In Colab / Jupyter:

```python
%load_ext tensorboard
%tensorboard --logdir logs
```

### How to read the curves

- **`epoch_loss` / `epoch_val_loss`** — training and validation MSE per epoch.
- **Convergence**: both curves should flatten as epochs go on.
- **Overfitting**: train loss keeps decreasing while val loss starts climbing.  When that happens, `EarlyStopping` halts training and `ModelCheckpoint` restores the best val-loss weights.
- **Comparing runs**: use the *Runs* selector in the left panel to overlay Dense vs RNN vs LSTM vs GRU. The LSTM curve should sit lowest, especially for `window_size=168`.
- **`epoch_learning_rate`** drops in steps thanks to `ReduceLROnPlateau`.

---

## 7. Dense vs RNN vs LSTM vs GRU

This project is built around a single teaching arc:

```
Dense Networks
       ↓  (no notion of order)
Sequential Data Problem
       ↓
RNN (SimpleRNN)
       ↓  (vanishing gradients on long windows)
LSTM
       ↓  (memory gates → longer dependencies)
GRU  (a lighter cousin of LSTM)
```

| Model | How it sees the window | Strength | Weakness |
|-------|-----------------------|----------|----------|
| **Dense** | flat vector of `window_size` numbers — order doesn't matter | fast, simple, strong baseline | blind to temporal structure |
| **RNN** | step-by-step, single hidden state | models sequences in principle | vanishing/exploding gradients beyond ~50 steps |
| **LSTM** | step-by-step with input/forget/output gates and a cell state | captures long-range dependencies | more parameters, slower |
| **GRU** | gated, simpler than LSTM | similar quality, faster | slightly less expressive on very long sequences |

---

## 8. Callbacks used in every run

- **`TensorBoard(log_dir, histogram_freq=1)`** — scalar + weight-histogram logs.
- **`EarlyStopping(monitor='val_loss', restore_best_weights=True)`** — stops training once validation loss stops improving. **Prevents overfitting** and saves time.
- **`ReduceLROnPlateau(monitor='val_loss', factor=0.5)`** — halves the learning rate when val loss plateaus. Often unlocks one more decimal of accuracy.
- **`ModelCheckpoint(save_best_only=True)`** — saves the *best* model (not the last) to `saved_models/<run_name>.keras`.

---

## 9. Experiment tracking

Every run appends a row to `experiments.csv` with:

```
timestamp, run_name, model_type, window_size, epochs, batch_size,
learning_rate, num_series, train_loss, val_loss,
test_mae, test_rmse, test_mape, log_dir, checkpoint_path
```

The Streamlit app shows this table sorted by most recent.

---

## 10. Suggested classroom exercises

1. **Window-size study.** Train an LSTM at `--window_size 24`, `48`, and `168`. Which gives the best test MAE? Does the gap to the Dense model grow with the window?
2. **Capacity vs data.** Compare Dense (64→32→1) with LSTM (64). Same epochs, same data. Which overfits sooner? Why?
3. **Overfit hunt.** Turn off `EarlyStopping`, train for 100 epochs, and screenshot the TensorBoard curves where overfitting begins.
4. **RNN limits.** Train a `SimpleRNN` at `--window_size 168`. Compare its convergence with an LSTM. Discuss vanishing gradients.
5. **GRU vs LSTM.** Same config, two model types. Which is faster per epoch? Which generalises better?
6. **Cross-series leakage.** Increase `--num_series` from 1 to 20 — does test error fall monotonically? Discuss why concatenating series can hurt at certain points.
7. **Forecast horizon.** Modify `data.make_windows` so `y` becomes the next 6 hours instead of the next 1 hour. What changes in `models.py`?

---

## 11. Requirements

See [requirements.txt](requirements.txt):

```
tensorflow>=2.12
pandas
numpy
scikit-learn
matplotlib
datasets
streamlit
tensorboard
pyarrow
```

---

## 12. Why this layout matters

This project deliberately mirrors how a small ML team would ship the same idea:

- a single **data module** that everything else imports from,
- a **model factory** behind one `build_model(...)` call,
- one **train script** with CLI flags for sweepability,
- a **frontend** that calls the exact same functions as the CLI,
- **per-run logs and checkpoints**, never overwritten,
- a **CSV ledger** of every experiment.

Once students internalise this skeleton, swapping the dataset (NABU, ETT, traffic, retail) or the model family (Transformer, N-BEATS, TFT) is a small, local change — not a rewrite. That's the production-style payoff.
