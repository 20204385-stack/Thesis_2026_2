# Flow GCN classifier

This project trains a Graph Convolutional Network (GCN) to classify network
flows as benign/background (class `0`) or malicious (class `1`). It trains on
`unified_captures_train.csv` and reports test accuracy, malicious-class F1,
per-class precision/recall/F1/support, and a confusion matrix for
`unified_captures_test.csv`.

## Requirements

- Python 3.10 or newer
- The Python packages listed in `requirements.txt`
- The training and test CSV files (included in this project)

The model uses `Dur`, `TotPkts`, `TotBytes`, `SrcBytes`, `StartTime_dt`,
`TimeDiff`, and any `State_*` columns as node features. `StartTime_dt` is
converted to elapsed seconds from the earliest timestamp in each CSV split.
Flows with the same `SrcAddr` and `DstAddr` are connected as neighbors. Labels
are read from `BinaryLabel` if present; otherwise `NormLabel` is used. CSV
files must include the required features, `SrcAddr`, `DstAddr`, and a supported
label column.

## Install dependencies

In PowerShell, open this project folder and create a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, run the commands using the
virtual environment's Python directly:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The requirements file installs NumPy, pandas, scikit-learn, Optuna, Matplotlib,
PyTorch, and PyTorch Geometric. Install Python first if it is not already available; the
official downloads are at [python.org/downloads](https://www.python.org/downloads/).

## Run training and evaluation

For fixed-hyperparameter training, run:

```powershell
python train.py
```

You can change fixed training options:

```powershell
python train.py --epochs 20 --batch-size 512 --hidden-dim 64 --learning-rate 0.01 --malicious-node-weight 2.0

python train.py --epochs 8 --batch-size 256 --hidden-dim 128 --learning-rate 0.004165710658683956 --malicious-node-weight 3.113273658710452


```

To specify different CSV paths:

```powershell
python train.py --train-csv .\path\to\train.csv --test-csv .\path\to\test.csv
```

Only seed nodes contribute to the loss. Malicious seed nodes receive
`--malicious-node-weight` as their per-node weight.

## Run Optuna tuning

Optuna tuning is separate in `tune.py`. It tunes the malicious seed-node weight
alongside other hyperparameters, maximizing malicious recall with the soft
accuracy constraint at `0.65`:
`recall - 2.0 * max(0, 0.65 - accuracy)`.

```powershell
python tune.py --optuna-trials 30 --accuracy-floor 0.65 --accuracy-penalty 2.0
```

Run `python train.py --help` or `python tune.py --help` to see available
options.
