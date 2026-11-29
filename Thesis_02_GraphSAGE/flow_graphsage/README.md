# Flow GraphSAGE classifier

This project classifies each flow as **benign/background** (class 0) or
**malicious** (class 1). Each flow is a graph node. Directed edges join flows whose
`SrcAddr` and `DstAddr` both match exactly, excluding self-loops. Each node
uses at most 10 deterministically sampled neighbors from that exact address
pair.

Node features are `Dur`, `TotPkts`, `TotBytes`, `SrcBytes`, `StartTime_dt`,
`TimeDiff`, and every `State_*` column. `StartTime_dt` is parsed as UTC seconds
since the Unix epoch and standardized with the other features using
training-split statistics. `NormLabel` supplies the target; `Label` is not used
as a feature. `Benign` and `Background` map to class 0, while `Malicious` maps
to class 1. The test graph is built separately from the training graph.

## Run

From the dataset folder, install the dependencies and train:

```powershell
python -m pip install -r .\flow_graphsage\requirements.txt
python -m flow_graphsage.train --epochs 10
```

The two CSVs are expected in the dataset folder by default. Override their
locations with `--train-csv` and `--test-csv`. The trained checkpoint is saved
to `flow_graphsage\graphsage_binary.pt` by default; change that with `--output`.

Training uses a stratified 90/10 split of the training CSV for fitting and
validation. Fitting uses inverse-frequency weighted node sampling with
replacement to balance the expected number of benign/background and malicious
nodes per epoch, together with a positive-class-weighted binary cross-entropy
loss (`negatives / positives`, calculated from the fitting split). These two
mechanisms both increase minority-class influence; validation and test use the
original, unsampled class distributions and an unweighted loss. The saved
checkpoint includes the learned model weights, training feature-normalization
statistics, and class-weighting metadata. Each successful run also saves
timestamped confusion-matrix and ROC-curve figures under
`flow_graphsage\figures\confusion_matrix` and
`flow_graphsage\figures\roc_curve`, respectively.

## Tune hyperparameters

Install the dependencies above, then run Optuna against the same stratified
validation split (the test CSV is not used):

```powershell
python -m flow_graphsage.tune --trials 20 --epochs 10
```

The search maximizes validation recall for malicious flows (class 1) over
hidden size, learning rate, batch size, and weight decay. Each trial uses the
same weighted node sampling and class-weighted loss as final training. Trials
are reproducible, pruned when they underperform, and stop early when malicious
recall does not improve. Results are saved by default to
`flow_graphsage\best_hyperparameters.json`. Rerun Optuna to generate settings
for this objective; any existing results produced by earlier versions may
optimize a different metric.
