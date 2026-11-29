"""Tune LSTM training hyperparameters for malicious-class recall with Optuna."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import optuna
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from data import FEATURE_COLUMNS, FlowSequenceDataset
from model import FlowLSTM
from training import (
    create_weighted_sequence_sampler,
    evaluate,
    metrics_from_confusion_matrix,
    train_one_epoch,
)


ACCURACY_THRESHOLD = 0.65


def score_trial(validation_recall: float, validation_accuracy: float) -> float:
    """Reward malicious recall, proportionally penalizing accuracy below the threshold."""
    accuracy_factor = min(validation_accuracy / ACCURACY_THRESHOLD, 1.0)
    return validation_recall * accuracy_factor


class SequenceWindowDataset(Dataset):
    """Create windows of a chosen size from preloaded flow data."""

    def __init__(self, flows: FlowSequenceDataset, window_size: int) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        if len(flows.features) < window_size:
            raise ValueError(
                f"Training data has {len(flows.features)} rows, fewer than "
                f"window_size={window_size}"
            )
        self.features = flows.features
        self.labels = flows.labels
        self.window_size = window_size

    def __len__(self) -> int:
        return len(self.features) - self.window_size + 1

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        window_end = index + self.window_size
        return (
            self.features[index:window_end],
            self.labels[window_end - 1],
        )


def create_blocked_validation_split(
    labels: torch.Tensor,
    window_size: int,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split by contiguous window blocks and leave a block gap around validation."""
    sequence_labels = labels[window_size - 1 :]
    block_count = (len(sequence_labels) + window_size - 1) // window_size
    block_ids = np.arange(block_count)
    block_has_malicious = np.zeros(block_count, dtype=bool)
    np.logical_or.at(
        block_has_malicious,
        np.arange(len(sequence_labels)) // window_size,
        sequence_labels.numpy().astype(bool),
    )
    fit_blocks, validation_blocks = train_test_split(
        block_ids,
        test_size=validation_fraction,
        random_state=seed,
        stratify=block_has_malicious,
    )

    validation_block_set = set(validation_blocks.tolist())
    excluded_from_fit = validation_block_set | {
        neighbor
        for block in validation_block_set
        for neighbor in (block - 1, block + 1)
        if 0 <= neighbor < block_count
    }
    fit_blocks = sorted(
        block for block in fit_blocks if block not in excluded_from_fit
    )
    if not fit_blocks:
        raise ValueError(
            "The blocked validation split leaves no training sequences; "
            "reduce --validation-fraction or use more data."
        )

    fit_indices = np.concatenate(
        [
            np.arange(
                block * window_size,
                min((block + 1) * window_size, len(sequence_labels)),
            )
            for block in fit_blocks
        ]
    )
    validation_indices = np.concatenate(
        [
            np.arange(
                block * window_size,
                min((block + 1) * window_size, len(sequence_labels)),
            )
            for block in sorted(validation_block_set)
        ]
    )
    return fit_indices, validation_indices


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Tune LSTM hyperparameters for malicious recall using a blocked, "
            "class-stratified validation split of the training CSV."
        )
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=project_dir / "unified_captures_train.csv",
    )
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--window-sizes", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "best_hyperparameters.json",
    )
    args = parser.parse_args()
    if args.trials < 1 or args.epochs < 1 or args.patience < 1:
        parser.error("--trials, --epochs, and --patience must be positive.")
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between 0 and 1.")
    if not args.window_sizes or any(size < 1 for size in args.window_sizes):
        parser.error("--window-sizes must contain positive integers.")
    return args


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"Loading training flows from {args.train_csv}")
    flow_rows = FlowSequenceDataset(args.train_csv, window_size=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Optimizing on {device}; objective: validation malicious recall "
        f"with a soft accuracy threshold of {ACCURACY_THRESHOLD:.2f} "
        "using a class-stratified blocked split"
    )

    def objective(trial: optuna.Trial) -> float:
        window_size = trial.suggest_categorical("window_size", args.window_sizes)
        sequence_data = SequenceWindowDataset(flow_rows, window_size)
        fit_indices, validation_indices = create_blocked_validation_split(
            flow_rows.labels,
            window_size,
            args.validation_fraction,
            args.seed,
        )
        sequence_labels = flow_rows.labels[window_size - 1 :]
        fit_labels = sequence_labels[fit_indices]
        validation_labels = sequence_labels[validation_indices]
        if not torch.any(validation_labels == 1) or not torch.any(
            validation_labels == 0
        ):
            raise ValueError(
                "The chronological validation partition must contain both target "
                "classes for meaningful recall optimization."
            )

        trial_seed = args.seed + trial.number
        random.seed(trial_seed)
        np.random.seed(trial_seed)
        torch.manual_seed(trial_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(trial_seed)

        hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])
        num_layers = trial.suggest_int("num_layers", 1, 3)
        dropout = (
            trial.suggest_float("dropout", 0.0, 0.5)
            if num_layers > 1
            else 0.0
        )
        learning_rate = trial.suggest_float(
            "learning_rate", 1e-4, 3e-3, log=True
        )
        weight_decay = trial.suggest_float("weight_decay", 1e-7, 1e-3, log=True)
        batch_size = trial.suggest_categorical("batch_size", [128, 256, 512])

        sampler, negatives, positives = create_weighted_sequence_sampler(
            fit_labels, trial_seed
        )
        fit_loader = DataLoader(
            Subset(sequence_data, fit_indices.tolist()),
            batch_size=batch_size,
            sampler=sampler,
        )
        validation_loader = DataLoader(
            Subset(sequence_data, validation_indices.tolist()),
            batch_size=batch_size,
            shuffle=False,
        )

        model = FlowLSTM(
            input_dim=len(FEATURE_COLUMNS),
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        ).to(device)
        positive_weight = torch.tensor(
            [negatives / positives], dtype=torch.float32, device=device
        )
        loss_function = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        best_score = -1.0
        best_recall = 0.0
        best_accuracy = 0.0
        best_epoch = 0
        epochs_without_improvement = 0
        for epoch in range(1, args.epochs + 1):
            train_one_epoch(model, fit_loader, loss_function, optimizer, device)
            confusion_matrix, _, _ = evaluate(model, validation_loader, device)
            validation_accuracy, _ = metrics_from_confusion_matrix(confusion_matrix)
            true_positives = confusion_matrix[1, 1]
            malicious_support = confusion_matrix[1].sum()
            validation_recall = (
                float(true_positives / malicious_support)
                if malicious_support
                else 0.0
            )
            validation_score = score_trial(validation_recall, validation_accuracy)
            trial.report(validation_score, step=epoch)

            if validation_score > best_score:
                best_score = validation_score
                best_recall = validation_recall
                best_accuracy = validation_accuracy
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            print(
                f"Trial {trial.number + 1}/{args.trials} "
                f"epoch {epoch}/{args.epochs} "
                f"validation_accuracy={validation_accuracy:.4f} "
                f"validation_malicious_recall={validation_recall:.4f} "
                f"objective_score={validation_score:.4f}"
            )
            if trial.should_prune():
                raise optuna.TrialPruned()
            if epochs_without_improvement >= args.patience:
                break

        trial.set_user_attr("best_epoch", best_epoch)
        trial.set_user_attr("validation_malicious_recall", best_recall)
        trial.set_user_attr("validation_accuracy", best_accuracy)
        return best_score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=2,
        ),
    )
    study.optimize(objective, n_trials=args.trials)

    best_trial = study.best_trial
    result = {
        **best_trial.params,
        "dropout": best_trial.params.get("dropout", 0.0),
        "epochs": best_trial.user_attrs["best_epoch"],
        "validation_malicious_recall": best_trial.user_attrs[
            "validation_malicious_recall"
        ],
        "validation_accuracy": best_trial.user_attrs["validation_accuracy"],
        "accuracy_threshold": ACCURACY_THRESHOLD,
        "validation_objective_score": best_trial.value,
        "trials_run": len(study.trials),
        "seed": args.seed,
        "objective": "validation_malicious_recall_with_soft_accuracy_threshold",
        "validation_fraction": args.validation_fraction,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        "\nBest trial: "
        f"validation_malicious_recall="
        f"{result['validation_malicious_recall']:.4f}, "
        f"validation_accuracy={result['validation_accuracy']:.4f}, "
        f"objective_score={best_trial.value:.4f}"
    )
    print(f"Best parameters: {result}")
    print(f"Saved tuning results to {args.output}")


if __name__ == "__main__":
    main()
