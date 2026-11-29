"""Tune GraphSAGE training hyperparameters with Optuna."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import optuna
import torch
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split
from torch import nn

from flow_graphsage.data import (
    build_edge_index,
    edge_index_to_neighbor_table,
    load_split,
    standardize_features,
)
from flow_graphsage.model import GraphSAGE
from flow_graphsage.train import (
    MAX_NEIGHBORS,
    SEED,
    create_weighted_node_sampler,
    evaluate,
)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Tune GraphSAGE hyperparameters on the training CSV validation split."
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=project_root / "unified_captures_train.csv",
    )
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "best_hyperparameters.json",
    )
    args = parser.parse_args()
    if args.trials < 1 or args.epochs < 1 or args.patience < 1:
        parser.error("--trials, --epochs, and --patience must be positive.")
    return args


def main() -> None:
    args = parse_args()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print(f"Loading training flows from {args.train_csv}")
    train_data = load_split(args.train_csv)
    train_features, _, _, _ = standardize_features(
        train_data.features, train_data.features
    )
    print("Building the training communication-channel graph")
    edge_index = build_edge_index(
        train_data.source_addresses,
        train_data.destination_addresses,
        MAX_NEIGHBORS,
    )
    adjacency = edge_index_to_neighbor_table(
        edge_index, len(train_data.labels), MAX_NEIGHBORS
    )

    fit_ids, validation_ids = train_test_split(
        np.arange(len(train_data.labels)),
        test_size=0.1,
        random_state=SEED,
        stratify=train_data.labels,
    )
    fit_labels = train_data.labels[fit_ids]
    positives = int(fit_labels.sum())
    negatives = len(fit_labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("The training partition must contain both target classes.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Optimizing on {device}; sampled neighbors per node: {MAX_NEIGHBORS}")
    features_tensor = torch.as_tensor(
        train_features, dtype=torch.float32, device=device
    )
    labels_tensor = torch.as_tensor(
        train_data.labels, dtype=torch.float32, device=device
    )
    adjacency_tensor = torch.as_tensor(adjacency, dtype=torch.long, device=device)
    validation_ids_tensor = torch.as_tensor(
        validation_ids, dtype=torch.long, device=device
    )

    def objective(trial: optuna.Trial) -> float:
        hidden_size = trial.suggest_categorical("hidden_size", [32, 64, 128, 256])
        learning_rate = trial.suggest_float(
            "learning_rate", 1e-4, 1e-2, log=True
        )
        batch_size = trial.suggest_categorical("batch_size", [512, 1024, 2048])
        weight_decay = trial.suggest_float(
            "weight_decay", 1e-7, 1e-3, log=True
        )

        trial_seed = SEED + trial.number
        np.random.seed(trial_seed)
        torch.manual_seed(trial_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(trial_seed)
        model = GraphSAGE(len(train_data.feature_columns), hidden_size).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        positive_weight = torch.tensor([negatives / positives], device=device)
        loss_function = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
        weighted_sampler = create_weighted_node_sampler(fit_labels, trial_seed)
        best_recall = -1.0
        best_epoch = 0
        epochs_without_improvement = 0

        for epoch in range(1, args.epochs + 1):
            model.train()
            sampled_positions = np.fromiter(
                weighted_sampler, dtype=np.int64, count=len(fit_ids)
            )
            sampled_ids = fit_ids[sampled_positions]
            for start in range(0, len(sampled_ids), batch_size):
                batch_ids = torch.as_tensor(
                    sampled_ids[start : start + batch_size],
                    dtype=torch.long,
                    device=device,
                )
                logits = model(batch_ids, features_tensor, adjacency_tensor)
                loss = loss_function(logits, labels_tensor[batch_ids])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            _, validation_predictions, _ = evaluate(
                model,
                validation_ids_tensor,
                features_tensor,
                labels_tensor,
                adjacency_tensor,
                batch_size,
            )
            validation_recall = recall_score(
                train_data.labels[validation_ids],
                validation_predictions,
                pos_label=1,
                zero_division=0,
            )
            trial.report(validation_recall, step=epoch)
            if validation_recall > best_recall:
                best_recall = validation_recall
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            print(
                f"Trial {trial.number + 1}/{args.trials} "
                f"epoch {epoch}/{args.epochs} "
                f"validation_malicious_recall={validation_recall:.4f}"
            )
            if trial.should_prune():
                raise optuna.TrialPruned()
            if epochs_without_improvement >= args.patience:
                break

        trial.set_user_attr("best_epoch", best_epoch)
        return best_recall

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5, n_warmup_steps=2
        ),
    )
    study.optimize(objective, n_trials=args.trials)

    best_trial = study.best_trial
    result = {
        **best_trial.params,
        "epochs": best_trial.user_attrs["best_epoch"],
        "validation_malicious_recall": best_trial.value,
        "trials_run": len(study.trials),
        "seed": SEED,
        "objective": "validation_malicious_recall",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nBest validation malicious recall: {best_trial.value:.4f}")
    print(f"Best parameters: {best_trial.params}")
    print(f"Best epoch: {best_trial.user_attrs['best_epoch']}")
    print(f"Saved tuning results to {args.output}")


if __name__ == "__main__":
    main()
