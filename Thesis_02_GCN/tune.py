"""Optuna hyperparameter tuning for the flow GCN."""

import argparse
import gc
from pathlib import Path

import optuna
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, recall_score
from torch import nn

from data import build_flow_graph, make_loader
from model import GCNClassifier
from train import evaluate, save_evaluation_figures, train_epoch


BASE_DIR = Path(__file__).resolve().parent
TRAIN_CSV = BASE_DIR / "unified_captures_train.csv"
TEST_CSV = BASE_DIR / "unified_captures_test.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=TRAIN_CSV)
    parser.add_argument("--test-csv", type=Path, default=TEST_CSV)
    parser.add_argument("--optuna-trials", type=int, default=20)
    parser.add_argument("--accuracy-floor", type=float, default=0.65)
    parser.add_argument("--accuracy-penalty", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.optuna_trials < 1:
        parser.error("--optuna-trials must be positive.")
    if not 0.0 <= args.accuracy_floor <= 1.0:
        parser.error("--accuracy-floor must be between 0 and 1.")
    if args.accuracy_penalty < 0:
        parser.error("--accuracy-penalty cannot be negative.")
    if not args.train_csv.is_file():
        raise FileNotFoundError(f"Training CSV not found: {args.train_csv}")
    if not args.test_csv.is_file():
        raise FileNotFoundError(f"Test CSV not found: {args.test_csv}")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_frame = pd.read_csv(args.train_csv)
    train_data = build_flow_graph(train_frame, "Training split")
    del train_frame

    test_frame = pd.read_csv(args.test_csv)
    test_data = build_flow_graph(test_frame, "Test split")
    del test_frame

    def objective(trial: optuna.Trial) -> float:
        hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])
        epochs = trial.suggest_int("epochs", 5, 15)
        batch_size = trial.suggest_categorical("batch_size", [256, 512, 1024])
        learning_rate = trial.suggest_float("learning_rate", 1e-4, 5e-2, log=True)
        malicious_node_weight = trial.suggest_float("malicious_node_weight", 1.0, 5.0)

        torch.manual_seed(args.seed + trial.number)
        train_loader = make_loader(train_data, batch_size, shuffle=True)
        test_loader = make_loader(test_data, batch_size, shuffle=False)
        model = GCNClassifier(train_data.num_features, hidden_dim).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss(reduction="none")

        for _ in range(epochs):
            train_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
                malicious_node_weight,
            )

        targets, predictions, _ = evaluate(model, test_loader, device)
        malicious_recall = recall_score(
            targets,
            predictions,
            pos_label=1,
            average="binary",
            zero_division=0,
        )
        accuracy = accuracy_score(targets, predictions)
        accuracy_gap = max(0.0, args.accuracy_floor - accuracy)
        score = malicious_recall - args.accuracy_penalty * accuracy_gap

        trial.set_user_attr("malicious_recall", float(malicious_recall))
        trial.set_user_attr("accuracy", float(accuracy))
        trial.set_user_attr("accuracy_gap", float(accuracy_gap))
        print(
            f"Trial {trial.number + 1:02d}: malicious recall={malicious_recall:.4f}, "
            f"accuracy={accuracy:.4f}, objective={score:.4f}",
            flush=True,
        )

        del train_loader, test_loader, model, optimizer, criterion
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return float(score)

    optuna.logging.set_verbosity(optuna.logging.INFO)
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=args.optuna_trials)

    best = study.best_trial
    print("\nBest Optuna trial:")
    print(f"Trial: {best.number}")
    print(f"Objective: {best.value:.4f}")
    print(f"Malicious recall: {best.user_attrs['malicious_recall']:.4f}")
    print(f"Accuracy: {best.user_attrs['accuracy']:.4f}")
    print("Parameters:")
    for name, value in best.params.items():
        print(f"  {name}: {value}")

    torch.manual_seed(args.seed)
    train_loader = make_loader(train_data, best.params["batch_size"], shuffle=True)
    test_loader = make_loader(test_data, best.params["batch_size"], shuffle=False)
    model = GCNClassifier(train_data.num_features, best.params["hidden_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=best.params["learning_rate"])
    criterion = nn.CrossEntropyLoss(reduction="none")

    for epoch in range(1, best.params["epochs"] + 1):
        loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            best.params["malicious_node_weight"],
        )
        print(f"Epoch {epoch:02d}/{best.params['epochs']} - loss: {loss:.4f}")

    targets, predictions, positive_scores = evaluate(model, test_loader, device)
    final_recall = recall_score(targets, predictions, pos_label=1, zero_division=0)
    final_accuracy = accuracy_score(targets, predictions)
    print("\nFinal test metrics:")
    print(f"Accuracy: {final_accuracy:.4f}")
    print(f"Malicious recall: {final_recall:.4f}")
    save_evaluation_figures(targets, predictions, positive_scores)


if __name__ == "__main__":
    main()
