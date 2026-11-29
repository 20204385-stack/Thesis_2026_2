import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, auc, roc_curve
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from data import FEATURE_COLUMNS, FlowSequenceDataset
from model import FlowLSTM


def create_weighted_sequence_sampler(
    labels: torch.Tensor, seed: int
) -> tuple[WeightedRandomSampler, int, int]:
    """Sample sequence positions with equal expected probability per class."""
    integer_labels = labels.to(torch.int64)
    class_counts = torch.bincount(integer_labels, minlength=2)
    if integer_labels.numel() == 0 or torch.any(class_counts == 0):
        raise ValueError(
            "Weighted sampling requires training sequences from both target classes."
        )

    sample_weights = class_counts[integer_labels].to(torch.double).reciprocal()
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(integer_labels),
        replacement=True,
        generator=generator,
    )
    return sampler, int(class_counts[0].item()), int(class_counts[1].item())


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for sequences, labels in loader:
        sequences = sequences.to(device)
        labels = labels.to(device).unsqueeze(1)

        optimizer.zero_grad()
        logits = model(sequences)
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    confusion_matrix = np.zeros((2, 2), dtype=np.int64)
    targets = []
    positive_scores = []

    with torch.no_grad():
        for sequences, labels in loader:
            sequences = sequences.to(device)
            labels = labels.to(device).bool()
            logits = model(sequences).squeeze(1)
            predictions = logits >= 0

            true_positives = (predictions & labels).sum().item()
            false_positives = (predictions & ~labels).sum().item()
            false_negatives = (~predictions & labels).sum().item()
            true_negatives = (~predictions & ~labels).sum().item()
            confusion_matrix += np.array(
                [
                    [true_negatives, false_positives],
                    [false_negatives, true_positives],
                ],
                dtype=np.int64,
            )
            targets.extend(labels.cpu().numpy().astype(np.int64).tolist())
            positive_scores.extend(torch.sigmoid(logits).cpu().numpy().tolist())

    return confusion_matrix, np.asarray(targets), np.asarray(positive_scores)


def save_evaluation_figures(
    targets: np.ndarray, confusion_matrix: np.ndarray, positive_scores: np.ndarray
) -> None:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    figures_dir = Path(__file__).resolve().parent / "figures"
    confusion_path = figures_dir / "confusion_matrix" / f"confusion_matrix_{run_id}.png"
    roc_path = figures_dir / "roc_curve" / f"roc_curve_{run_id}.png"

    confusion_path.parent.mkdir(parents=True, exist_ok=True)
    display = ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix,
        display_labels=["Benign/Background", "Malicious"],
    )
    display.plot(cmap="Blues", values_format="d")
    display.figure_.tight_layout()
    display.figure_.savefig(confusion_path, dpi=150)
    plt.close(display.figure_)

    roc_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()
    if len(np.unique(targets)) == 2:
        false_positive_rate, true_positive_rate, _ = roc_curve(
            targets, positive_scores
        )
        roc_auc = auc(false_positive_rate, true_positive_rate)
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"ROC curve (AUC = {roc_auc:.4f})",
        )
        axis.plot([0, 1], [0, 1], "k--", label="Chance")
        axis.legend(loc="lower right")
    else:
        axis.text(
            0.5,
            0.5,
            "ROC curve unavailable: test split contains only one class",
            ha="center",
            va="center",
            wrap=True,
        )
    axis.set(xlabel="False Positive Rate", ylabel="True Positive Rate")
    axis.set_title("ROC Curve")
    figure.tight_layout()
    figure.savefig(roc_path, dpi=150)
    plt.close(figure)
    print(f"Saved confusion matrix figure to {confusion_path}")
    print(f"Saved ROC curve figure to {roc_path}")


def metrics_from_confusion_matrix(
    confusion_matrix: np.ndarray,
) -> tuple[float, float]:
    true_negatives, false_positives = confusion_matrix[0]
    false_negatives, true_positives = confusion_matrix[1]
    total = confusion_matrix.sum()
    accuracy = (true_positives + true_negatives) / total
    f1_denominator = 2 * true_positives + false_positives + false_negatives
    f1_score = 2 * true_positives / f1_denominator if f1_denominator else 0.0
    return accuracy, f1_score


def print_final_metrics(confusion_matrix: np.ndarray) -> None:
    total = confusion_matrix.sum()
    accuracy, _ = metrics_from_confusion_matrix(confusion_matrix)
    class_names = ("Benign/Background (0)", "Malicious (1)")

    print("\nFinal test metrics")
    print(f"Overall accuracy: {accuracy:.4f}")
    print(
        f"{'Class':<24} {'Accuracy':>10} {'Precision':>10} "
        f"{'Recall':>10} {'F1-score':>10} {'Support':>10}"
    )
    for class_index, class_name in enumerate(class_names):
        true_positive = confusion_matrix[class_index, class_index]
        false_positive = confusion_matrix[:, class_index].sum() - true_positive
        false_negative = confusion_matrix[class_index, :].sum() - true_positive
        true_negative = total - true_positive - false_positive - false_negative

        class_accuracy = (
            (true_positive + true_negative) / total if total else 0.0
        )
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1_denominator = precision + recall
        f1_score = (
            2 * precision * recall / f1_denominator if f1_denominator else 0.0
        )
        support = confusion_matrix[class_index, :].sum()
        print(
            f"{class_name:<24} {class_accuracy:>10.4f} {precision:>10.4f} "
            f"{recall:>10.4f} {f1_score:>10.4f} {support:>10}"
        )

    print("\nConfusion matrix (rows = actual, columns = predicted)")
    print("                    Predicted 0  Predicted 1")
    print(
        f"Actual 0 (Benign)   {confusion_matrix[0, 0]:>11} "
        f"{confusion_matrix[0, 1]:>12}"
    )
    print(
        f"Actual 1 (Malicious){confusion_matrix[1, 0]:>12} "
        f"{confusion_matrix[1, 1]:>12}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an LSTM binary classifier on chronological network flows."
    )
    parser.add_argument(
        "--train-csv", type=Path, default=Path("unified_captures_train.csv")
    )
    parser.add_argument(
        "--test-csv", type=Path, default=Path("unified_captures_test.csv")
    )
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--best-hyperparameters",
        type=Path,
        help="Load model and training settings from tune.py's JSON output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.best_hyperparameters is not None:
        tuned_parameters = json.loads(
            args.best_hyperparameters.read_text(encoding="utf-8")
        )
        if not isinstance(tuned_parameters, dict):
            raise ValueError("The hyperparameter file must contain a JSON object.")
        for name in (
            "window_size",
            "epochs",
            "batch_size",
            "learning_rate",
            "hidden_dim",
            "num_layers",
            "dropout",
            "weight_decay",
            "seed",
        ):
            if name in tuned_parameters:
                setattr(args, name, tuned_parameters[name])

    if args.window_size < 1:
        raise ValueError("window_size must be at least 1")
    if args.epochs < 1:
        raise ValueError("epochs must be at least 1")
    if args.batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if args.learning_rate <= 0:
        raise ValueError("learning_rate must be greater than 0")
    if args.hidden_dim < 1 or args.num_layers < 1:
        raise ValueError("hidden_dim and num_layers must be at least 1")
    if not 0 <= args.dropout < 1:
        raise ValueError("dropout must be in the range [0, 1)")
    if args.weight_decay < 0:
        raise ValueError("weight_decay must be non-negative")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_dataset = FlowSequenceDataset(args.train_csv, args.window_size)
    test_dataset = FlowSequenceDataset(args.test_csv, args.window_size)
    training_window_labels = train_dataset.labels[train_dataset.window_size - 1 :]
    train_sampler, negatives, positives = create_weighted_sequence_sampler(
        training_window_labels, args.seed
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, sampler=train_sampler
    )
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dropout = args.dropout if args.num_layers > 1 else 0.0
    model = FlowLSTM(
        input_dim=len(FEATURE_COLUMNS),
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=dropout,
    ).to(device)
    positive_weight = torch.tensor(
        [negatives / positives], dtype=torch.float32, device=device
    )
    loss_function = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    print(f"Training on {device}")
    print(
        f"Training sequence counts: benign/background={negatives}, "
        f"malicious={positives}; positive loss weight={positive_weight.item():.4f}; "
        "weighted sequence sampling enabled"
    )
    final_confusion_matrix = None
    final_targets = None
    final_positive_scores = None
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, loss_function, optimizer, device
        )
        (
            final_confusion_matrix,
            final_targets,
            final_positive_scores,
        ) = evaluate(model, test_loader, device)
        accuracy, f1_score = metrics_from_confusion_matrix(final_confusion_matrix)
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Test Accuracy: {accuracy:.4f} | "
            f"Test F1: {f1_score:.4f}"
        )
    if (
        final_confusion_matrix is not None
        and final_targets is not None
        and final_positive_scores is not None
    ):
        print_final_metrics(final_confusion_matrix)
        save_evaluation_figures(
            final_targets, final_confusion_matrix, final_positive_scores
        )


if __name__ == "__main__":
    main()
