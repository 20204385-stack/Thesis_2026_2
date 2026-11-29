"""Train the flow GCN and report metrics on the test split."""

import argparse
import gc
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_curve,
)
from torch import nn

from data import DirectionNeighborLoader, build_flow_graph, make_loader
from model import GCNClassifier


BASE_DIR = Path(__file__).resolve().parent
TRAIN_CSV = BASE_DIR / "unified_captures_train.csv"
TEST_CSV = BASE_DIR / "unified_captures_test.csv"


def train_epoch(
    model: GCNClassifier,
    loader: DirectionNeighborLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    malicious_node_weight: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(batch.x, batch.edge_index)[: batch.batch_size]
        targets = batch.y[: batch.batch_size]

        # Only seed nodes contribute to the loss. Malicious seed nodes receive
        # the requested node-mask weight through their per-target weights.
        seed_mask = torch.ones_like(targets, dtype=torch.bool)
        node_weights = torch.ones_like(targets, dtype=torch.float32)
        node_weights.masked_fill_(seed_mask & targets.eq(1), malicious_node_weight)

        per_node_loss = criterion(logits, targets)
        weighted_loss = (per_node_loss * node_weights).sum() / node_weights.sum()
        weighted_loss.backward()
        optimizer.step()
        total_loss += weighted_loss.item() * batch.batch_size
        total_examples += batch.batch_size
    return total_loss / total_examples


@torch.no_grad()
def evaluate(
    model: GCNClassifier, loader: DirectionNeighborLoader, device: torch.device
) -> tuple[list[int], list[int], list[float]]:
    model.eval()
    predictions = []
    targets = []
    positive_scores = []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index)[: batch.batch_size]
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        targets.extend(batch.y[: batch.batch_size].cpu().tolist())
        positive_scores.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())

    return targets, predictions, positive_scores


def save_evaluation_figures(
    targets: list[int], predictions: list[int], positive_scores: list[float]
) -> None:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    figures_dir = BASE_DIR / "figures"
    confusion_path = figures_dir / "confusion_matrix" / f"confusion_matrix_{run_id}.png"
    roc_path = figures_dir / "roc_curve" / f"roc_curve_{run_id}.png"

    matrix = confusion_matrix(targets, predictions, labels=[0, 1])
    confusion_path.parent.mkdir(parents=True, exist_ok=True)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Benign/Background", "Malicious"],
    )
    display.plot(cmap="Blues", values_format="d")
    display.figure_.tight_layout()
    display.figure_.savefig(confusion_path, dpi=150)
    plt.close(display.figure_)

    roc_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()
    if len(set(targets)) == 2:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=TRAIN_CSV)
    parser.add_argument("--test-csv", type=Path, default=TEST_CSV)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--malicious-node-weight", type=float, default=2.0)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.hidden_dim < 1:
        parser.error("--epochs, --batch-size, and --hidden-dim must be positive.")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive.")
    if args.malicious_node_weight <= 0:
        parser.error("--malicious-node-weight must be positive.")
    if not args.train_csv.is_file():
        raise FileNotFoundError(f"Training CSV not found: {args.train_csv}")
    if not args.test_csv.is_file():
        raise FileNotFoundError(f"Test CSV not found: {args.test_csv}")

    train_frame = pd.read_csv(args.train_csv)
    train_data = build_flow_graph(train_frame, "Training split")
    del train_frame
    train_loader = make_loader(train_data, args.batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GCNClassifier(train_data.num_features, args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss(reduction="none")

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, criterion, device, args.malicious_node_weight)
        print(f"Epoch {epoch:02d}/{args.epochs} - loss: {loss:.4f}")

    del train_loader, train_data
    gc.collect()

    test_frame = pd.read_csv(args.test_csv)
    test_data = build_flow_graph(test_frame, "Test split")
    del test_frame
    test_loader = make_loader(test_data, args.batch_size, shuffle=False)

    targets, predictions, positive_scores = evaluate(model, test_loader, device)
    class_labels = [0, 1]
    class_names = ["Benign/Background", "Malicious"]
    matrix = confusion_matrix(targets, predictions, labels=class_labels)

    print("\nTest metrics:")
    print(f"Accuracy: {accuracy_score(targets, predictions):.4f}")
    print(
        "F1 score (malicious): "
        f"{f1_score(targets, predictions, pos_label=1, zero_division=0):.4f}"
    )
    print("\nPer-class metrics:")
    print(
        classification_report(
            targets,
            predictions,
            labels=class_labels,
            target_names=class_names,
            zero_division=0,
            digits=4,
        )
    )
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(f"{'':20}{class_names[0]:>22}{class_names[1]:>14}")
    for class_name, counts in zip(class_names, matrix):
        print(f"{class_name:20}{counts[0]:>22,}{counts[1]:>14,}")
    save_evaluation_figures(targets, predictions, positive_scores)
    del test_loader, test_data
    gc.collect()


if __name__ == "__main__":
    main()
