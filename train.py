"""Train the PyTorch CNN and score the untouched UCI test partition."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import SEED, load_partition, split_development
from model import DigitCNN, LEVELS, normalize

ROOT = Path(__file__).resolve().parent
BATCH_SIZE = 64
LEARNING_RATE = 0.002
MIN_DELTA = 0.0001
STOP_PATIENCE = 8


def epoch(model, loader, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return loss_sum / total, correct / total


def classification_metrics(actual, predicted):
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (actual, predicted), 1)
    true_positive = matrix.diagonal()
    precision = np.divide(true_positive, matrix.sum(axis=0), out=np.zeros(10),
                          where=matrix.sum(axis=0) != 0)
    recall = np.divide(true_positive, matrix.sum(axis=1), out=np.zeros(10),
                       where=matrix.sum(axis=1) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(10),
                   where=(precision + recall) != 0)
    return {
        "accuracy": float(true_positive.sum() / matrix.sum()),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "confusion_matrix": matrix.tolist(),
        "per_class": [
            dict(digit=digit, precision=float(precision[digit]), recall=float(recall[digit]),
                 f1=float(f1[digit]), support=int(matrix[digit].sum()))
            for digit in range(10)
        ],
    }


def save_plots(output, history, metrics, train_pixels, train_labels):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axis = plt.subplots(figsize=(8.6, 4.6), layout="constrained")
    epochs = [row["epoch"] for row in history]
    axis.plot(epochs, [row["train_loss"] for row in history], color="#5A41A4", lw=2, label="Training")
    axis.plot(epochs, [row["validation_loss"] for row in history], color="#B74636", lw=2, label="Validation")
    axis.set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Training and validation loss")
    axis.legend()
    axis.grid(axis="y", alpha=0.24)
    fig.savefig(output / "loss_curves.png", dpi=165)
    plt.close(fig)

    matrix = np.asarray(metrics["confusion_matrix"])
    fig, axis = plt.subplots(figsize=(7.1, 6.2), layout="constrained")
    heatmap = axis.imshow(matrix, cmap="Purples", vmin=0)
    for row, col in np.ndindex(matrix.shape):
        value = matrix[row, col]
        axis.text(col, row, str(value), ha="center", va="center", fontsize=9,
                  color="white" if value > matrix.max() / 2 else "#262134")
    axis.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit", ylabel="True digit",
             title="Confusion matrix on the official test set")
    fig.colorbar(heatmap, ax=axis, fraction=0.045, pad=0.04, label="Number of images")
    fig.savefig(output / "confusion_matrix.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(7.1, 3.2), layout="constrained")
    for digit, axis in enumerate(axes.flat):
        sample = train_pixels[np.flatnonzero(train_labels == digit)[0]]
        axis.imshow(sample, cmap="gray", vmin=0, vmax=LEVELS, interpolation="nearest")
        axis.set_title(str(digit))
        axis.axis("off")
    fig.suptitle("One training image per digit")
    fig.savefig(output / "training_examples.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(SEED)
    pixels, labels = load_partition(args.data / "optdigits.tra")
    train, validation = split_development(labels)
    train_pixels = pixels[train].astype(np.float64) / LEVELS
    mean, std = float(train_pixels.mean()), float(train_pixels.std())
    if std <= 0:
        raise ValueError("The training images must have varying intensities.")
    print(f"Training: {len(train):,} | Validation: {len(validation):,}", flush=True)

    def loader(indices, shuffle=False):
        dataset = TensorDataset(normalize(pixels[indices], mean, std), torch.from_numpy(labels[indices]))
        return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader, validation_loader = loader(train, True), loader(validation)
    model = DigitCNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    best_loss, best_epoch, stale_epochs = float("inf"), 0, 0
    history = []
    checkpoint_path = args.output / "digit_cnn.pt"
    for number in range(1, args.epochs + 1):
        train_loss, train_accuracy = epoch(model, train_loader, loss_fn, optimizer)
        validation_loss, validation_accuracy = epoch(model, validation_loader, loss_fn)
        row = dict(epoch=number, train_loss=train_loss, validation_loss=validation_loss,
                   train_accuracy=train_accuracy, validation_accuracy=validation_accuracy,
                   learning_rate=optimizer.param_groups[0]["lr"])
        history.append(row)
        print(f"{number:02d} train {train_loss:.4f} / {train_accuracy:.1%} "
              f"validation {validation_loss:.4f} / {validation_accuracy:.1%}", flush=True)
        scheduler.step(validation_loss)
        if validation_loss < best_loss - MIN_DELTA:
            best_loss, best_epoch, stale_epochs = validation_loss, number, 0
            temporary = checkpoint_path.with_suffix(".tmp")
            torch.save(dict(weights=model.state_dict(), mean=mean, std=std, epoch=number), temporary)
            temporary.replace(checkpoint_path)
        else:
            stale_epochs += 1
        if stale_epochs >= STOP_PATIENCE:
            break

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    test_pixels, test_labels = load_partition(args.data / "optdigits.tes")
    with torch.inference_mode():
        predicted = model(normalize(test_pixels, mean, std)).argmax(dim=1).numpy()
    metrics = classification_metrics(test_labels, predicted)
    metrics.update(
        seed=SEED, batch_size=BATCH_SIZE, initial_learning_rate=LEARNING_RATE,
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        epoch_cap=args.epochs, epochs_completed=len(history), checkpoint=history[best_epoch - 1],
        normalization=dict(mean=mean, std=std),
        splits={
            "train": np.bincount(labels[train], minlength=10).tolist(),
            "validation": np.bincount(labels[validation], minlength=10).tolist(),
            "test": np.bincount(test_labels, minlength=10).tolist(),
        },
    )
    examples = {str(digit): test_pixels[np.flatnonzero(test_labels == digit)[0]].tolist()
                for digit in range(10)}
    (args.output / "examples.json").write_text(json.dumps(examples), encoding="utf-8")
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    save_plots(args.output, history, metrics, pixels[train], labels[train])
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Checkpoint epoch {best_epoch}. Test accuracy {metrics['accuracy']:.2%}; "
          f"macro F1 {metrics['f1_macro']:.4f}.", flush=True)


if __name__ == "__main__":
    main()
