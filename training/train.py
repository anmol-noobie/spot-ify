import argparse
import csv
import itertools
import json
import math
import random
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, MODEL_PATH, PROCESSED_DATASET_DIR,
    RESULTS_DIR, RANDOM_SEED, MANUAL_TEST_DIR, TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
)
from training.model import ParkingCNN, save_model


class ParkingDataset(Dataset):
    def __init__(self, manifest_path, transform=None):
        self.rows = []
        with open(manifest_path, "r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                for field in ("crop_path", "source_image", "source_annotation"):
                    value = row.get(field)
                    if value and _is_within(Path(value), MANUAL_TEST_DIR):
                        raise ValueError(
                            "Manual test images are forbidden in training and evaluation manifests."
                        )
                if Path(row["crop_path"]).exists():
                    self.rows.append(row)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = cv2.imread(row["crop_path"], cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read crop: {row['crop_path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image)
        return image, int(row["label"])


def make_transform(training=False):
    items = [transforms.ToPILImage()]
    if training:
        items += [transforms.RandomHorizontalFlip(p=0.2), transforms.ColorJitter(0.1, 0.1)]
    items += [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    return transforms.Compose(items)


def _is_within(path, parent):
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def split_indices(dataset):
    labels = np.array([int(row["label"]) for row in dataset.rows])
    indices = np.arange(len(dataset.rows))
    groups = np.array([
        row.get("group_id") or Path(row["source_image"]).parent.as_posix()
        for row in dataset.rows
    ])
    group_names = np.unique(groups)
    if len(indices) < 3 or len(group_names) < 3:
        return None

    group_count = len(group_names)
    test_group_count = max(1, math.ceil(TEST_RATIO * group_count))
    val_group_count = max(
        1,
        math.ceil(VAL_RATIO / (1.0 - TEST_RATIO) * (group_count - test_group_count)),
    )
    group_labels = {
        group: np.bincount(labels[groups == group], minlength=2)
        for group in group_names
    }
    overall_occupied_ratio = float(labels.mean())
    best = None

    def consider(test_groups, val_groups):
        nonlocal best
        test_group_set = set(test_groups)
        val_group_set = set(val_groups)
        train_groups = [
            group for group in group_names
            if group not in test_group_set and group not in val_group_set
        ]
        if not train_groups:
            return
        partitions = (train_groups, list(val_groups), list(test_groups))
        counts = [
            sum((group_labels[group] for group in partition), np.zeros(2, dtype=int))
            for partition in partitions
        ]
        if any(np.any(count == 0) for count in counts):
            return
        sizes = np.asarray([count.sum() for count in counts], dtype=np.float64)
        ratios = sizes / len(indices)
        targets = np.asarray([TRAIN_RATIO, VAL_RATIO, TEST_RATIO])
        occupied_ratios = np.asarray([count[1] / count.sum() for count in counts])
        size_error = np.square(ratios - targets).sum()
        class_balance_error = np.square(occupied_ratios - overall_occupied_ratio).mean()
        score = float(size_error + 0.5 * class_balance_error)
        if best is None or score < best[0]:
            best = (score, partitions)

    if group_count <= 16:
        for test_groups in itertools.combinations(group_names, test_group_count):
            remaining = [group for group in group_names if group not in test_groups]
            for val_groups in itertools.combinations(remaining, val_group_count):
                consider(test_groups, val_groups)
    else:
        splitter = GroupShuffleSplit(
            n_splits=5000,
            test_size=TEST_RATIO,
            random_state=RANDOM_SEED,
        )
        for train_val_idx, test_idx in splitter.split(indices, labels, groups):
            remaining_groups = np.unique(groups[train_val_idx])
            val_count = max(
                1,
                math.ceil(VAL_RATIO / (TRAIN_RATIO + VAL_RATIO) * len(remaining_groups)),
            )
            for val_groups in itertools.islice(
                itertools.combinations(remaining_groups, val_count), 100
            ):
                consider(np.unique(groups[test_idx]), val_groups)

    if best is None:
        raise RuntimeError(
            "Could not create train, validation, and test splits with both classes "
            "while keeping capture-date groups separate. Increase the dataset subset."
        )
    train_groups, val_groups, test_groups = best[1]
    return tuple(
        np.flatnonzero(np.isin(groups, partition))
        for partition in (train_groups, val_groups, test_groups)
    )


def train(epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, subset=None):
    torch.manual_seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    manifest = PROCESSED_DATASET_DIR / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(
            f"Processed manifest not found: {manifest}. Run preprocessing first."
        )
    dataset = ParkingDataset(manifest, make_transform(False))
    if subset:
        dataset.rows = dataset.rows[:subset]
    if len(dataset) < 6:
        raise RuntimeError("At least six processed crops are required for training.")

    split = split_indices(dataset)
    if split is None:
        raise RuntimeError(
            "At least three independent capture-date groups are required to prevent leakage."
        )
    train_idx, val_idx, test_idx = split

    train_dataset = ParkingDataset(manifest, make_transform(True))
    train_dataset.rows = [dataset.rows[index] for index in train_idx]
    val_dataset = ParkingDataset(manifest, make_transform(False))
    val_dataset.rows = [dataset.rows[index] for index in val_idx]
    test_dataset = ParkingDataset(manifest, make_transform(False))
    test_dataset.rows = [dataset.rows[index] for index in test_idx]

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ParkingCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_accuracy = -1.0
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    split_summary = {}
    for name, split_dataset, split_indices_value in (
        ("train", train_dataset, train_idx),
        ("validation", val_dataset, val_idx),
        ("test", test_dataset, test_idx),
    ):
        split_labels = [int(dataset.rows[index]["label"]) for index in split_indices_value]
        split_summary[name] = {
            "samples": len(split_labels),
            "vacant": split_labels.count(0),
            "occupied": split_labels.count(1),
            "groups": sorted({
                dataset.rows[index].get("group_id")
                or Path(dataset.rows[index]["source_image"]).parent.as_posix()
                for index in split_indices_value
            }),
        }
    with (RESULTS_DIR / "split_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(split_summary, handle, indent=2)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * labels.size(0)
            train_correct += (outputs.argmax(1) == labels).sum().item()
            train_total += labels.size(0)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * labels.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        train_acc = train_correct / max(train_total, 1)
        val_acc = val_correct / max(val_total, 1)
        history["train_loss"].append(train_loss / max(train_total, 1))
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss / max(val_total, 1))
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch + 1}/{epochs} - train_acc={train_acc:.4f} val_acc={val_acc:.4f}")

        save_model(
            model,
            MODEL_PATH.parent / "checkpoint_last.pth",
            optimizer=optimizer,
            epoch=epoch + 1,
            validation_accuracy=val_acc,
        )
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            save_model(
                model,
                MODEL_PATH,
                optimizer=optimizer,
                epoch=epoch + 1,
                validation_accuracy=val_acc,
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "training_history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    test_paths = [dataset.rows[index]["crop_path"] for index in test_idx]
    with (RESULTS_DIR / "test_samples.json").open("w", encoding="utf-8") as handle:
        json.dump(test_paths, handle)

    epochs_range = range(1, epochs + 1)
    plt.figure()
    plt.plot(epochs_range, history["train_acc"], label="Train")
    plt.plot(epochs_range, history["val_acc"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_accuracy.png")
    plt.close()

    plt.figure()
    plt.plot(epochs_range, history["train_loss"], label="Train")
    plt.plot(epochs_range, history["val_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_loss.png")
    plt.close()

    print(f"Best validation accuracy: {best_accuracy:.4f}")
    print(f"Model saved to: {MODEL_PATH}")
    return history


def main():
    parser = argparse.ArgumentParser(description="Train the lightweight parking CNN.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--subset", type=int, default=None)
    args = parser.parse_args()
    train(args.epochs, args.batch_size, args.learning_rate, args.subset)


if __name__ == "__main__":
    main()
