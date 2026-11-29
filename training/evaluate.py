import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import BATCH_SIZE, MODEL_PATH, PROCESSED_DATASET_DIR, RESULTS_DIR
from training.model import load_model
from training.train import ParkingDataset, make_transform


def evaluate(model_path=MODEL_PATH, manifest_path=None, batch_size=BATCH_SIZE):
    if manifest_path is None:
        manifest_path = PROCESSED_DATASET_DIR / "manifest.csv"
    manifest_path = Path(manifest_path)
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Train the model before evaluation."
        )
    if not manifest_path.exists():
        raise FileNotFoundError(f"Processed dataset manifest not found: {manifest_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_path, device)
    dataset = ParkingDataset(manifest_path, make_transform(False))
    if len(dataset) == 0:
        raise RuntimeError("No valid processed crops were found.")
    test_samples_path = RESULTS_DIR / "test_samples.json"
    if not test_samples_path.exists():
        raise FileNotFoundError(
            "A held-out test split is not available. Run training to create it; "
            "evaluation will not use the training dataset as a substitute."
        )
    with test_samples_path.open("r", encoding="utf-8") as handle:
        test_paths = set(json.load(handle))
    test_indices = [
        index for index, row in enumerate(dataset.rows)
        if row["crop_path"] in test_paths
    ]
    if len(test_indices) == 0:
        raise RuntimeError("The saved test split contains no valid samples.")
    from torch.utils.data import Subset
    dataset = Subset(dataset, test_indices)
    loader = DataLoader(dataset, batch_size=batch_size)

    predictions = []
    labels = []
    with torch.no_grad():
        for images, targets in loader:
            outputs = model(images.to(device))
            predictions.extend(outputs.argmax(1).cpu().numpy().tolist())
            labels.extend(targets.numpy().tolist())

    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_occupied": float(precision),
        "recall_occupied": float(recall),
        "f1_occupied": float(f1),
        "test_samples": int(len(labels)),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "evaluation_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    with (RESULTS_DIR / "sample_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["crop_path", "true_label", "predicted_label", "correct"],
        )
        writer.writeheader()
        for index, prediction in zip(test_indices, predictions):
            true_label = int(dataset.dataset.rows[index]["label"])
            writer.writerow({
                "crop_path": dataset.dataset.rows[index]["crop_path"],
                "true_label": true_label,
                "predicted_label": int(prediction),
                "correct": bool(true_label == int(prediction)),
            })

    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    display = ConfusionMatrixDisplay(matrix, display_labels=["Vacant", "Occupied"])
    display.plot(cmap="Blues")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png")
    plt.close()

    print(json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained parking CNN.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    evaluate(args.model, args.manifest, args.batch_size)


if __name__ == "__main__":
    main()
