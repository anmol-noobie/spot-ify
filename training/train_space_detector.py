import argparse
import json
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import RAW_DATASET_DIR, RESULTS_DIR, SPACE_DETECTOR_PATH
from preprocessing.extract_spaces import find_annotation_image, parse_annotation
from training.space_detector import (
    DETECTION_THRESHOLD,
    FRAME_SIZE,
    OUTPUT_STRIDE,
    ParkingSpaceDetector,
    _polygon_iou,
    build_targets,
    decode_detections,
    detector_loss,
    letterbox_image,
)


class AnnotatedFrameDataset(Dataset):
    def __init__(self, annotations, raw_root, augment=False):
        self.annotations = annotations
        self.raw_root = Path(raw_root)
        self.augment = augment

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        annotation_path = self.annotations[index]
        image_path = find_annotation_image(annotation_path, self.raw_root)
        if image_path is None:
            raise FileNotFoundError(f"No source image found for {annotation_path}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read parking image: {image_path}")
        image, scale, offset_x, offset_y = letterbox_image(image)
        spaces = parse_annotation(annotation_path)
        polygons = [
            space["points"] * scale + np.asarray([offset_x, offset_y], dtype=np.float32)
            for space in spaces
        ]
        if self.augment and random.random() < 0.5:
            image = cv2.flip(image, 1)
            polygons = [
                np.column_stack((FRAME_SIZE[0] - 1 - points[:, 0], points[:, 1]))
                for points in polygons
            ]
        if self.augment:
            image = cv2.convertScaleAbs(
                image,
                alpha=random.uniform(0.85, 1.15),
                beta=random.randint(-12, 12),
            )

        target_heatmap, target_offsets, positive_mask = build_targets(polygons)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image = (image - 0.5) / 0.5
        return (
            torch.from_numpy(image.transpose(2, 0, 1).copy()),
            torch.from_numpy(target_heatmap[None]),
            torch.from_numpy(target_offsets),
            torch.from_numpy(positive_mask[None]),
        )


def load_group_split(raw_root=RAW_DATASET_DIR):
    split_path = RESULTS_DIR / "split_summary.json"
    if not split_path.exists():
        raise FileNotFoundError(
            f"Classifier split summary not found: {split_path}. "
            "Run training/train.py first to create date-disjoint splits."
        )
    with split_path.open("r", encoding="utf-8") as handle:
        split_summary = json.load(handle)
    split_groups = {
        name: set(data["groups"])
        for name, data in split_summary.items()
        if name in {"train", "validation", "test"}
    }
    if set(split_groups) != {"train", "validation", "test"}:
        raise ValueError(f"Invalid group split in {split_path}")

    annotations = sorted(Path(raw_root).rglob("*.xml"))
    grouped = {name: [] for name in split_groups}
    for path in annotations:
        group_id = path.parent.relative_to(raw_root).as_posix()
        matches = [name for name, groups in split_groups.items() if group_id in groups]
        if len(matches) == 1:
            grouped[matches[0]].append(path)
    if any(not grouped[name] for name in grouped):
        raise ValueError(
            "The raw XML annotations do not cover every group in the saved split. "
            "Run preprocessing and CNN training again before training the space detector."
        )
    return grouped


def detection_metrics(
    model, annotations, raw_root, device, threshold=DETECTION_THRESHOLD
):
    dataset = AnnotatedFrameDataset(annotations, raw_root)
    true_positive = false_positive = false_negative = 0
    with torch.no_grad():
        for index in range(len(dataset)):
            image_tensor, _, _, _ = dataset[index]
            image_path = find_annotation_image(annotations[index], raw_root)
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Could not read parking image: {image_path}")
            center_logits, corner_offsets = model(image_tensor[None].to(device))
            predictions = decode_detections(
                center_logits,
                corner_offsets,
                image.shape,
                threshold=threshold,
            )
            actual = [space["points"] for space in parse_annotation(annotations[index])]
            unmatched = set(range(len(actual)))
            for polygon, _ in predictions:
                best_index = None
                best_iou = 0.0
                for candidate in unmatched:
                    iou = _polygon_iou(polygon, actual[candidate])
                    if iou > best_iou:
                        best_iou, best_index = iou, candidate
                if best_index is not None and best_iou >= 0.5:
                    true_positive += 1
                    unmatched.remove(best_index)
                else:
                    false_positive += 1
            false_negative += len(unmatched)

    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "precision_iou_50": precision,
        "recall_iou_50": recall,
        "f1_iou_50": f1,
        "true_positives": true_positive,
        "false_positives": false_positive,
        "false_negatives": false_negative,
        "frames": len(annotations),
    }



def train(epochs=30, batch_size=4):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    split = load_group_split()
    train_dataset = AnnotatedFrameDataset(split["train"], RAW_DATASET_DIR, augment=True)
    val_dataset = AnnotatedFrameDataset(split["validation"], RAW_DATASET_DIR)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ParkingSpaceDetector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    history = {"train_loss": [], "validation_f1_iou_50": []}
    best_f1 = -1.0
    best_epoch = 0
    SPACE_DETECTOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"Training space locator on {len(train_dataset)} frames; "
        f"validating on {len(val_dataset)} date-disjoint frames using {device}."
    )
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        seen = 0
        for images, heatmaps, offsets, positive_masks in train_loader:
            images = images.to(device)
            heatmaps = heatmaps.to(device)
            offsets = offsets.to(device)
            positive_masks = positive_masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            center_logits, corner_offsets = model(images)
            loss = detector_loss(
                center_logits,
                corner_offsets,
                heatmaps,
                offsets,
                positive_masks,
            )
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(images)
            seen += len(images)

        mean_loss = epoch_loss / max(seen, 1)
        model.eval()
        val_metrics = detection_metrics(
            model, split["validation"], RAW_DATASET_DIR, device
        )
        history["train_loss"].append(mean_loss)
        history["validation_f1_iou_50"].append(val_metrics["f1_iou_50"])
        print(
            f"Epoch {epoch + 1}/{epochs} - loss={mean_loss:.4f} "
            f"val_f1@0.5={val_metrics['f1_iou_50']:.4f} "
            f"precision={val_metrics['precision_iou_50']:.4f} "
            f"recall={val_metrics['recall_iou_50']:.4f}"
        )

        checkpoint = {
            "model_state": model.state_dict(),
            "architecture": "ParkingSpaceDetector",
            "epoch": epoch + 1,
            "validation_metrics": val_metrics,
            "frame_size": list(FRAME_SIZE),
            "output_stride": OUTPUT_STRIDE,
        }
        torch.save(checkpoint, SPACE_DETECTOR_PATH.parent / "space_detector_last.pth")
        if val_metrics["f1_iou_50"] > best_f1:
            best_f1 = val_metrics["f1_iou_50"]
            best_epoch = epoch + 1
            torch.save(checkpoint, SPACE_DETECTOR_PATH)

    model.eval()
    checkpoint = torch.load(SPACE_DETECTOR_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = detection_metrics(model, split["test"], RAW_DATASET_DIR, device)
    summary = {
        "device": str(device),
        "train_frames": len(split["train"]),
        "validation_frames": len(split["validation"]),
        "test_frames": len(split["test"]),
        "best_epoch": best_epoch,
        "best_validation_f1_iou_50": best_f1,
        "test": test_metrics,
    }
    with (RESULTS_DIR / "space_detection_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with (RESULTS_DIR / "space_detection_history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    plt.figure()
    plt.plot(range(1, epochs + 1), history["train_loss"], label="Train loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "space_detector_training_loss.png")
    plt.close()
    print(json.dumps(summary, indent=2))
    print(f"Space detector saved to: {SPACE_DETECTOR_PATH}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train the custom parking-space locator.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    train(args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
