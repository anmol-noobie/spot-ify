"""Upgraded parking-space locator trainer.

Trains on square 512x512 letterboxed frames with quarter-turn, flip, zoom-crop,
small-rotation, anisotropic-stretch and colour augmentation for 80 epochs with a
cosine learning-rate schedule. The best checkpoint is selected by the mean of
upright and 90-degree-rotated validation F1 and saved to
``models/space_detector_candidate.pth`` so the shipped model is never touched.

Usage:
    python training/train_space_detector_upgraded.py --epochs 80
"""

import argparse
import json
import random
import sys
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

from config import MODELS_DIR, RAW_DATASET_DIR, RESULTS_DIR
from preprocessing.extract_spaces import find_annotation_image, parse_annotation
from training.space_detector import (
    DETECTION_THRESHOLD,
    OUTPUT_STRIDE,
    ParkingSpaceDetector,
    _polygon_iou,
    build_targets,
    decode_detections,
    detector_loss,
    letterbox_image,
)
from training.train_space_detector import load_group_split

FRAME_SIZE = (512, 512)
CANDIDATE_PATH = MODELS_DIR / "space_detector_candidate.pth"
RESULTS_PREFIX = "space_detection_candidate"


def _rotate_points(points, rotation, size):
    if isinstance(size, (tuple, list)):
        height, width = size[:2]
    else:
        height = width = size
    points = np.asarray(points, dtype=np.float32)
    x, y = points[:, 0].copy(), points[:, 1].copy()
    if rotation == 0:
        return points
    if rotation == 90:
        return np.column_stack((height - 1 - y, x))
    if rotation == 180:
        return np.column_stack((width - 1 - x, height - 1 - y))
    return np.column_stack((y, width - 1 - x))


def _rotate_image(image, rotation):
    codes = {
        0: None,
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    if codes[rotation] is None:
        return image
    return cv2.rotate(image, codes[rotation])


def _clean_polygons(polygons, size):
    kept = []
    for points in polygons:
        points = np.asarray(points, dtype=np.float32)
        center = points.mean(axis=0)
        if not (0 <= center[0] <= size - 1 and 0 <= center[1] <= size - 1):
            continue
        points = np.clip(points, 0, size - 1)
        if abs(cv2.contourArea(points)) >= 150:
            kept.append(points)
    return kept


def augment_frame(image, polygons, frame_size=FRAME_SIZE):
    """Apply the upgraded augmentation stack to a letterboxed frame + polygons."""
    width, height = frame_size

    # Zoom-crop: random sub-window upsampled back to the full canvas.
    if random.random() < 0.7:
        crop_width = int(width * random.uniform(0.72, 1.0))
        crop_height = int(height * random.uniform(0.72, 1.0))
        x0 = random.randint(0, width - crop_width)
        y0 = random.randint(0, height - crop_height)
        image = cv2.resize(
            image[y0:y0 + crop_height, x0:x0 + crop_width],
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
        polygons = [
            (points - np.asarray([x0, y0], dtype=np.float32))
            * np.asarray([width / crop_width, height / crop_height], dtype=np.float32)
            for points in polygons
        ]

    # Small rotation around the canvas centre.
    if random.random() < 0.7:
        angle = random.uniform(-8.0, 8.0)
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        image = cv2.warpAffine(
            image, matrix, (width, height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
        )
        polygons = [cv2.transform(points[None], matrix)[0] for points in polygons]

    # Anisotropic stretch.
    if random.random() < 0.5:
        scale_x = random.uniform(0.9, 1.1)
        scale_y = random.uniform(0.9, 1.1)
        matrix = np.asarray(
            [[scale_x, 0, (1 - scale_x) * width / 2],
             [0, scale_y, (1 - scale_y) * height / 2]],
            dtype=np.float32,
        )
        image = cv2.warpAffine(
            image, matrix, (width, height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
        )
        polygons = [cv2.transform(points[None], matrix)[0] for points in polygons]

    polygons = _clean_polygons(polygons, width)

    # Quarter turns keep the square canvas unchanged.
    if random.random() < 0.75:
        rotation = random.choice((90, 180, 270))
        image = _rotate_image(image, rotation)
        polygons = [_rotate_points(points, rotation, width) for points in polygons]

    if random.random() < 0.5:
        image = cv2.flip(image, 1)
        polygons = [
            np.column_stack((width - 1 - points[:, 0], points[:, 1]))
            for points in polygons
        ]

    if random.random() < 0.8:
        image = cv2.convertScaleAbs(
            image,
            alpha=random.uniform(0.8, 1.2),
            beta=random.randint(-15, 15),
        )

    return image, _clean_polygons(polygons, width)


class UpgradedFrameDataset(Dataset):
    def __init__(self, annotations, raw_root, augment=False, frame_size=FRAME_SIZE):
        self.annotations = annotations
        self.raw_root = Path(raw_root)
        self.augment = augment
        self.frame_size = tuple(frame_size)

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
        image, scale, offset_x, offset_y = letterbox_image(image, self.frame_size)
        polygons = [
            space["points"] * scale + np.asarray([offset_x, offset_y], dtype=np.float32)
            for space in parse_annotation(annotation_path)
        ]
        if self.augment:
            image, polygons = augment_frame(image, polygons, self.frame_size)

        target_heatmap, target_offsets, positive_mask = build_targets(
            polygons, frame_size=self.frame_size, stride=OUTPUT_STRIDE
        )
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image = (image - 0.5) / 0.5
        return (
            torch.from_numpy(image.transpose(2, 0, 1).copy()),
            torch.from_numpy(target_heatmap[None]),
            torch.from_numpy(target_offsets),
            torch.from_numpy(positive_mask[None]),
        )


def detection_metrics(
    model, annotations, device, frame_size=FRAME_SIZE,
    threshold=DETECTION_THRESHOLD, rotation=0,
):
    true_positive = false_positive = false_negative = 0
    with torch.no_grad():
        for annotation in annotations:
            image_path = find_annotation_image(annotation, RAW_DATASET_DIR)
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Could not read parking image: {image_path}")
            actual = [space["points"] for space in parse_annotation(annotation)]
            if rotation:
                original_shape = image.shape
                image = _rotate_image(image, rotation)
                actual = [_rotate_points(points, rotation, original_shape) for points in actual]

            frame, _, _, _ = letterbox_image(image, frame_size)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensor = torch.from_numpy(((rgb - 0.5) / 0.5).transpose(2, 0, 1).copy())
            center_logits, corner_offsets = model(tensor[None].to(device))
            predictions = decode_detections(
                center_logits,
                corner_offsets,
                image.shape,
                frame_size=frame_size,
                threshold=threshold,
            )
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
        "frame_rotation": rotation,
    }


def _combine_metrics(model, annotations, device, frame_size, threshold):
    upright = detection_metrics(model, annotations, device, frame_size, threshold, rotation=0)
    rotated = detection_metrics(model, annotations, device, frame_size, threshold, rotation=90)
    combined = (upright["f1_iou_50"] + rotated["f1_iou_50"]) / 2
    return {"upright": upright, "rotated90": rotated, "combined_f1": combined}


def train(epochs=80, batch_size=4, output_path=CANDIDATE_PATH, results_prefix=RESULTS_PREFIX):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    split = load_group_split()
    train_dataset = UpgradedFrameDataset(split["train"], RAW_DATASET_DIR, augment=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_annotations = split["validation"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ParkingSpaceDetector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )
    history = {
        "train_loss": [],
        "learning_rate": [],
        "validation_f1_iou_50": [],
        "validation_f1_rotated": [],
        "validation_f1_combined": [],
    }
    best_combined = -1.0
    best_epoch = 0
    best_metrics = None
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"Training upgraded locator on {len(train_dataset)} frames; validating on "
        f"{len(val_annotations)} date-disjoint frames using {device} at {FRAME_SIZE}."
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
                center_logits, corner_offsets, heatmaps, offsets, positive_masks
            )
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(images)
            seen += len(images)

        mean_loss = epoch_loss / max(seen, 1)
        learning_rate = optimizer.param_groups[0]["lr"]
        model.eval()
        metrics = _combine_metrics(
            model, val_annotations, device, FRAME_SIZE, DETECTION_THRESHOLD
        )
        history["train_loss"].append(mean_loss)
        history["learning_rate"].append(learning_rate)
        history["validation_f1_iou_50"].append(metrics["upright"]["f1_iou_50"])
        history["validation_f1_rotated"].append(metrics["rotated90"]["f1_iou_50"])
        history["validation_f1_combined"].append(metrics["combined_f1"])
        print(
            f"Epoch {epoch + 1}/{epochs} - loss={mean_loss:.4f} lr={learning_rate:.2e} "
            f"val_f1={metrics['upright']['f1_iou_50']:.4f} "
            f"val_f1_rot90={metrics['rotated90']['f1_iou_50']:.4f} "
            f"combined={metrics['combined_f1']:.4f}",
            flush=True,
        )

        checkpoint = {
            "model_state": model.state_dict(),
            "architecture": "ParkingSpaceDetector",
            "epoch": epoch + 1,
            "validation_metrics": metrics,
            "frame_size": list(FRAME_SIZE),
            "output_stride": OUTPUT_STRIDE,
            "augmentation": "quarter-turn+flip+zoom-crop+rotation+stretch",
            "schedule": "cosine",
        }
        torch.save(checkpoint, output_path.parent / f"{output_path.stem}_last.pth")
        if metrics["combined_f1"] > best_combined:
            best_combined = metrics["combined_f1"]
            best_epoch = epoch + 1
            best_metrics = metrics
            torch.save(checkpoint, output_path)
        scheduler.step()

    checkpoint = torch.load(output_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    test_metrics = _combine_metrics(
        model, split["test"], device, FRAME_SIZE, DETECTION_THRESHOLD
    )
    summary = {
        "device": str(device),
        "frame_size": list(FRAME_SIZE),
        "epochs": epochs,
        "batch_size": batch_size,
        "train_frames": len(split["train"]),
        "validation_frames": len(val_annotations),
        "test_frames": len(split["test"]),
        "best_epoch": best_epoch,
        "best_combined_validation_f1": best_combined,
        "best_validation": best_metrics,
        "test": test_metrics,
    }
    with (RESULTS_DIR / f"{results_prefix}_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with (RESULTS_DIR / f"{results_prefix}_history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    plt.figure()
    plt.plot(range(1, epochs + 1), history["train_loss"], label="Train loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"{results_prefix}_training_loss.png")
    plt.close()
    print(json.dumps(summary, indent=2))
    print(f"Candidate checkpoint: {output_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train the upgraded parking-space locator.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, default=CANDIDATE_PATH)
    parser.add_argument("--results-prefix", default=RESULTS_PREFIX)
    args = parser.parse_args()
    train(args.epochs, args.batch_size, args.output, args.results_prefix)


if __name__ == "__main__":
    main()
