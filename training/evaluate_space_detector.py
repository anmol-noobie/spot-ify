"""Benchmark the parking-space locator with and without test-time augmentation.

Usage:
    python training/evaluate_space_detector.py --model models/space_detector.pth
    python training/evaluate_space_detector.py --compare models/baseline_backup/space_detector.pth models/space_detector_candidate.pth
    python training/evaluate_space_detector.py --photos unused/online_photos
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from application.space_detection import detect_parking_spaces, load_space_detector
from config import RAW_DATASET_DIR, RESULTS_DIR
from preprocessing.extract_spaces import find_annotation_image, parse_annotation
from training.space_detector import DETECTION_THRESHOLD, _polygon_iou
from training.train_space_detector import load_group_split

ONLINE_PHOTO_NAMES = ("empty_lot", "full_car_park", "big_aerial")


def _rotate_image(image, rotation):
    codes = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    return cv2.rotate(image, codes[rotation])


def _forward_points(points, rotation, shape):
    height, width = shape[:2]
    x, y = points[:, 0].copy(), points[:, 1].copy()
    if rotation == 0:
        return points
    if rotation == 90:
        return np.column_stack((height - 1 - y, x))
    if rotation == 180:
        return np.column_stack((width - 1 - x, height - 1 - y))
    return np.column_stack((y, width - 1 - x))


def evaluate_frames(
    model,
    device,
    frame_size,
    annotations,
    raw_root=RAW_DATASET_DIR,
    threshold=DETECTION_THRESHOLD,
    use_tta=False,
    frame_rotation=0,
):
    true_positive = false_positive = false_negative = 0
    proposals = 0
    for annotation in annotations:
        image_path = find_annotation_image(annotation, raw_root)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read parking image: {image_path}")
        actual = [space["points"] for space in parse_annotation(annotation)]
        if frame_rotation:
            original_shape = image.shape
            image = _rotate_image(image, frame_rotation)
            actual = [_forward_points(points, frame_rotation, original_shape) for points in actual]

        predictions = detect_parking_spaces(
            image,
            None,
            threshold=threshold,
            use_tta=use_tta,
            model=model,
            device=device,
            frame_size=frame_size,
        )
        proposals += len(predictions)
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
        "proposals": proposals,
        "proposals_per_frame": proposals / max(len(annotations), 1),
        "frames": len(annotations),
        "frame_rotation": frame_rotation,
        "tta": use_tta,
    }


def benchmark_model(model_path, annotations, device, threshold=DETECTION_THRESHOLD):
    model, device, frame_size = load_space_detector(model_path, device)
    upright = evaluate_frames(model, device, frame_size, annotations, threshold=threshold)
    upright_tta = evaluate_frames(
        model, device, frame_size, annotations, threshold=threshold, use_tta="auto"
    )
    rotated = evaluate_frames(
        model, device, frame_size, annotations, threshold=threshold, frame_rotation=90
    )
    rotated_tta = evaluate_frames(
        model, device, frame_size, annotations, threshold=threshold,
        use_tta="auto", frame_rotation=90,
    )
    return {
        "model": str(model_path),
        "frame_size": list(frame_size),
        "upright": upright,
        "upright_tta": upright_tta,
        "rotated90": rotated,
        "rotated90_tta": rotated_tta,
        "tta_mode": "auto (engages when upright proposals < 8)",
    }


def overlay(image, detections):
    canvas = image.copy()
    for polygon, score in detections:
        points = np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)
        color = (0, 200, 0) if score >= 0.5 else (0, 140, 255)
        cv2.polylines(canvas, [points], True, color, 2)
    return canvas


def benchmark_photos(photos_dir, model_paths, device, threshold=DETECTION_THRESHOLD):
    photos_dir = Path(photos_dir)
    report = {}
    results_dir = RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    for model_path in model_paths:
        tag = Path(model_path).stem
        model, device, frame_size = load_space_detector(model_path, device)
        for name in ONLINE_PHOTO_NAMES:
            matches = sorted(photos_dir.glob(f"{name}*"))
            matches = [path for path in matches if path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
            if not matches:
                report.setdefault(name, {})[tag] = {"missing": True}
                continue
            image = cv2.imread(str(matches[0]), cv2.IMREAD_COLOR)
            entry = {}
            for use_tta in (False, True):
                detections = detect_parking_spaces(
                    image, None, threshold=threshold, use_tta=use_tta,
                    model=model, device=device, frame_size=frame_size,
                )
                suffix = "tta" if use_tta else "raw"
                cv2.imwrite(
                    str(results_dir / f"online_{name}_{tag}_{suffix}.jpg"),
                    overlay(image, detections),
                )
                entry[suffix] = {"proposals": len(detections)}
            report.setdefault(name, {})[tag] = entry
    return report


def main():
    parser = argparse.ArgumentParser(description="Benchmark the parking-space locator.")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--compare", type=Path, nargs=2, default=None)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--threshold", type=float, default=DETECTION_THRESHOLD)
    parser.add_argument("--photos", type=Path, default=PROJECT_ROOT / "unused" / "online_photos")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    model_paths = args.compare or ([args.model] if args.model else [PROJECT_ROOT / "models" / "space_detector.pth"])
    split = load_group_split()
    annotations = split[args.split]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    report = {"split": args.split, "annotations": len(annotations), "models": {}}
    for model_path in model_paths:
        print(f"Evaluating {model_path} on {len(annotations)} held-out {args.split} frames...")
        report["models"][str(model_path)] = benchmark_model(
            model_path, annotations, device, threshold=args.threshold
        )

    photos_dir = Path(args.photos)
    if photos_dir.exists() and any(photos_dir.iterdir()):
        report["online_photos"] = benchmark_photos(
            photos_dir, model_paths, device, threshold=args.threshold
        )
    else:
        report["online_photos"] = {
            "status": "skipped",
            "reason": f"Online photo directory not found or empty: {photos_dir}",
        }
        print(f"WARNING: online photos not found in {photos_dir}; skipping photo benchmark.")

    print(json.dumps(report, indent=2))
    output = args.output or RESULTS_DIR / "space_detector_benchmark.json"
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"Benchmark written to {output}")


if __name__ == "__main__":
    main()
