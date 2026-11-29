import json
from pathlib import Path

import cv2
import numpy as np
import torch

from preprocessing.extract_spaces import extract_space_crop
from training.model import load_model


def parse_regions(data):
    regions = data.get("regions", data) if isinstance(data, dict) else data
    if not isinstance(regions, list):
        raise ValueError("Parking regions must be a JSON list.")
    valid = []
    for region in regions:
        points = region.get("points") if isinstance(region, dict) else region
        if not isinstance(points, list) or len(points) < 3:
            continue
        try:
            polygon = np.asarray(points, dtype=np.float32)
        except (TypeError, ValueError):
            continue
        if polygon.ndim == 2 and polygon.shape[1] == 2 and np.isfinite(polygon).all():
            valid.append(polygon)
    if not valid:
        raise ValueError("The region file contains no valid polygons.")
    return valid


def load_regions(regions_path):
    regions_path = Path(regions_path)
    if not regions_path.exists():
        raise FileNotFoundError(f"Parking-region file not found: {regions_path}")
    with regions_path.open("r", encoding="utf-8") as handle:
        return parse_regions(json.load(handle))


def prepare_crop(image, polygon, crop_size=64):
    crop = extract_space_crop(image, polygon, crop_size)
    if crop is None:
        return None
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(crop.copy()).permute(2, 0, 1).float().div_(255)
    return tensor.sub_(0.5).div_(0.5).unsqueeze(0)


def summarize_statuses(statuses):
    occupied = sum(item["prediction"] == 1 for item in statuses)
    vacant = sum(item["prediction"] == 0 for item in statuses)
    total = len(statuses)
    return {
        "total": total,
        "occupied": occupied,
        "vacant": vacant,
        "occupancy_percent": occupied / total * 100.0 if total else 0.0,
    }


def detect_image(image, regions, model_path, crop_size=64):
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("A valid image is required.")
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. Train the model first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_path, device)
    processed = image.copy()
    statuses = []

    for polygon in regions:
        polygon = np.asarray(polygon, dtype=np.float32)
        if (
            polygon.ndim != 2
            or polygon.shape[1] != 2
            or len(polygon) < 3
            or not np.isfinite(polygon).all()
        ):
            raise ValueError("Each parking region must contain at least three finite x,y points.")
        if (
            np.any(polygon[:, 0] < 0)
            or np.any(polygon[:, 1] < 0)
            or np.any(polygon[:, 0] >= image.shape[1])
            or np.any(polygon[:, 1] >= image.shape[0])
        ):
            raise ValueError("Parking-region coordinates must lie inside the uploaded image.")
        tensor = prepare_crop(image, polygon, crop_size)
        if tensor is None:
            raise ValueError("A parking region has zero area and cannot be classified.")
        with torch.no_grad():
            probabilities = torch.softmax(model(tensor.to(device)), dim=1)
            prediction = int(probabilities.argmax(1).item())
            confidence = float(probabilities[0, prediction].item())
        color = (0, 0, 255) if prediction == 1 else (0, 220, 0)
        cv2.polylines(processed, [polygon.astype(np.int32)], True, color, 3)
        statuses.append({
            "label": "Occupied" if prediction == 1 else "Vacant",
            "prediction": prediction,
            "confidence": confidence,
        })

    if not statuses:
        raise ValueError("No valid parking spaces were found in the selected regions.")
    summary = summarize_statuses(statuses)
    return {
        "processed_image": processed,
        "statuses": statuses,
        **summary,
    }
