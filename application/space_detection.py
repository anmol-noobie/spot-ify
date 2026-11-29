from pathlib import Path

import cv2
import numpy as np
import torch

from training.space_detector import (
    DETECTION_THRESHOLD,
    FRAME_SIZE,
    ParkingSpaceDetector,
    decode_detections,
    fuse_tta_detections,
    letterbox_image,
    map_points_from_rotation,
)

TTA_ROTATIONS = (0, 90, 270)
TTA_LARGE_IMAGE_AREA = 1280 * 720
TTA_LARGE_FRAME_SIZE = (768, 768)
TTA_NMS_IOU = 0.45
# Below this many upright proposals the lot is almost certainly rotated out of the
# detector's trained orientation, so the extra views are worth their false positives.
TTA_AUTO_MIN_DETECTIONS = 8


def load_space_detector(model_path, device=None):
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Automatic parking-space detector not found: {model_path}. "
            "Run run.bat to train it from the PKLot annotations."
        )
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    checkpoint = torch.load(model_path, map_location=device)
    if checkpoint.get("architecture") != "ParkingSpaceDetector":
        raise ValueError(f"Unsupported parking-space detector checkpoint: {model_path}")
    model = ParkingSpaceDetector().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    frame_size = tuple(checkpoint.get("frame_size", FRAME_SIZE))
    return model, device, frame_size


def _detect_single_view(model, image, frame_size, device, threshold):
    frame, _, _, _ = letterbox_image(image, frame_size)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(((rgb - 0.5) / 0.5).transpose(2, 0, 1).copy())
    with torch.no_grad():
        centers, corners = model(tensor.unsqueeze(0).to(device))
    return decode_detections(
        centers, corners, image.shape, frame_size=frame_size, threshold=threshold
    )


def tta_views(image, frame_size, rotations=TTA_ROTATIONS):
    """Rotation/scale views used for test-time augmentation on large images."""
    frame_size = tuple(frame_size)
    large = np.prod(image.shape[:2]) >= TTA_LARGE_IMAGE_AREA
    larger = tuple(max(current, target) for current, target in zip(frame_size, TTA_LARGE_FRAME_SIZE))
    views = []
    for rotation in rotations:
        views.append((rotation, frame_size))
        if large and larger != frame_size:
            views.append((rotation, larger))
    return views


def _rotate_image(image, rotation):
    if rotation == 0:
        return image
    codes = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    if rotation not in codes:
        raise ValueError(f"Unsupported rotation: {rotation}")
    return cv2.rotate(image, codes[rotation])


def detect_parking_spaces(
    image,
    model_path,
    threshold=DETECTION_THRESHOLD,
    use_tta="auto",
    model=None,
    device=None,
    frame_size=None,
):
    """Detect parking-space polygons, optionally merging multi-orientation/scale views.

    Predictions from rotated and re-scaled views are mapped back to the original
    image coordinates and merged with polygon non-maximum suppression.
    """
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("A valid image is required.")
    if model is None:
        model, device, frame_size = load_space_detector(model_path, device)
    else:
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        frame_size = tuple(frame_size or FRAME_SIZE)

    upright = _detect_single_view(model, image, frame_size, device, threshold)
    if use_tta is False:
        return upright
    if use_tta not in {True, "auto"}:
        raise ValueError(f"Unsupported use_tta value: {use_tta!r}")
    if use_tta == "auto" and len(upright) >= TTA_AUTO_MIN_DETECTIONS:
        return upright

    detections = [(points, score, 0) for points, score in upright]
    for rotation, view_frame_size in tta_views(image, frame_size):
        if rotation == 0 and view_frame_size == tuple(frame_size):
            continue
        view = _rotate_image(image, rotation)
        view_detections = _detect_single_view(
            model, view, view_frame_size, device, threshold
        )
        for points, score in view_detections:
            detections.append(
                (map_points_from_rotation(points, rotation, image.shape), score, rotation)
            )
    return fuse_tta_detections(detections, iou_threshold=TTA_NMS_IOU)
