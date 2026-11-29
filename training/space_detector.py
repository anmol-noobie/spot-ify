import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


FRAME_SIZE = (512, 288)
OUTPUT_STRIDE = 4
DETECTION_THRESHOLD = 0.35


class ConvBlock(nn.Module):
    def __init__(self, input_channels, output_channels, stride=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs):
        return self.layers(inputs)


class ParkingSpaceDetector(nn.Module):
    """Predicts a center heatmap and four corner offsets for each parking space."""

    def __init__(self):
        super().__init__()
        self.stem = ConvBlock(3, 32, stride=2)
        self.encoder = ConvBlock(32, 64, stride=2)
        self.deep = ConvBlock(64, 128, stride=2)
        self.decoder = ConvBlock(192, 64)
        self.center_head = nn.Conv2d(64, 1, kernel_size=1)
        self.corner_head = nn.Conv2d(64, 8, kernel_size=1)
        nn.init.constant_(self.center_head.bias, -2.19)

    def forward(self, inputs):
        shallow = self.stem(inputs)
        features = self.encoder(shallow)
        deep = self.deep(features)
        deep = F.interpolate(deep, size=features.shape[-2:], mode="bilinear", align_corners=False)
        decoded = self.decoder(torch.cat((features, deep), dim=1))
        return self.center_head(decoded), self.corner_head(decoded)


def letterbox_image(image, frame_size=FRAME_SIZE):
    frame_width, frame_height = frame_size
    image_height, image_width = image.shape[:2]
    scale = min(frame_width / image_width, frame_height / image_height)
    resized_width = max(1, int(round(image_width * scale)))
    resized_height = max(1, int(round(image_height * scale)))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    offset_x = (frame_width - resized_width) // 2
    offset_y = (frame_height - resized_height) // 2
    canvas = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
    canvas[offset_y:offset_y + resized_height, offset_x:offset_x + resized_width] = resized
    return canvas, scale, offset_x, offset_y


def order_quad(points):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    center = points.mean(axis=0)
    ordered = points[np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))]
    return np.roll(ordered, -int(np.argmin(ordered.sum(axis=1))), axis=0)


def build_targets(polygons, frame_size=FRAME_SIZE, stride=OUTPUT_STRIDE):
    frame_width, frame_height = frame_size
    output_width, output_height = frame_width // stride, frame_height // stride
    heatmap = np.zeros((output_height, output_width), dtype=np.float32)
    offsets = np.zeros((8, output_height, output_width), dtype=np.float32)
    positive = np.zeros((output_height, output_width), dtype=np.float32)
    occupied_cells = set()

    for polygon in polygons:
        points = order_quad(polygon)
        center = points.mean(axis=0)
        column = int(round(center[0] / stride))
        row = int(round(center[1] / stride))
        column = int(np.clip(column, 0, output_width - 1))
        row = int(np.clip(row, 0, output_height - 1))
        if (row, column) in occupied_cells:
            continue
        occupied_cells.add((row, column))

        for dy in range(-2, 3):
            for dx in range(-2, 3):
                y, x = row + dy, column + dx
                if 0 <= y < output_height and 0 <= x < output_width:
                    value = np.exp(-(dx * dx + dy * dy) / 4.0)
                    heatmap[y, x] = max(heatmap[y, x], value)

        quantized_center = np.asarray([column * stride, row * stride], dtype=np.float32)
        offsets[:, row, column] = ((points - quantized_center) / stride).reshape(-1)
        positive[row, column] = 1.0

    return heatmap, offsets, positive


def detector_loss(center_logits, corner_offsets, target_heatmap, target_offsets, positive_mask):
    probability = torch.sigmoid(center_logits).clamp(1e-4, 1.0 - 1e-4)
    positive = target_heatmap.eq(1.0).float()
    negative = target_heatmap.lt(1.0).float()
    positive_loss = -(torch.log(probability) * (1.0 - probability).pow(2) * positive).sum()
    negative_loss = -(
        torch.log(1.0 - probability)
        * probability.pow(2)
        * (1.0 - target_heatmap).pow(4)
        * negative
    ).sum()
    positive_count = positive.sum().clamp(min=1.0)
    center_loss = (positive_loss + negative_loss) / positive_count
    corner_mask = positive_mask.expand_as(corner_offsets)
    corner_loss = F.smooth_l1_loss(
        corner_offsets * corner_mask,
        target_offsets * corner_mask,
        reduction="sum",
    ) / positive_count
    return center_loss + 0.1 * corner_loss


def decode_detections(center_logits, corner_offsets, image_shape, frame_size=FRAME_SIZE,
                      stride=OUTPUT_STRIDE, threshold=DETECTION_THRESHOLD,
                      max_detections=150):
    probabilities = torch.sigmoid(center_logits)[0, 0]
    maxima = F.max_pool2d(probabilities[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
    peaks = (probabilities >= maxima) & (probabilities >= threshold)
    candidates = torch.nonzero(peaks, as_tuple=False)
    if candidates.numel() == 0:
        return []

    scores = probabilities[candidates[:, 0], candidates[:, 1]]
    order = torch.argsort(scores, descending=True)[:max_detections]
    candidates = candidates[order]
    scores = scores[order]
    frame_width, frame_height = frame_size
    image_height, image_width = image_shape[:2]
    scale = min(frame_width / image_width, frame_height / image_height)
    offset_x = (frame_width - int(round(image_width * scale))) // 2
    offset_y = (frame_height - int(round(image_height * scale))) // 2
    detections = []

    for (row, column), score in zip(candidates.tolist(), scores.tolist()):
        center = np.asarray([column * stride, row * stride], dtype=np.float32)
        offsets = corner_offsets[0, :, row, column].detach().cpu().numpy().reshape(4, 2)
        points = offsets * stride + center
        points[:, 0] = (points[:, 0] - offset_x) / scale
        points[:, 1] = (points[:, 1] - offset_y) / scale
        points[:, 0] = np.clip(points[:, 0], 0, image_width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, image_height - 1)
        points = order_quad(points)
        area = abs(cv2.contourArea(points))
        if area < 100:
            continue
        if any(_polygon_iou(points, existing[0]) > 0.7 for existing in detections):
            continue
        detections.append((points, float(score)))
    return detections


def polygon_nms(detections, iou_threshold=0.45):
    """Suppress duplicate polygons from separate TTA views, keeping the best score."""
    ordered = sorted(detections, key=lambda item: item[1], reverse=True)
    kept = []
    for polygon, score in ordered:
        if any(_polygon_iou(polygon, existing[0]) > iou_threshold for existing in kept):
            continue
        kept.append((polygon, score))
    return kept


def fuse_tta_detections(detections, iou_threshold=0.4):
    """Fuse per-view detections, requiring consensus for non-upright views.

    ``detections`` items are ``(polygon, score, view_rotation)``. Upright (0 degree)
    detections are always kept; detections seen by only one rotated view are dropped
    because they are usually spurious, while rotated-view detections confirmed by a
    second view survive.
    """
    ordered = sorted(detections, key=lambda item: item[1], reverse=True)
    clusters = []
    for polygon, score, view in ordered:
        for cluster in clusters:
            if _polygon_iou(polygon, cluster["polygon"]) > iou_threshold:
                cluster["views"].add(view)
                break
        else:
            clusters.append({"polygon": polygon, "score": score, "views": {view}})

    fused = []
    for cluster in clusters:
        if 0 in cluster["views"] or len(cluster["views"]) >= 2:
            fused.append((cluster["polygon"], cluster["score"]))
    return fused


def map_points_from_rotation(points, rotation, original_shape):
    """Map points from a rotated view back to the unrotated image coordinates."""
    original_height, original_width = original_shape[:2]
    points = np.asarray(points, dtype=np.float32).copy()
    x = points[:, 0].copy()
    y = points[:, 1].copy()
    if rotation == 0:
        return points
    if rotation == 90:
        points[:, 0] = y
        points[:, 1] = original_height - 1 - x
    elif rotation == 180:
        points[:, 0] = original_width - 1 - x
        points[:, 1] = original_height - 1 - y
    elif rotation == 270:
        points[:, 0] = original_width - 1 - y
        points[:, 1] = x
    else:
        raise ValueError(f"Unsupported rotation: {rotation}")
    return points


def _polygon_iou(first, second):
    first = np.asarray(first, dtype=np.float32)
    second = np.asarray(second, dtype=np.float32)
    first_area = abs(cv2.contourArea(first))
    second_area = abs(cv2.contourArea(second))
    if first_area <= 0 or second_area <= 0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(first, second)
    union = first_area + second_area - intersection
    return float(intersection / union) if union > 0 else 0.0
