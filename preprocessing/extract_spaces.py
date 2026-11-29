import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CROP_SIZE, PROCESSED_DATASET_DIR, RAW_DATASET_DIR


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
MANUAL_TEST_DIR = Path(__file__).resolve().parents[1] / "unused" / "manual_test_images"


def _text(node):
    return node.text.strip() if node is not None and node.text else ""


def _local_name(tag):
    return tag.rsplit("}", 1)[-1].lower()


def _as_point(point):
    x = point.get("x") or point.get("X")
    y = point.get("y") or point.get("Y")
    if x is None or y is None:
        x = _text(point.find(".//x")) or point.get("X")
        y = _text(point.find(".//y")) or point.get("Y")
    if x is None or y is None:
        return None
    try:
        return (float(x), float(y))
    except (TypeError, ValueError):
        return None


def parse_annotation(xml_path):
    """Parse PKLot space labels and contour points, with rotated-rectangle fallback."""
    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError, ValueError):
        return []

    spaces = []
    for candidate in root.iter():
        if _local_name(candidate.tag) not in {"space", "parkingspace"}:
            continue

        occupied_node = next(
            (node for node in candidate.iter() if _local_name(node.tag) == "occupied"),
            None,
        )
        status = _text(occupied_node).lower()
        if status == "":
            status = candidate.get("occupied", candidate.get("Occupied", "")).lower()
        if status in {"1", "true", "occupied", "yes"}:
            label = 1
        elif status in {"0", "false", "vacant", "empty", "unoccupied", "no"}:
            label = 0
        else:
            continue

        points = []
        contour = next(
            (node for node in candidate.iter() if _local_name(node.tag) == "contour"),
            None,
        )
        if contour is not None:
            for point in contour.iter():
                if _local_name(point.tag) == "point":
                    point_value = _as_point(point)
                    if point_value is not None:
                        points.append(point_value)
        if len(points) < 3:
            rotated = next(
                (node for node in candidate.iter() if _local_name(node.tag) == "rotatedrect"),
                None,
            )
            if rotated is not None:
                center = next(
                    (node for node in rotated.iter() if _local_name(node.tag) == "center"),
                    None,
                )
                size = next(
                    (node for node in rotated.iter() if _local_name(node.tag) == "size"),
                    None,
                )
                angle = next(
                    (node for node in rotated.iter() if _local_name(node.tag) == "angle"),
                    None,
                )
                try:
                    cx, cy = float(center.get("x")), float(center.get("y"))
                    width = float(size.get("w", size.get("width")))
                    height = float(size.get("h", size.get("height")))
                    degrees = float(angle.get("d", angle.get("angle", "0")))
                    if width > 0 and height > 0:
                        box = cv2.boxPoints(((cx, cy), (width, height), degrees))
                        points = [tuple(point) for point in box]
                except (AttributeError, TypeError, ValueError):
                    points = []
        if len(points) < 3:
            continue

        spaces.append({"points": np.asarray(points, dtype=np.float32), "label": label})
    return spaces


def find_annotation_image(xml_path, raw_root):
    """Find a matching image or return None if it is missing."""
    stem = xml_path.stem
    for candidate in xml_path.parent.glob(stem + ".*"):
        if candidate.suffix.lower() in IMAGE_EXTENSIONS:
            return candidate
    for suffix in sorted(IMAGE_EXTENSIONS):
        candidate = raw_root.rglob(stem + suffix)
        matches = list(candidate)
        if matches:
            return matches[0]
    return None


def extract_space_crop(image, points, crop_size=CROP_SIZE):
    points = np.asarray(points, dtype=np.float32)
    if image is None or image.ndim < 2 or points.ndim != 2 or points.shape[1] != 2:
        return None
    if len(points) < 3 or not np.isfinite(points).all() or crop_size < 1:
        return None

    if len(points) == 4:
        center = points.mean(axis=0)
        angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
        ordered = points[np.argsort(angles)]
        start = int(np.argmin(ordered.sum(axis=1)))
        ordered = np.roll(ordered, -start, axis=0)
        width = max(
            np.linalg.norm(ordered[1] - ordered[0]),
            np.linalg.norm(ordered[2] - ordered[3]),
        )
        height = max(
            np.linalg.norm(ordered[2] - ordered[1]),
            np.linalg.norm(ordered[3] - ordered[0]),
        )
        if width < 1 or height < 1:
            return None
        destination = np.array(
            [[0, 0], [crop_size - 1, 0],
             [crop_size - 1, crop_size - 1], [0, crop_size - 1]],
            dtype=np.float32,
        )
        transform = cv2.getPerspectiveTransform(ordered, destination)
        return cv2.warpPerspective(
            image, transform, (crop_size, crop_size), flags=cv2.INTER_AREA
        )

    x_coordinates = points[:, 0]
    y_coordinates = points[:, 1]
    x1, x2 = int(np.floor(x_coordinates.min())), int(np.ceil(x_coordinates.max()))
    y1, y2 = int(np.floor(y_coordinates.min())), int(np.ceil(y_coordinates.max()))
    if x2 <= x1 or y2 <= y1:
        return None
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_AREA)


def select_annotation_files(xml_files, limit):
    """Take a deterministic round-robin subset across capture-date folders."""
    if limit is None or limit <= 0 or len(xml_files) <= limit:
        return list(xml_files)

    groups = {}
    for path in xml_files:
        groups.setdefault(path.parent, []).append(path)
    ordered_groups = [groups[key] for key in sorted(groups)]
    selected = []
    while len(selected) < limit:
        added = False
        for group in ordered_groups:
            if group:
                selected.append(group.pop(0))
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
    return selected


def _is_within(path, parent):
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _previous_crops(output_dir):
    manifest_path = output_dir / "manifest.csv"
    if not manifest_path.exists():
        return []
    previous = []
    try:
        with manifest_path.open("r", newline="", encoding="utf-8") as handle:
            rows = csv.DictReader(handle)
            for row in rows:
                crop_path = Path(row.get("crop_path", ""))
                if (
                    crop_path.exists()
                    and not crop_path.is_symlink()
                    and any(_is_within(crop_path, output_dir / label) for label in ("vacant", "occupied"))
                ):
                    previous.append(crop_path)
    except (OSError, csv.Error):
        raise RuntimeError(f"Could not safely read crops listed in {manifest_path}.")
    return previous


def preprocess(raw_dir=RAW_DATASET_DIR, output_dir=PROCESSED_DATASET_DIR, limit=None):
    raw_dir = Path(raw_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if not raw_dir.exists():
        return {"crops": 0, "vacant": 0, "occupied": 0, "message": "Raw dataset folder does not exist."}

    if (
        _is_within(raw_dir, MANUAL_TEST_DIR)
        or _is_within(MANUAL_TEST_DIR, raw_dir)
        or _is_within(output_dir, MANUAL_TEST_DIR)
    ):
        raise ValueError("Manual test images are not valid preprocessing input or output.")
    if _is_within(output_dir, raw_dir):
        raise ValueError("Processed output must not be inside the raw dataset folder.")

    xml_files = select_annotation_files(sorted(raw_dir.rglob("*.xml")), limit)
    if not xml_files:
        return {
            "crops": 0,
            "vacant": 0,
            "occupied": 0,
            "message": "No XML annotations found; existing processed data was left unchanged.",
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    old_crops = _previous_crops(output_dir)
    for label_name in ("vacant", "occupied"):
        (output_dir / label_name).mkdir(parents=True, exist_ok=True)

    counts = {"crops": 0, "vacant": 0, "occupied": 0}
    manifest_rows = []
    for xml_path in xml_files:
        image_path = find_annotation_image(xml_path, raw_dir)
        if image_path is None:
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue

        for space_index, space in enumerate(parse_annotation(xml_path)):
            crop = extract_space_crop(image, space["points"])
            if crop is None:
                continue
            label_name = "occupied" if space["label"] == 1 else "vacant"
            source_id = image_path.relative_to(raw_dir).as_posix().encode("utf-8")
            prefix = hashlib.sha1(source_id).hexdigest()[:10]
            output_name = f"{prefix}_{image_path.stem}_{space_index:04d}.jpg"
            output_path = output_dir / label_name / output_name
            if not cv2.imwrite(str(output_path), crop):
                continue
            counts[label_name] += 1
            counts["crops"] += 1
            manifest_rows.append({
                "crop_path": str(output_path),
                "source_image": str(image_path),
                "source_annotation": str(xml_path),
                "label": space["label"],
                "sequence": image_path.stem,
                "group_id": image_path.parent.relative_to(raw_dir).as_posix(),
            })

    if counts["crops"] == 0:
        return {
            **counts,
            "message": "No valid crops were produced; existing processed data was left unchanged.",
        }

    manifest_path = output_dir / "manifest.csv"
    temporary_manifest = output_dir / "manifest.csv.tmp"
    with temporary_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "crop_path", "source_image", "source_annotation", "label", "sequence", "group_id"
        ])
        writer.writeheader()
        writer.writerows(manifest_rows)
    temporary_manifest.replace(manifest_path)

    current_crops = {Path(row["crop_path"]).resolve() for row in manifest_rows}
    for old_crop in old_crops:
        if old_crop.resolve() not in current_crops and old_crop.exists():
            old_crop.unlink()
    return counts


def main():
    parser = argparse.ArgumentParser(description="Extract PKLot parking-space crops.")
    parser.add_argument("--raw", type=Path, default=RAW_DATASET_DIR)
    parser.add_argument("--output", type=Path, default=PROCESSED_DATASET_DIR)
    parser.add_argument("--limit", type=int, default=None, help="Maximum XML files to process.")
    args = parser.parse_args()
    result = preprocess(args.raw, args.output, args.limit)
    print(json.dumps(result, indent=2))
    print(f"Manifest: {args.output / 'manifest.csv'}")


if __name__ == "__main__":
    main()
