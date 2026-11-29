import numpy as np
import torch

from training.space_detector import (
    FRAME_SIZE,
    ParkingSpaceDetector,
    build_targets,
    decode_detections,
    detector_loss,
    map_points_from_rotation,
    polygon_nms,
)


def test_detector_outputs_heatmap_and_corner_offsets():
    model = ParkingSpaceDetector()
    centers, corners = model(torch.zeros((1, 3, FRAME_SIZE[1], FRAME_SIZE[0])))
    assert tuple(centers.shape) == (1, 1, 72, 128)
    assert tuple(corners.shape) == (1, 8, 72, 128)


def test_annotation_targets_decode_to_a_parking_polygon():
    polygon = np.asarray([[100, 100], [150, 100], [150, 140], [100, 140]], dtype=np.float32)
    heatmap, offsets, positive = build_targets([polygon])
    row, column = np.argwhere(positive == 1)[0]
    assert heatmap[row, column] == 1

    center_logits = torch.full((1, 1, 72, 128), -10.0)
    corner_offsets = torch.zeros((1, 8, 72, 128))
    center_logits[0, 0, row, column] = 10.0
    corner_offsets[0, :, row, column] = torch.from_numpy(offsets[:, row, column])
    detections = decode_detections(
        center_logits,
        corner_offsets,
        image_shape=(FRAME_SIZE[1], FRAME_SIZE[0], 3),
        threshold=0.5,
    )
    assert len(detections) == 1
    detected_polygon, score = detections[0]
    assert score > 0.99
    assert np.allclose(detected_polygon, polygon, atol=1.5)


def test_default_threshold_filters_lower_confidence_space():
    polygon = np.asarray([[100, 100], [150, 100], [150, 140], [100, 140]], dtype=np.float32)
    _, offsets, positive = build_targets([polygon])
    row, column = np.argwhere(positive == 1)[0]
    center_logits = torch.full((1, 1, 72, 128), -10.0)
    center_logits[0, 0, row, column] = torch.logit(torch.tensor(0.4))
    corner_offsets = torch.zeros((1, 8, 72, 128))
    corner_offsets[0, :, row, column] = torch.from_numpy(offsets[:, row, column])

    detections = decode_detections(
        center_logits,
        corner_offsets,
        image_shape=(FRAME_SIZE[1], FRAME_SIZE[0], 3),
    )
    filtered_detections = decode_detections(
        center_logits,
        corner_offsets,
        image_shape=(FRAME_SIZE[1], FRAME_SIZE[0], 3),
        threshold=0.45,
    )

    assert len(detections) == 1
    assert filtered_detections == []


def test_rotated_points_map_back_to_original_coordinates():
    height, width = 50, 100
    points = np.asarray([[10, 5], [30, 5], [30, 20], [10, 20]], dtype=np.float32)
    forward = {
        0: np.column_stack((points[:, 0], points[:, 1])),
        90: np.column_stack((height - 1 - points[:, 1], points[:, 0])),
        180: np.column_stack((width - 1 - points[:, 0], height - 1 - points[:, 1])),
        270: np.column_stack((points[:, 1], width - 1 - points[:, 0])),
    }
    for rotation, rotated_points in forward.items():
        restored = map_points_from_rotation(rotated_points, rotation, (height, width))
        assert np.allclose(restored, points)


def test_polygon_nms_merges_duplicate_views():
    polygon = np.asarray([[10, 10], [50, 10], [50, 40], [10, 40]], dtype=np.float32)
    duplicate = polygon + np.asarray([2, 2], dtype=np.float32)
    separate = np.asarray([[200, 200], [240, 200], [240, 230], [200, 230]], dtype=np.float32)
    kept = polygon_nms([(polygon, 0.6), (duplicate, 0.9), (separate, 0.5)])
    assert len(kept) == 2
    assert np.allclose(kept[0][0], duplicate)


def test_detector_loss_is_finite_and_backpropagates():
    model = ParkingSpaceDetector()
    image = torch.zeros((1, 3, FRAME_SIZE[1], FRAME_SIZE[0]))
    polygon = np.asarray([[100, 100], [150, 100], [150, 140], [100, 140]], dtype=np.float32)
    heatmap, offsets, positive = build_targets([polygon])
    centers, corners = model(image)
    loss = detector_loss(
        centers,
        corners,
        torch.from_numpy(heatmap[None, None]),
        torch.from_numpy(offsets[None]),
        torch.from_numpy(positive[None, None]),
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert model.corner_head.weight.grad is not None
