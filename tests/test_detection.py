import numpy as np
import pytest

from application.parking_detection import (
    detect_image,
    prepare_crop,
    summarize_statuses,
)
from training.model import ParkingCNN, save_model


def test_prepare_crop_returns_tensor():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    polygon = np.array([[20, 20], [80, 20], [80, 80], [20, 80]])
    tensor = prepare_crop(image, polygon)
    assert tensor is not None
    assert tuple(tensor.shape) == (1, 3, 64, 64)


def test_occupancy_summary_counts_exactly():
    summary = summarize_statuses([
        {"prediction": 1},
        {"prediction": 0},
        {"prediction": 1},
    ])
    assert summary["total"] == 3
    assert summary["occupied"] == 2
    assert summary["vacant"] == 1
    assert summary["occupancy_percent"] == pytest.approx(200 / 3)


def test_inference_draws_boundaries_and_returns_counts(tmp_path):
    model_path = tmp_path / "model.pth"
    save_model(ParkingCNN(), model_path)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    region = np.array([[10, 10], [50, 10], [50, 50], [10, 50]], dtype=np.float32)
    result = detect_image(image, [region], model_path)
    assert result["total"] == result["occupied"] + result["vacant"] == 1
    assert result["processed_image"].shape == image.shape
    assert np.any(result["processed_image"] != image)
