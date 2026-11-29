import torch
import pytest

from training.model import ParkingCNN, load_model, save_model
from training.train import split_indices


def test_model_output_shape():
    model = ParkingCNN()
    output = model(torch.zeros(2, 3, 64, 64))
    assert output.shape == (2, 2)


def test_training_batch_and_model_checkpoint_round_trip(tmp_path):
    model = ParkingCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    images = torch.randn(4, 3, 64, 64)
    labels = torch.tensor([0, 1, 0, 1])
    loss = torch.nn.CrossEntropyLoss()(model(images), labels)
    loss.backward()
    optimizer.step()

    checkpoint = tmp_path / "checkpoint.pth"
    save_model(model, checkpoint, optimizer=optimizer, epoch=1, validation_accuracy=0.5)
    restored = load_model(checkpoint)
    assert restored(images).shape == (4, 2)


def test_split_keeps_capture_groups_disjoint():
    class ExampleDataset:
        rows = [
            {"label": str(label), "group_id": f"date-{day}", "source_image": f"{day}/frame.jpg"}
            for day in range(8)
            for label in (0, 1)
        ]

    train_idx, val_idx, test_idx = split_indices(ExampleDataset())
    groups = [
        {ExampleDataset.rows[index]["group_id"] for index in indices}
        for indices in (train_idx, val_idx, test_idx)
    ]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


def test_parking_dataset_rejects_manual_test_entries(tmp_path):
    import csv
    from config import MANUAL_TEST_DIR
    from training.train import ParkingDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["crop_path", "source_image", "source_annotation", "label"],
        )
        writer.writeheader()
        writer.writerow({
            "crop_path": str(MANUAL_TEST_DIR / "test.jpg"),
            "source_image": "dataset/raw/source.jpg",
            "source_annotation": "dataset/raw/source.xml",
            "label": 0,
        })
    with pytest.raises(ValueError, match="Manual test images"):
        ParkingDataset(manifest)
