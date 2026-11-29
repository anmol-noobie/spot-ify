import io
import tarfile

import cv2
import numpy as np
import pytest

from preprocessing.extract_spaces import (
    extract_space_crop,
    parse_annotation,
    preprocess,
    select_annotation_files,
)
from preprocessing.extract_pklot_subset import extract_subset


def test_extract_space_crop_size():
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    points = np.array([[20, 20], [80, 20], [80, 70], [20, 70]])
    crop = extract_space_crop(image, points, 64)
    assert crop.shape == (64, 64, 3)


def test_extract_space_crop_rejects_flat_region():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    crop = extract_space_crop(image, np.array([[10, 10], [10, 10]]), 64)
    assert crop is None


def test_parse_actual_pklot_contour_and_labels(tmp_path):
    annotation = tmp_path / "sample.xml"
    annotation.write_text(
        """<parking>
        <space id="36" occupied="0">
          <rotatedRect><center x="30" y="20"/><size w="20" h="10"/><angle d="-88"/></rotatedRect>
          <contour><point x="20" y="25"/><point x="20" y="15"/>
            <point x="40" y="15"/><point x="40" y="25"/></contour>
        </space>
        <space id="37" occupied="1">
          <contour><point x="50" y="20"/><point x="60" y="20"/>
            <point x="60" y="30"/><point x="50" y="30"/></contour>
        </space>
        </parking>""",
        encoding="utf-8",
    )
    spaces = parse_annotation(annotation)
    assert len(spaces) == 2
    assert [space["label"] for space in spaces] == [0, 1]
    assert spaces[0]["points"].shape == (4, 2)


def test_parse_pklot_rotated_rect_fallback(tmp_path):
    annotation = tmp_path / "rotated.xml"
    annotation.write_text(
        """<parking><space id="1" occupied="0"><rotatedRect>
        <center x="30" y="20"/><size w="20" h="10"/><angle d="-88"/>
        </rotatedRect></space></parking>""",
        encoding="utf-8",
    )
    spaces = parse_annotation(annotation)
    assert len(spaces) == 1
    assert spaces[0]["label"] == 0
    assert spaces[0]["points"].shape == (4, 2)


def test_limit_selects_across_capture_folders(tmp_path):
    paths = []
    for day in ("day-a", "day-b", "day-c"):
        folder = tmp_path / day
        folder.mkdir()
        for index in range(3):
            paths.append(folder / f"{index}.xml")
    selected = select_annotation_files(paths, 6)
    assert len(selected) == 6
    assert {path.parent.name for path in selected} == {"day-a", "day-b", "day-c"}


def test_preprocessing_refuses_manual_test_folder(tmp_path):
    from config import MANUAL_TEST_DIR
    with pytest.raises(ValueError, match="Manual test images"):
        preprocess(MANUAL_TEST_DIR, tmp_path / "processed")


def test_preprocesses_and_reruns_actual_format_fixture(tmp_path):
    raw = tmp_path / "raw"
    capture = raw / "PKLot" / "PUCPR" / "cloudy" / "2012-09-11"
    capture.mkdir(parents=True)
    image = np.full((100, 100, 3), 127, dtype=np.uint8)
    assert cv2.imwrite(str(capture / "capture.jpg"), image)
    (capture / "capture.xml").write_text(
        """<parking>
        <space id="0" occupied="0"><contour>
          <point x="10" y="10"/><point x="40" y="10"/>
          <point x="40" y="30"/><point x="10" y="30"/>
        </contour></space>
        <space id="1" occupied="1"><contour>
          <point x="50" y="10"/><point x="80" y="10"/>
          <point x="80" y="30"/><point x="50" y="30"/>
        </contour></space>
        </parking>""",
        encoding="utf-8",
    )
    output = tmp_path / "processed"
    first = preprocess(raw, output)
    second = preprocess(raw, output)
    assert first == second
    assert first["crops"] == 2
    assert first["vacant"] == first["occupied"] == 1
    assert len(list((output / "vacant").glob("*.jpg"))) == 1
    assert len(list((output / "occupied").glob("*.jpg"))) == 1


def test_stream_extracts_only_a_matching_xml_image_pair(tmp_path):
    image = cv2.imencode(".jpg", np.full((20, 20, 3), 100, dtype=np.uint8))[1].tobytes()
    xml = b'<parking><space id="0" occupied="0"><contour><point x="1" y="1"/><point x="10" y="1"/><point x="10" y="10"/><point x="1" y="10"/></contour></space></parking>'
    archive_path = tmp_path / "small.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        for name, content in (
            ("PKLot/PUCPR/cloudy/2012-09-11/capture.jpg", image),
            ("PKLot/PUCPR/cloudy/2012-09-11/capture.xml", xml),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))

    output = tmp_path / "raw"
    result = extract_subset(archive_path, output, limit=1, per_group=1, max_groups=1)
    assert result["annotations_selected"] == 1
    assert result["images_matched"] == 1
    assert (output / "PKLot/PUCPR/cloudy/2012-09-11/capture.xml").is_file()
    assert (output / "PKLot/PUCPR/cloudy/2012-09-11/capture.jpg").is_file()


def test_missing_annotations_do_not_clear_existing_processed_data(tmp_path):
    raw = tmp_path / "empty_raw"
    raw.mkdir()
    output = tmp_path / "processed"
    vacant = output / "vacant"
    vacant.mkdir(parents=True)
    sample = vacant / "existing.jpg"
    sample.write_bytes(b"existing crop")
    manifest = output / "manifest.csv"
    manifest.write_text(
        "crop_path,source_image,source_annotation,label,sequence,group_id\n",
        encoding="utf-8",
    )

    result = preprocess(raw, output)
    assert result["crops"] == 0
    assert sample.read_bytes() == b"existing crop"
    assert manifest.exists()
