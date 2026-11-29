import argparse
import json
import sys
import tarfile
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RAW_DATASET_DIR


def _safe_target(root, member_name):
    member_path = PurePosixPath(member_name)
    if member_path.is_absolute() or ".." in member_path.parts:
        return None
    target = root.joinpath(*member_path.parts).resolve()
    try:
        target.relative_to(root.resolve())
    except ValueError:
        return None
    return target


def extract_subset(
    archive_path,
    output_dir=RAW_DATASET_DIR,
    limit=100,
    per_group=25,
    max_groups=12,
):
    """Stream a small date-diverse image/XML subset from the official PKLot tarball."""
    archive_path = Path(archive_path)
    output_dir = Path(output_dir)
    if not archive_path.is_file():
        raise FileNotFoundError(f"PKLot archive not found: {archive_path}")
    if min(limit, per_group, max_groups) < 1:
        raise ValueError("limit, per_group, and max_groups must all be positive.")

    xml_counts = {}
    selected_xml = {}
    selected_groups = []

    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile() or PurePosixPath(member.name).suffix.lower() != ".xml":
                continue
            member_path = PurePosixPath(member.name)
            group = member_path.parent.as_posix()
            if len(selected_xml) >= limit:
                continue
            if group not in xml_counts:
                if len(selected_groups) >= max_groups:
                    continue
                selected_groups.append(group)
                xml_counts[group] = 0
            if xml_counts[group] >= per_group:
                continue

            file_handle = archive.extractfile(member)
            if file_handle is None:
                continue
            annotation_bytes = file_handle.read()
            target = _safe_target(output_dir, member.name)
            if target is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(annotation_bytes)
            selected_xml[member.name] = member_path.with_suffix(".jpg").as_posix()
            xml_counts[group] += 1
            quota_reached = (
                len(selected_xml) >= limit
                or (
                    len(selected_groups) >= max_groups
                    and all(count >= per_group for count in xml_counts.values())
                )
            )
            if quota_reached:
                break

    if not selected_xml:
        raise RuntimeError("No PKLot XML annotations were found in the archive.")

    expected_images = set(selected_xml.values())
    image_count = 0
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile() or member.name not in expected_images:
                continue
            target = _safe_target(output_dir, member.name)
            if target is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            file_handle = archive.extractfile(member)
            if file_handle is None:
                continue
            if not target.exists():
                target.write_bytes(file_handle.read())
            expected_images.remove(member.name)
            image_count += 1
            if not expected_images:
                break

    if not image_count:
        raise RuntimeError(
            "Selected annotations had no matching image files. Check the archive layout."
        )
    return {
        "annotations_selected": len(selected_xml),
        "images_matched": image_count,
        "capture_groups": len(selected_groups),
        "unmatched_annotations": len(expected_images),
        "groups": xml_counts,
        "output_dir": str(output_dir),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Extract a small date-diverse subset from the official PKLot tarball."
    )
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=RAW_DATASET_DIR)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--per-group", type=int, default=25)
    parser.add_argument("--max-groups", type=int, default=12)
    args = parser.parse_args()
    print(json.dumps(
        extract_subset(args.archive, args.output, args.limit, args.per_group, args.max_groups),
        indent=2,
    ))


if __name__ == "__main__":
    main()
