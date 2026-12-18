"""Build a reproducible manifest for the frozen graph-model dataset."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LABELS_PATH = ROOT / "fyp" / "labels.csv"
FEATURE_DIR = ROOT / "training_csv_v5_full"
PROVENANCE_PATH = FEATURE_DIR / "extraction_provenance.json"
OUTPUT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = OUTPUT_DIR / "dataset_manifest.csv"
SUMMARY_PATH = OUTPUT_DIR / "dataset_manifest_summary.json"

CANONICAL_LABELS = {
    "Coordinated_Attack": "Coordinated Attack",
    "Coordinated_Defence": "Coordinated Defense",
    "Coordinated_Defense": "Coordinated Defense",
    "Delayed_Support": "Delayed Support",
    "Spacing_Breakdown": "Spacing Breakdown",
}
FEATURE_LABELS = {
    "Coordinated Attack": "Coordinated Attack",
    "Coordinated Defense": "Coordinated Defense",
    "Delayed Support": "Delayed Support",
    "Spacing Breakdown": "Spacing Breakdown",
}
FOLDER_LABELS = {
    "Coordinated_Attack": "Coordinated Attack",
    "Coordinated_Defense": "Coordinated Defense",
    "Delayed_Support": "Delayed Support",
    "Spacing_Breakdown": "Spacing Breakdown",
}
# Unnumbered source clips use IDs 306–435 for annotation rows 463–592.
SOURCE_CLIP_INDEX_OFFSETS = {"videoplayback": 157}
EXPECTED_PRIMARY_CLASS_COUNTS = {
    "Coordinated Attack": 369,
    "Coordinated Defense": 354,
    "Delayed Support": 108,
    "Spacing Breakdown": 114,
}
EXPECTED_HISTORICAL_CLASS_COUNTS = {
    "Coordinated Attack": 370,
    "Coordinated Defense": 355,
    "Delayed Support": 108,
    "Spacing Breakdown": 115,
}
EXPECTED_FOLDS = {"usa", "(plain)", "(1)", "(2)", "(3)", "(4)", "(5)", "(6)"}
EXPECTED_VIDEO_COUNTS_BY_CLASS = {
    "Coordinated_Attack": 432,
    "Coordinated_Defense": 443,
    "Delayed_Support": 111,
    "Spacing_Breakdown": 160,
}
CSV_FIELDS = [
    "manifest_id",
    "source_annotation_row",
    "source_video_file",
    "anchor_time",
    "fold_id",
    "raw_label",
    "canonical_label",
    "source_clip_video",
    "source_clip_exists",
    "source_clip_label",
    "source_clip_label_match",
    "source_clip_sha256",
    "feature_csv",
    "feature_exists",
    "primary_945",
    "historical_948",
    "validation_status",
    "feature_label",
    "feature_frames",
    "feature_sha256",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_label(raw_label):
    try:
        return CANONICAL_LABELS[raw_label]
    except KeyError as exc:
        raise ValueError(f"Unrecognized annotation label: {raw_label!r}") from exc


def source_fold(source_video_file):
    stem = Path(source_video_file).stem
    if stem == "usa":
        return "usa"
    match = re.fullmatch(r"videoplayback(?:\s*(\(\d+\)))?", stem)
    if not match:
        raise ValueError(f"Unrecognized source video filename: {source_video_file!r}")
    return match.group(1) or "(plain)"


def read_feature(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "target_label" not in reader.fieldnames:
            raise ValueError(f"Missing target_label column in {path}")
        labels = set()
        frame_count = 0
        for row in reader:
            labels.add(row["target_label"])
            frame_count += 1
    if len(labels) != 1:
        raise ValueError(f"Expected one target_label in {path}; found {sorted(labels)}")
    if frame_count != 29:
        raise ValueError(f"Expected 29 frames in {path}; found {frame_count}")
    feature_label = labels.pop()
    if feature_label not in FEATURE_LABELS:
        raise ValueError(f"Unrecognized feature label {feature_label!r} in {path}")
    return FEATURE_LABELS[feature_label], frame_count


def load_video_inventory(clip_root):
    if not clip_root.is_dir():
        raise FileNotFoundError(clip_root)
    inventory = {}
    class_counts = Counter()
    extensions = {".mp4", ".avi", ".mov", ".mkv"}
    for class_dir in sorted(path for path in clip_root.iterdir() if path.is_dir()):
        if class_dir.name not in FOLDER_LABELS:
            raise ValueError(f"Unexpected class folder in {clip_root}: {class_dir.name}")
        for path in class_dir.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue
            match = re.fullmatch(r"(?P<source>.+)_clip_(?P<index>\d+)", path.stem)
            if not match:
                raise ValueError(f"Unrecognized clip filename: {path}")
            key = (match.group("source"), int(match.group("index")))
            if key in inventory:
                raise ValueError(
                    f"Duplicate source clip key {key}: {inventory[key]['path']} and {path}"
                )
            inventory[key] = {
                "path": path,
                "relative_path": path.relative_to(clip_root).as_posix(),
                "label": FOLDER_LABELS[class_dir.name],
            }
            class_counts[class_dir.name] += 1
    if dict(class_counts) != EXPECTED_VIDEO_COUNTS_BY_CLASS:
        raise ValueError(f"Video folder counts changed: {dict(class_counts)}")
    return inventory, class_counts


def source_clip_reference(annotation, video_inventory):
    source_stem = Path(annotation["video_file"]).stem
    clip_number = annotation["row_number"] - SOURCE_CLIP_INDEX_OFFSETS.get(source_stem, 0)
    if clip_number < 1:
        raise ValueError(f"Invalid source clip number for annotation row {annotation['row_number']}")
    folder_name = next(
        folder for folder, label in FOLDER_LABELS.items()
        if label == annotation["canonical_label"]
    )
    expected_stem = f"{source_stem}_clip_{clip_number:03d}"
    clip = video_inventory.get((source_stem, clip_number))
    if clip is None:
        return f"{folder_name}/{expected_stem}.mp4", False, "", False, ""
    if clip["label"] != annotation["canonical_label"]:
        raise ValueError(
            f"Video-folder label mismatch for {clip['path']}: "
            f"annotation={annotation['canonical_label']!r}, video_folder={clip['label']!r}"
        )
    return (
        clip["relative_path"],
        True,
        clip["label"],
        True,
        sha256_file(clip["path"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clip-root",
        type=Path,
        required=True,
        help="Class-organized human-labelled video clip directory",
    )
    args = parser.parse_args()
    clip_root = args.clip_root.resolve()

    if not LABELS_PATH.is_file():
        raise FileNotFoundError(LABELS_PATH)
    if not FEATURE_DIR.is_dir():
        raise FileNotFoundError(FEATURE_DIR)
    if not PROVENANCE_PATH.is_file():
        raise FileNotFoundError(PROVENANCE_PATH)
    video_inventory, video_counts = load_video_inventory(clip_root)

    feature_paths = sorted(FEATURE_DIR.glob("*.csv"))
    feature_names = {path.name: path for path in feature_paths}
    annotations = []
    with LABELS_PATH.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        expected_columns = {"video_file", "anchor_time", "tactic_class"}
        if not reader.fieldnames or not expected_columns.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected columns in {LABELS_PATH}: {reader.fieldnames}")
        for row_number, row in enumerate(reader, start=1):
            label = canonical_label(row["tactic_class"])
            video_file = row["video_file"]
            fold_id = source_fold(video_file)
            source_stem = Path(video_file).stem
            expected_name = (
                f"{label.replace(' ', '_')}__{source_stem}_clip_{row_number:03d}.csv"
            )
            annotations.append(
                {
                    "row_number": row_number,
                    "video_file": video_file,
                    "anchor_time": row["anchor_time"],
                    "fold_id": fold_id,
                    "raw_label": row["tactic_class"],
                    "canonical_label": label,
                    "expected_feature": expected_name,
                }
            )

    rows = []
    matched_features = set()
    status_counts = Counter()
    class_primary = Counter()
    class_historical = Counter()

    for annotation in annotations:
        (
            source_clip_video,
            source_clip_exists,
            source_clip_label,
            source_clip_match,
            source_clip_digest,
        ) = source_clip_reference(annotation, video_inventory)
        feature_path = feature_names.get(annotation["expected_feature"])
        if feature_path is None:
            rows.append(
                {
                    "manifest_id": f"annotation-{annotation['row_number']:04d}",
                    "source_annotation_row": annotation["row_number"],
                    "source_video_file": annotation["video_file"],
                    "anchor_time": annotation["anchor_time"],
                    "fold_id": annotation["fold_id"],
                    "raw_label": annotation["raw_label"],
                    "canonical_label": annotation["canonical_label"],
                    "source_clip_video": source_clip_video,
                    "source_clip_exists": source_clip_exists,
                    "source_clip_label": source_clip_label,
                    "source_clip_label_match": source_clip_match,
                    "source_clip_sha256": source_clip_digest,
                    "feature_csv": annotation["expected_feature"],
                    "feature_exists": False,
                    "primary_945": False,
                    "historical_948": False,
                    "validation_status": "annotation_only_no_feature",
                    "feature_label": "",
                    "feature_frames": "",
                    "feature_sha256": "",
                }
            )
            status_counts["annotation_only_no_feature"] += 1
            continue

        feature_label, frame_count = read_feature(feature_path)
        if feature_label != annotation["canonical_label"]:
            raise ValueError(
                f"Label mismatch for {feature_path.name}: "
                f"annotation={annotation['canonical_label']!r}, "
                f"feature={feature_label!r}"
            )
        matched_features.add(feature_path.name)
        rows.append(
            {
                "manifest_id": f"annotation-{annotation['row_number']:04d}",
                "source_annotation_row": annotation["row_number"],
                "source_video_file": annotation["video_file"],
                "anchor_time": annotation["anchor_time"],
                "fold_id": annotation["fold_id"],
                "raw_label": annotation["raw_label"],
                "canonical_label": annotation["canonical_label"],
                "source_clip_video": source_clip_video,
                "source_clip_exists": source_clip_exists,
                "source_clip_label": source_clip_label,
                "source_clip_label_match": source_clip_match,
                "source_clip_sha256": source_clip_digest,
                "feature_csv": feature_path.name,
                "feature_exists": True,
                "primary_945": True,
                "historical_948": True,
                "validation_status": "annotation_feature_label_match",
                "feature_label": feature_label,
                "feature_frames": frame_count,
                "feature_sha256": sha256_file(feature_path),
            }
        )
        status_counts["annotation_feature_label_match"] += 1
        class_primary[annotation["canonical_label"]] += 1
        class_historical[annotation["canonical_label"]] += 1

    external_paths = []
    for feature_path in feature_paths:
        if feature_path.name in matched_features:
            continue
        match = re.fullmatch(r"(?P<label>.+)__(?P<source>vp\d+_clip\d+)\.csv", feature_path.name)
        if not match:
            raise ValueError(f"Feature CSV is not represented by the annotation index: {feature_path.name}")
        raw_feature_label = match.group("label").replace("_", " ")
        feature_label, frame_count = read_feature(feature_path)
        if FEATURE_LABELS.get(raw_feature_label) != feature_label:
            raise ValueError(f"Filename/target_label mismatch in {feature_path.name}")
        external_paths.append(feature_path.name)
        rows.append(
            {
                "manifest_id": f"external-{match.group('source')}",
                "source_annotation_row": "",
                "source_video_file": "",
                "anchor_time": "",
                "fold_id": "external",
                "raw_label": "",
                "canonical_label": feature_label,
                "source_clip_video": "",
                "source_clip_exists": False,
                "source_clip_label": "",
                "source_clip_label_match": False,
                "source_clip_sha256": "",
                "feature_csv": feature_path.name,
                "feature_exists": True,
                "primary_945": False,
                "historical_948": True,
                "validation_status": "feature_only_external",
                "feature_label": feature_label,
                "feature_frames": frame_count,
                "feature_sha256": sha256_file(feature_path),
            }
        )
        status_counts["feature_only_external"] += 1
        class_historical[feature_label] += 1

    if len(annotations) != 971 or len(matched_features) != 945:
        raise ValueError(
            f"Dataset inventory changed: annotations={len(annotations)}, "
            f"source-feature matches={len(matched_features)}; expected 971 and 945"
        )
    if len(external_paths) != 3 or len(feature_paths) != 948:
        raise ValueError(
            f"Feature inventory changed: features={len(feature_paths)}, "
            f"external={len(external_paths)}; expected 948 and 3"
        )
    if dict(class_primary) != EXPECTED_PRIMARY_CLASS_COUNTS:
        raise ValueError(f"Primary class counts changed: {dict(class_primary)}")
    if dict(class_historical) != EXPECTED_HISTORICAL_CLASS_COUNTS:
        raise ValueError(f"Historical class counts changed: {dict(class_historical)}")
    fold_ids = {row["fold_id"] for row in rows if row["fold_id"] != "external"}
    if fold_ids != EXPECTED_FOLDS:
        raise ValueError(f"Source-video folds changed: {sorted(fold_ids)}")
    matched_video_annotations = sum(
        row["source_clip_exists"] for row in rows
        if row["source_annotation_row"] != ""
    )
    primary_feature_videos = sum(
        row["primary_945"] and row["source_clip_exists"] for row in rows
    )
    if matched_video_annotations != 841 or primary_feature_videos != 815:
        raise ValueError(
            f"Source video mapping changed: {matched_video_annotations} annotations, "
            f"{primary_feature_videos} primary features; expected 841 and 815"
        )

    with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "dataset_id": "volleyball_tactics_graph_primary_v1",
        "annotation_rows": len(annotations),
        "feature_csvs": len(feature_paths),
        "video_clip_root": str(clip_root),
        "video_clip_counts_by_class": dict(sorted(video_counts.items())),
        "video_clip_inventory_count": sum(video_counts.values()),
        "annotation_video_clip_matches": matched_video_annotations,
        "video_clip_sha256_count": matched_video_annotations,
        "video_clip_sha256_total_bytes": sum(
            (clip_root / row["source_clip_video"]).stat().st_size
            for row in rows
            if row["source_clip_exists"]
        ),
        "primary_945_features": len(matched_features),
        "primary_feature_videos_available": primary_feature_videos,
        "primary_feature_videos_missing": len(matched_features) - primary_feature_videos,
        "annotations_without_video_clip": len(annotations) - matched_video_annotations,
        "historical_948_features": len(feature_paths),
        "external_features_excluded_from_primary": len(external_paths),
        "manifest_records": len(rows),
        "fold_ids": sorted(fold_ids),
        "external_feature_files": sorted(external_paths),
        "missing_source_features": [
            row["source_annotation_row"]
            for row in rows
            if row["validation_status"] == "annotation_only_no_feature"
        ],
        "validation_status_counts": dict(sorted(status_counts.items())),
        "primary_class_counts": dict(sorted(class_primary.items())),
        "historical_class_counts": dict(sorted(class_historical.items())),
        "source_sha256": {
            "fyp/labels.csv": sha256_file(LABELS_PATH),
            "training_csv_v5_full/extraction_provenance.json": sha256_file(PROVENANCE_PATH),
        },
        "manifest_sha256": sha256_file(MANIFEST_PATH),
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {len(rows)} manifest records: "
        f"{len(matched_features)} primary features, "
        f"{len(external_paths)} external features, "
        f"{len(annotations) - len(matched_features)} annotations without features."
    )


if __name__ == "__main__":
    main()
