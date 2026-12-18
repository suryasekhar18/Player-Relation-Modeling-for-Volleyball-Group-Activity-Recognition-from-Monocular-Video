"""Build the frozen 945-clip dataset for the small GraphGAR ablations."""

from __future__ import annotations

import csv
import hashlib
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
FEATURES_DIR = REPO_ROOT / "training_csv_v5_full"
MANIFEST_PATH = ROOT / "dataset_manifest.csv"
N_PLAYERS = 6
N_NODES = 7
RAW_FRAMES = 29
TARGET_FRAMES = 16
NODE_FEATURES = ("x", "y", "vx", "vy", "speed")
KINEMATIC_DIM = 18
TEAM_FEATURE_DIM = 14
FEATURE_VARIANTS = (
    "full",
    "motion_masked",
    "no_gap_fill_motion",
    "kinematic_14",
)

sys.path.insert(0, str(REPO_ROOT / "fyp"))
from features import (  # noqa: E402
    COURT_H_CM,
    COURT_W_CM,
    build_model_sequence,
    kinematic_features,
    raw_frame_to_arrays,
    recover_identity,
)

sys.path.insert(0, str(ROOT))
from graph_dataset import (  # noqa: E402
    CLASS_NAMES,
    RAW_COLUMNS,
    _read_clip_csv,
)


@dataclass(frozen=True)
class GraphGARData:
    x: np.ndarray
    mask: np.ndarray
    kinematics: np.ndarray
    labels: np.ndarray
    fold_ids: np.ndarray
    clip_filenames: np.ndarray
    raw_frame_counts: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.labels)
        expected_x = (n, N_NODES, TARGET_FRAMES, len(NODE_FEATURES))
        if self.x.shape != expected_x:
            raise ValueError(f"Invalid X shape: {self.x.shape}; expected {expected_x}")
        if self.mask.shape != expected_x[:3]:
            raise ValueError(f"Invalid M shape: {self.mask.shape}")
        if (
            self.kinematics.ndim != 3
            or self.kinematics.shape[:2] != (n, TARGET_FRAMES)
            or self.kinematics.shape[2] not in (TEAM_FEATURE_DIM, KINEMATIC_DIM)
        ):
            raise ValueError(f"Invalid K shape: {self.kinematics.shape}")
        if any(len(value) != n for value in (
            self.fold_ids, self.clip_filenames, self.raw_frame_counts
        )):
            raise ValueError("Dataset metadata length differs from label count")
        if not (
            np.isfinite(self.x).all()
            and np.isfinite(self.kinematics).all()
            and np.isfinite(self.mask).all()
        ):
            raise ValueError("GraphGAR inputs contain NaN or infinite values")

    def indices_for_fold(self, fold: str) -> tuple[np.ndarray, np.ndarray]:
        test = np.flatnonzero(self.fold_ids == fold)
        train = np.flatnonzero(self.fold_ids != fold)
        if not len(test) or not len(train):
            raise ValueError(f"Invalid held-out fold {fold!r}")
        return train, test


def frame_resample_indices(source_frames: int, target_frames: int = TARGET_FRAMES) -> np.ndarray:
    if source_frames < 1 or target_frames < 1:
        raise ValueError("Source and target frame counts must be positive")
    return np.rint(np.linspace(0, source_frames - 1, target_frames)).astype(np.int64)


def _stable_player_order(xy: np.ndarray) -> np.ndarray:
    present = np.isfinite(xy).all(axis=1)
    indices = np.flatnonzero(present)
    missing = np.flatnonzero(~present)
    if len(indices):
        order = np.lexsort((indices, xy[indices, 1], xy[indices, 0]))
        indices = indices[order]
    return np.concatenate([indices, missing])


def _build_node_features(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if raw.shape != (RAW_FRAMES, len(RAW_COLUMNS)):
        raise ValueError(
            f"Expected raw clip shape ({RAW_FRAMES}, {len(RAW_COLUMNS)}); "
            f"found {raw.shape}"
        )
    players_raw, ball_raw = raw_frame_to_arrays(raw)
    players = recover_identity(players_raw)
    frames = len(raw)
    x = np.zeros((N_NODES, frames, len(NODE_FEATURES)), dtype=np.float32)
    mask = np.zeros((N_NODES, frames), dtype=np.float32)

    players_xy = players.copy()
    players_xy[..., 0] /= COURT_W_CM
    players_xy[..., 1] /= COURT_H_CM
    players_v = np.zeros_like(players_xy)
    if frames > 1:
        consecutive = (
            np.isfinite(players_xy[1:]).all(axis=-1)
            & np.isfinite(players_xy[:-1]).all(axis=-1)
        )
        delta = players_xy[1:] - players_xy[:-1]
        players_v[1:] = np.where(consecutive[..., None], delta, 0.0)

    ball_xy = ball_raw.copy()
    ball_xy[:, 0] /= COURT_W_CM
    ball_xy[:, 1] /= COURT_H_CM
    ball_v = np.zeros_like(ball_xy)
    if frames > 1:
        consecutive_ball = (
            np.isfinite(ball_xy[1:]).all(axis=-1)
            & np.isfinite(ball_xy[:-1]).all(axis=-1)
        )
        ball_v[1:] = np.where(
            consecutive_ball[:, None], ball_xy[1:] - ball_xy[:-1], 0.0
        )

    for frame in range(frames):
        player_present = np.isfinite(players_xy[frame]).all(axis=1)
        order = _stable_player_order(players_xy[frame])
        ordered_xy = players_xy[frame, order]
        ordered_v = players_v[frame, order]
        ordered_present = player_present[order]
        x[:N_PLAYERS, frame, :2] = np.where(
            ordered_present[:, None], ordered_xy, 0.0
        )
        x[:N_PLAYERS, frame, 2:4] = np.where(
            ordered_present[:, None], ordered_v, 0.0
        )
        x[:N_PLAYERS, frame, 4] = np.linalg.norm(
            x[:N_PLAYERS, frame, 2:4], axis=1
        )
        mask[:N_PLAYERS, frame] = ordered_present.astype(np.float32)

        if np.isfinite(ball_xy[frame]).all():
            x[N_PLAYERS, frame, :2] = ball_xy[frame]
            x[N_PLAYERS, frame, 2:4] = ball_v[frame]
            x[N_PLAYERS, frame, 4] = np.linalg.norm(ball_v[frame])
            mask[N_PLAYERS, frame] = 1.0
    return x, mask


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def primary_frame_count_distribution(manifest_path: Path = MANIFEST_PATH) -> dict[int, int]:
    counts: Counter[int] = Counter()
    with Path(manifest_path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "primary_945" not in reader.fieldnames:
            raise ValueError(f"Invalid graph manifest: {manifest_path}")
        for row in reader:
            if row["primary_945"].strip().lower() == "true":
                counts[int(row["feature_frames"])] += 1
    return dict(sorted(counts.items()))


def load_graph_gar_dataset(
    manifest_path: Path = MANIFEST_PATH,
    features_dir: Path = FEATURES_DIR,
    feature_variant: str = "full",
) -> GraphGARData:
    if feature_variant not in FEATURE_VARIANTS:
        raise ValueError(
            f"Unknown feature variant {feature_variant!r}; "
            f"expected one of {FEATURE_VARIANTS}"
        )

    samples = []
    with Path(manifest_path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {
            "primary_945", "canonical_label", "fold_id", "feature_csv",
            "feature_exists", "feature_label", "feature_frames", "feature_sha256",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected manifest columns in {manifest_path}")
        for row in reader:
            if row["primary_945"].strip().lower() != "true":
                continue
            if row["feature_exists"].strip().lower() != "true":
                raise ValueError(f"Primary feature missing: {row['feature_csv']}")
            if row["feature_label"].strip() != row["canonical_label"].strip():
                raise ValueError(f"Manifest label mismatch: {row['feature_csv']}")
            if int(row["feature_frames"]) != RAW_FRAMES:
                raise ValueError(
                    f"Expected {RAW_FRAMES} feature rows in {row['feature_csv']}"
                )
            samples.append(row)
    samples.sort(key=lambda row: row["feature_csv"])
    if not samples:
        raise ValueError("The manifest contains no primary_945 clips")

    all_x, all_mask, all_k, labels, folds, filenames, frame_counts = (
        [], [], [], [], [], [], []
    )
    sample_indices = frame_resample_indices(RAW_FRAMES, TARGET_FRAMES)
    for row in samples:
        filename = row["feature_csv"].strip()
        path = Path(features_dir) / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        expected_hash = row["feature_sha256"].strip()
        if not expected_hash or _sha256_file(path) != expected_hash:
            raise ValueError(f"Feature hash disagrees with frozen manifest: {path}")
        raw, feature_label = _read_clip_csv(path)
        if feature_label != row["canonical_label"].strip():
            raise ValueError(f"Feature target label disagrees with manifest: {path}")
        node_features, presence = _build_node_features(raw)
        group_features = build_model_sequence(raw, target_len=RAW_FRAMES)
        if feature_variant == "no_gap_fill_motion":
            players, _ = raw_frame_to_arrays(raw)
            recovered = recover_identity(players)
            group_features = group_features.copy()
            group_features[:, TEAM_FEATURE_DIM:] = kinematic_features(recovered)
        elif feature_variant == "kinematic_14":
            group_features = group_features[:, :TEAM_FEATURE_DIM]
        node_features = node_features[:, sample_indices]
        presence = presence[:, sample_indices]
        group_features = group_features[sample_indices]
        all_x.append(node_features)
        all_mask.append(presence)
        all_k.append(group_features)
        labels.append(CLASS_NAMES.index(feature_label))
        folds.append(row["fold_id"].strip())
        filenames.append(filename)
        frame_counts.append(len(raw))

    return GraphGARData(
        x=np.stack(all_x).astype(np.float32),
        mask=np.stack(all_mask).astype(np.float32),
        kinematics=np.stack(all_k).astype(np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        fold_ids=np.asarray(folds, dtype=str),
        clip_filenames=np.asarray(filenames, dtype=str),
        raw_frame_counts=np.asarray(frame_counts, dtype=np.int64),
    )
