"""Build graph-ready tensors from the frozen volleyball clip manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FEATURES_DIR = ROOT / "training_csv_v5_full"
MANIFEST_PATH = Path(__file__).resolve().parent / "dataset_manifest.csv"
CLASS_NAMES = (
    "Coordinated Attack",
    "Coordinated Defense",
    "Delayed Support",
    "Spacing Breakdown",
)
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
GRAPH_VERSION = "player_ball_graph_v1"
SEQ_LEN = 29
N_PLAYERS = 6
BALL_NODE = N_PLAYERS
N_NODES = N_PLAYERS + 1
NODE_FEATURE_NAMES = (
    "relative_x",
    "relative_y",
    "velocity_x",
    "velocity_y",
    "present",
)
RAW_COLUMNS = (
    "ball_x", "ball_y",
    *(f"p{i}_{axis}" for i in range(1, N_PLAYERS + 1) for axis in ("x", "y")),
)

sys.path.insert(0, str(ROOT / "fyp"))
from features import (  # noqa: E402
    raw_frame_to_arrays,
    recover_identity,
)


@dataclass(frozen=True)
class GraphDataset:
    """Dense, padded graph tensors and their sample-level labels and groups."""

    node_features: np.ndarray
    relation_edge_weights: np.ndarray
    interaction_edge_weights: np.ndarray
    labels: np.ndarray
    fold_ids: np.ndarray
    clip_filenames: np.ndarray

    def __post_init__(self):
        n = len(self.labels)
        expected_nodes = (n, SEQ_LEN, N_NODES)
        if self.node_features.shape != (*expected_nodes, len(NODE_FEATURE_NAMES)):
            raise ValueError(f"Invalid node_features shape: {self.node_features.shape}")
        expected_edges = (n, SEQ_LEN, N_NODES, N_NODES)
        if self.relation_edge_weights.shape != expected_edges:
            raise ValueError(
                f"Invalid relation_edge_weights shape: {self.relation_edge_weights.shape}"
            )
        if self.interaction_edge_weights.shape != expected_edges:
            raise ValueError(
                "Invalid interaction_edge_weights shape: "
                f"{self.interaction_edge_weights.shape}"
            )
        if self.fold_ids.shape != (n,) or self.clip_filenames.shape != (n,):
            raise ValueError("Sample metadata length does not match labels")
        if np.any((self.labels < 0) | (self.labels >= len(CLASS_NAMES))):
            raise ValueError("Class index is outside the configured four classes")
        if not all(
            np.isfinite(array).all()
            for array in (
                self.node_features,
                self.relation_edge_weights,
                self.interaction_edge_weights,
            )
        ):
            raise ValueError("Graph tensors contain NaN or infinite values")

    def indices_for_fold(self, fold_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Return held-out and remaining sample indices for one source video."""
        test = np.flatnonzero(self.fold_ids == fold_id)
        train = np.flatnonzero(self.fold_ids != fold_id)
        if not len(test):
            raise ValueError(f"Fold {fold_id!r} is not present in the dataset")
        if not len(train):
            raise ValueError(f"Fold {fold_id!r} leaves no training examples")
        return train, test

    def save(self, path: Path) -> None:
        """Save tensors and metadata to a compressed NumPy archive."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            graph_version=np.asarray(GRAPH_VERSION),
            class_names=np.asarray(CLASS_NAMES),
            node_feature_names=np.asarray(NODE_FEATURE_NAMES),
            ball_node=np.asarray(BALL_NODE, dtype=np.int64),
            node_features=self.node_features,
            relation_edge_weights=self.relation_edge_weights,
            interaction_edge_weights=self.interaction_edge_weights,
            labels=self.labels,
            fold_ids=self.fold_ids,
            clip_filenames=self.clip_filenames,
        )


def _read_clip_csv(path: Path) -> tuple[np.ndarray, str]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"Empty feature CSV: {path}")
        missing_columns = set(RAW_COLUMNS).difference(reader.fieldnames)
        if missing_columns:
            raise ValueError(f"{path} lacks raw columns: {sorted(missing_columns)}")
        if "target_label" not in reader.fieldnames:
            raise ValueError(f"{path} lacks target_label")

        rows = []
        labels = set()
        for line_number, row in enumerate(reader, start=2):
            labels.add(row["target_label"].strip())
            values = []
            for column in RAW_COLUMNS:
                value = row[column].strip()
                try:
                    values.append(float(value) if value else np.nan)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid {column} value in {path}, line {line_number}: {value!r}"
                    ) from exc
            rows.append(values)

    if len(labels) != 1:
        raise ValueError(f"Expected one target_label in {path}; found {sorted(labels)}")
    if len(rows) != SEQ_LEN:
        raise ValueError(f"Expected {SEQ_LEN} rows in {path}; found {len(rows)}")
    return np.asarray(rows, dtype=np.float64), labels.pop()


def _normalise_frame(
    players: np.ndarray, ball: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Return centered, scale-normalized coordinates and a frame scale."""
    present = np.isfinite(players).all(axis=1)
    if present.any():
        center = players[present].mean(axis=0)
    else:
        center = np.zeros(2, dtype=np.float64)

    if present.sum() > 1:
        points = players[present]
        distances = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
        upper = distances[np.triu_indices(len(points), k=1)]
        positive = upper[upper > 1e-8]
        scale = float(positive.mean()) if positive.size else 1.0
    else:
        scale = 1.0

    normalized_players = np.zeros((N_PLAYERS, 2), dtype=np.float64)
    normalized_players[present] = (players[present] - center) / scale
    ball_present = float(np.isfinite(ball).all())
    normalized_ball = (
        (ball - center) / scale if ball_present and present.any() else np.zeros(2)
    )
    return normalized_players, scale, normalized_ball, ball_present


def _build_clip_graph(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    players, ball = raw_frame_to_arrays(raw)
    players = recover_identity(players)

    node_features = np.zeros((SEQ_LEN, N_NODES, len(NODE_FEATURE_NAMES)), dtype=np.float32)
    relation_edges = np.zeros((SEQ_LEN, N_NODES, N_NODES), dtype=np.float32)
    interaction_edges = np.zeros_like(relation_edges)

    for frame_index in range(SEQ_LEN):
        player_xy, _, ball_xy, ball_present = _normalise_frame(
            players[frame_index], ball[frame_index]
        )
        player_present = np.isfinite(players[frame_index]).all(axis=1)
        node_features[frame_index, :N_PLAYERS, :2] = player_xy
        node_features[frame_index, :N_PLAYERS, 4] = player_present.astype(np.float32)
        node_features[frame_index, BALL_NODE, :2] = ball_xy
        node_features[frame_index, BALL_NODE, 4] = ball_present

        if frame_index:
            previous_players_present = np.isfinite(players[frame_index - 1]).all(axis=1)
            valid_velocity = player_present & previous_players_present
            previous_normalized, _, _, _ = _normalise_frame(
                players[frame_index - 1], ball[frame_index - 1]
            )
            node_features[frame_index, np.flatnonzero(valid_velocity), 2:4] = (
                player_xy[valid_velocity] - previous_normalized[valid_velocity]
            )
            previous_ball_present = np.isfinite(ball[frame_index - 1]).all()
            if ball_present and previous_ball_present:
                node_features[frame_index, BALL_NODE, 2:4] = ball_xy - previous_normalized_ball(
                    players[frame_index - 1], ball[frame_index - 1]
                )

        if player_present.any():
            deltas = players[frame_index, :, None, :] - players[frame_index, None, :, :]
            distances = np.linalg.norm(deltas, axis=-1)
            valid_pairs = player_present[:, None] & player_present[None, :]
            scale = _normalise_frame(players[frame_index], ball[frame_index])[1]
            relation_weights = np.exp(-distances / scale)
            relation_edges[frame_index, :N_PLAYERS, :N_PLAYERS] = np.where(
                valid_pairs, relation_weights, 0.0
            ).astype(np.float32)

        if ball_present:
            valid_distances = np.isfinite(players[frame_index]).all(axis=1)
            if valid_distances.any():
                distances_to_ball = np.linalg.norm(
                    players[frame_index, valid_distances] - ball[frame_index], axis=1
                )
                scale = _normalise_frame(players[frame_index], ball[frame_index])[1]
                weights = np.exp(-distances_to_ball / scale).astype(np.float32)
                player_indices = np.flatnonzero(valid_distances)
                interaction_edges[frame_index, player_indices, BALL_NODE] = weights
                interaction_edges[frame_index, BALL_NODE, player_indices] = weights

    return node_features, relation_edges, interaction_edges


def previous_normalized_ball(players: np.ndarray, ball: np.ndarray) -> np.ndarray:
    _, _, normalized_ball, ball_present = _normalise_frame(players, ball)
    if not ball_present:
        return np.zeros(2, dtype=np.float64)
    return normalized_ball


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_graph_dataset(
    manifest_path: Path = MANIFEST_PATH,
    features_dir: Path = FEATURES_DIR,
) -> GraphDataset:
    """Load only manifest rows marked primary_945 and build graph tensors."""
    manifest_path = Path(manifest_path)
    features_dir = Path(features_dir)
    samples = []
    with manifest_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {
            "primary_945",
            "canonical_label",
            "fold_id",
            "feature_csv",
            "feature_exists",
            "feature_label",
            "feature_frames",
            "feature_sha256",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected manifest columns in {manifest_path}")
        for row in reader:
            if row["primary_945"].strip().lower() != "true":
                continue
            if row["feature_exists"].strip().lower() != "true":
                raise ValueError(f"Primary row has no feature CSV: {row['manifest_id']}")
            label = row["canonical_label"].strip()
            if label not in CLASS_TO_INDEX:
                raise ValueError(f"Unexpected class in {row['manifest_id']}: {label!r}")
            if row["feature_label"].strip() != label:
                raise ValueError(f"Manifest label mismatch in {row['manifest_id']}")
            if int(row["feature_frames"]) != SEQ_LEN:
                raise ValueError(f"Unexpected frame count in {row['manifest_id']}")
            samples.append(row)

    if not samples:
        raise ValueError(f"No primary samples in manifest: {manifest_path}")

    samples.sort(key=lambda row: row["feature_csv"])
    nodes, relation_edges, interaction_edges = [], [], []
    labels, folds, filenames = [], [], []
    for row in samples:
        feature_path = features_dir / row["feature_csv"]
        if not feature_path.is_file():
            raise FileNotFoundError(feature_path)
        expected_digest = row["feature_sha256"].strip()
        if not expected_digest:
            raise ValueError(f"Primary row has no feature hash: {row['feature_csv']}")
        if _sha256_file(feature_path) != expected_digest:
            raise ValueError(f"Feature hash disagrees with frozen manifest: {feature_path}")
        raw, feature_label = _read_clip_csv(feature_path)
        if CLASS_TO_INDEX[feature_label] != CLASS_TO_INDEX[row["canonical_label"]]:
            raise ValueError(f"Feature target label disagrees with manifest: {feature_path}")
        node, relation, interaction = _build_clip_graph(raw)
        nodes.append(node)
        relation_edges.append(relation)
        interaction_edges.append(interaction)
        labels.append(CLASS_TO_INDEX[row["canonical_label"]])
        folds.append(row["fold_id"])
        filenames.append(row["feature_csv"])

    return GraphDataset(
        node_features=np.stack(nodes),
        relation_edge_weights=np.stack(relation_edges),
        interaction_edge_weights=np.stack(interaction_edges),
        labels=np.asarray(labels, dtype=np.int64),
        fold_ids=np.asarray(folds, dtype=str),
        clip_filenames=np.asarray(filenames, dtype=str),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for a compressed .npz tensor bundle",
    )
    args = parser.parse_args()

    dataset = load_graph_dataset(args.manifest, args.features_dir)
    fold_counts = {
        fold: int(np.count_nonzero(dataset.fold_ids == fold))
        for fold in sorted(set(dataset.fold_ids.tolist()))
    }
    class_counts = {
        name: int(np.count_nonzero(dataset.labels == index))
        for index, name in enumerate(CLASS_NAMES)
    }
    summary = {
        "graph_version": GRAPH_VERSION,
        "n_samples": len(dataset.labels),
        "n_frames": SEQ_LEN,
        "n_nodes": N_NODES,
        "ball_node_index": BALL_NODE,
        "node_features": list(NODE_FEATURE_NAMES),
        "class_counts": class_counts,
        "fold_counts": fold_counts,
        "relation_graph": "weighted player-player edges; exp(-distance / frame mean pair distance)",
        "interaction_graph": "weighted symmetric player-ball edges; exp(-distance / frame mean pair distance)",
        "output": str(args.output.resolve()) if args.output else None,
    }
    if args.output:
        dataset.save(args.output)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
