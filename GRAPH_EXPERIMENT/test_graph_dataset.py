import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from graph_dataset import (  # noqa: E402
    BALL_NODE,
    CLASS_NAMES,
    GRAPH_VERSION,
    N_NODES,
    NODE_FEATURE_NAMES,
    RAW_COLUMNS,
    SEQ_LEN,
    _build_clip_graph,
    load_graph_dataset,
)


def _raw_clip():
    raw = np.zeros((SEQ_LEN, len(RAW_COLUMNS)), dtype=np.float64)
    for frame in range(SEQ_LEN):
        raw[frame, 0:2] = [500 + frame * 2, 400 + frame]
        for player in range(6):
            raw[frame, 2 + player * 2:4 + player * 2] = [
                250 + (player % 3) * 150 + frame,
                250 + (player // 3) * 200,
            ]
    return raw


def test_clip_graph_shapes_masks_and_separate_edge_types():
    raw = _raw_clip()
    raw[0, 0:2] = 0.0
    raw[0, 2:4] = 0.0
    raw[3, 2:4] = 0.0
    nodes, relation, interaction = _build_clip_graph(raw)

    assert nodes.shape == (SEQ_LEN, N_NODES, len(NODE_FEATURE_NAMES))
    assert relation.shape == interaction.shape == (SEQ_LEN, N_NODES, N_NODES)
    assert np.isfinite(nodes).all()
    assert np.isfinite(relation).all()
    assert np.isfinite(interaction).all()
    assert nodes[0, 0, 4] == 0.0
    assert relation[0, 0].sum() == 0.0
    assert interaction[0].sum() == 0.0
    assert nodes[0, BALL_NODE, 4] == 0.0
    assert nodes[3, 0, 4] == 0.0
    np.testing.assert_allclose(relation, relation.transpose(0, 2, 1))
    np.testing.assert_allclose(interaction, interaction.transpose(0, 2, 1))
    assert np.all(relation[:, BALL_NODE, :] == 0.0)
    assert np.all(relation[:, :, BALL_NODE] == 0.0)
    assert np.all(interaction[:, :BALL_NODE, :BALL_NODE] == 0.0)


def test_clip_graph_is_equivariant_to_player_slot_permutation():
    raw = _raw_clip()
    permutation = np.array([3, 0, 5, 2, 1, 4])
    permuted = raw.copy()
    player_xy = raw[:, 2:].reshape(SEQ_LEN, 6, 2)
    permuted[:, 2:] = player_xy[:, permutation].reshape(SEQ_LEN, 12)

    nodes, relation, interaction = _build_clip_graph(raw)
    permuted_nodes, permuted_relation, permuted_interaction = _build_clip_graph(permuted)

    np.testing.assert_allclose(
        permuted_nodes[:, :6], nodes[:, permutation], atol=1e-6
    )
    np.testing.assert_allclose(
        permuted_nodes[:, BALL_NODE], nodes[:, BALL_NODE], atol=1e-6
    )
    np.testing.assert_allclose(
        permuted_relation[:, :6, :6],
        relation[:, permutation][:, :, permutation],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        permuted_interaction[:, :6, BALL_NODE],
        interaction[:, permutation, BALL_NODE],
        atol=1e-6,
    )


def test_loader_uses_primary_manifest_rows_only(tmp_path):
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    feature_name = "Coordinated_Attack__usa_clip_001.csv"
    raw = _raw_clip()
    feature_path = features_dir / feature_name
    with feature_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow([*RAW_COLUMNS, "target_label"])
        for row in raw:
            writer.writerow([*row, CLASS_NAMES[0]])
    second_feature_name = "Coordinated_Defense__videoplayback (1)_clip_002.csv"
    with (features_dir / second_feature_name).open(
        "w", encoding="utf-8", newline=""
    ) as output:
        writer = csv.writer(output)
        writer.writerow([*RAW_COLUMNS, "target_label"])
        for row in raw:
            writer.writerow([*row, CLASS_NAMES[1]])

    manifest_path = tmp_path / "manifest.csv"
    fields = [
        "primary_945",
        "canonical_label",
        "fold_id",
        "feature_csv",
        "feature_exists",
        "feature_label",
        "feature_frames",
        "feature_sha256",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "primary_945": "True",
                "canonical_label": CLASS_NAMES[0],
                "fold_id": "usa",
                "feature_csv": feature_name,
                "feature_exists": "True",
                "feature_label": CLASS_NAMES[0],
                "feature_frames": SEQ_LEN,
                "feature_sha256": _sha256(feature_path),
            }
        )
        writer.writerow(
            {
                "primary_945": "True",
                "canonical_label": CLASS_NAMES[1],
                "fold_id": "(1)",
                "feature_csv": second_feature_name,
                "feature_exists": "True",
                "feature_label": CLASS_NAMES[1],
                "feature_frames": SEQ_LEN,
                "feature_sha256": _sha256(features_dir / second_feature_name),
            }
        )
        writer.writerow(
            {
                "primary_945": "False",
                "canonical_label": CLASS_NAMES[1],
                "fold_id": "external",
                "feature_csv": "external_clip_not_loaded.csv",
                "feature_exists": "True",
                "feature_label": CLASS_NAMES[1],
                "feature_frames": SEQ_LEN,
                "feature_sha256": "",
            }
        )

    dataset = load_graph_dataset(manifest_path, features_dir)
    assert GRAPH_VERSION == "player_ball_graph_v1"
    assert len(dataset.labels) == 2
    assert dataset.labels.tolist() == [0, 1]
    assert dataset.fold_ids.tolist() == ["usa", "(1)"]
    assert dataset.clip_filenames.tolist() == [feature_name, second_feature_name]
    train, test = dataset.indices_for_fold("usa")
    assert train.tolist() == [1]
    assert test.tolist() == [0]


def _sha256(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()
