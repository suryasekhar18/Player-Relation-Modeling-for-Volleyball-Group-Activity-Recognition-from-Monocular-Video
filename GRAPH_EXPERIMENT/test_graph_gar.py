import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from graph_dataset import CLASS_NAMES, RAW_COLUMNS  # noqa: E402
from graph_gar_dataset import (  # noqa: E402
    GraphGARData,
    N_NODES,
    TARGET_FRAMES,
    _build_node_features,
    frame_resample_indices,
    load_graph_gar_dataset,
)
from graph_gar_small import MODES, GraphGAR, KOnlyGraphGAR, compute_loss  # noqa: E402
from train_graph_gar import (  # noqa: E402
    _active_parameter_count,
    _assert_output_paths_available,
    _metrics,
    _model_state_sha256,
    _new_model,
    _normalise_for_training,
    _probability_columns,
    _run_output_paths,
    _runtime_versions,
    _seed_everything,
    _source_hashes,
    _write_hgb_predictions,
    _write_predictions,
)


def _raw_clip():
    raw = np.zeros((29, len(RAW_COLUMNS)), dtype=np.float64)
    for frame in range(29):
        raw[frame, :2] = [500 + frame, 300 + frame * 0.5]
        for player in range(6):
            raw[frame, 2 + player * 2:4 + player * 2] = [
                100 + player * 180 + frame,
                100 + (player % 2) * 150 + frame,
            ]
    return raw


def _small_graph_data():
    return GraphGARData(
        x=np.zeros((1, 7, TARGET_FRAMES, 5), dtype=np.float32),
        mask=np.ones((1, 7, TARGET_FRAMES), dtype=np.float32),
        kinematics=np.zeros((1, TARGET_FRAMES, 18), dtype=np.float32),
        labels=np.array([0], dtype=np.int64),
        fold_ids=np.array(["fold-a"]),
        clip_filenames=np.array(["clip-a.csv"]),
        raw_frame_counts=np.array([29], dtype=np.int64),
    )


def test_frame_resampling_includes_clip_endpoints():
    indices = frame_resample_indices(29, 16)
    assert len(indices) == 16
    assert indices[0] == 0
    assert indices[-1] == 28
    assert np.all(np.diff(indices) >= 1)


def test_node_adapter_sorts_players_and_preserves_missing_mask():
    raw = _raw_clip()
    raw[3, 2:4] = 0.0
    node, mask = _build_node_features(raw)
    assert node.shape == (N_NODES, 29, 5)
    assert mask.shape == (N_NODES, 29)
    assert np.isfinite(node).all()
    assert mask[5, 3] == 0.0
    assert mask[:6, 3].sum() == 5.0
    present_positions = node[:6, 4, :2][mask[:6, 4] > 0.5]
    assert np.all(np.diff(present_positions[:, 0]) >= 0.0)
    assert np.any(node[:6, :, 4] > 0.0)


def test_manifest_adapter_loads_primary_clip_with_expected_shapes(tmp_path):
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    feature_path = features_dir / "Coordinated_Attack__usa_clip_001.csv"
    raw = _raw_clip()
    with feature_path.open("w", encoding="utf-8", newline="") as output:
        import csv

        writer = csv.writer(output)
        writer.writerow([*RAW_COLUMNS, "target_label"])
        for row in raw:
            writer.writerow([*row, CLASS_NAMES[0]])
    import hashlib
    import csv

    digest = hashlib.sha256(feature_path.read_bytes()).hexdigest()
    manifest_path = tmp_path / "manifest.csv"
    fields = [
        "primary_945", "canonical_label", "fold_id", "feature_csv",
        "feature_exists", "feature_label", "feature_frames", "feature_sha256",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "primary_945": "True",
            "canonical_label": CLASS_NAMES[0],
            "fold_id": "usa",
            "feature_csv": feature_path.name,
            "feature_exists": "True",
            "feature_label": CLASS_NAMES[0],
            "feature_frames": 29,
            "feature_sha256": digest,
        })
    data = load_graph_gar_dataset(manifest_path, features_dir)
    assert data.x.shape == (1, 7, TARGET_FRAMES, 5)
    assert data.mask.shape == (1, 7, TARGET_FRAMES)
    assert data.kinematics.shape == (1, TARGET_FRAMES, 18)
    assert data.raw_frame_counts.tolist() == [29]


def test_kinematic_variants_preserve_shared_inputs_and_mask_after_normalization(
    tmp_path,
):
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    feature_path = features_dir / "Coordinated_Attack__usa_clip_001.csv"
    raw = _raw_clip()
    raw[14, 2:4] = 0.0
    raw[15, 2:4] = [233.0, 115.0]
    with feature_path.open("w", encoding="utf-8", newline="") as output:
        import csv

        writer = csv.writer(output)
        writer.writerow([*RAW_COLUMNS, "target_label"])
        for row in raw:
            writer.writerow([*row, CLASS_NAMES[0]])

    import csv
    import hashlib

    manifest_path = tmp_path / "manifest.csv"
    fields = [
        "primary_945", "canonical_label", "fold_id", "feature_csv",
        "feature_exists", "feature_label", "feature_frames", "feature_sha256",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "primary_945": "True",
            "canonical_label": CLASS_NAMES[0],
            "fold_id": "usa",
            "feature_csv": feature_path.name,
            "feature_exists": "True",
            "feature_label": CLASS_NAMES[0],
            "feature_frames": 29,
            "feature_sha256": hashlib.sha256(feature_path.read_bytes()).hexdigest(),
        })

    source_hash = hashlib.sha256(feature_path.read_bytes()).hexdigest()
    full = load_graph_gar_dataset(manifest_path, features_dir)
    no_gap = load_graph_gar_dataset(
        manifest_path, features_dir, feature_variant="no_gap_fill_motion"
    )
    k14 = load_graph_gar_dataset(
        manifest_path, features_dir, feature_variant="kinematic_14"
    )
    assert np.array_equal(full.x, no_gap.x)
    assert np.array_equal(full.mask, no_gap.mask)
    assert np.array_equal(full.labels, no_gap.labels)
    assert np.array_equal(full.fold_ids, no_gap.fold_ids)
    assert np.array_equal(full.clip_filenames, no_gap.clip_filenames)
    assert np.array_equal(
        full.kinematics[..., :14], no_gap.kinematics[..., :14]
    )
    assert np.array_equal(k14.kinematics, full.kinematics[..., :14])
    assert np.any(full.kinematics[..., 14:] != no_gap.kinematics[..., 14:])

    _, normalized_masked, _ = _normalise_for_training(
        full, np.array([0]), feature_variant="motion_masked"
    )
    _, normalized_full, _ = _normalise_for_training(full, np.array([0]))
    assert np.array_equal(normalized_masked[..., :14], normalized_full[..., :14])
    assert np.all(normalized_masked[..., 14:] == 0.0)
    assert hashlib.sha256(feature_path.read_bytes()).hexdigest() == source_hash


def test_normalization_is_fit_only_on_the_supplied_training_indices():
    x = np.ones((2, 7, TARGET_FRAMES, 5), dtype=np.float32)
    x[1] = 100.0
    kinematics = np.ones((2, TARGET_FRAMES, 18), dtype=np.float32)
    kinematics[1] = 200.0
    data = GraphGARData(
        x=x,
        mask=np.ones((2, 7, TARGET_FRAMES), dtype=np.float32),
        kinematics=kinematics,
        labels=np.array([0, 1]),
        fold_ids=np.array(["train", "test"]),
        clip_filenames=np.array(["a.csv", "b.csv"]),
        raw_frame_counts=np.array([29, 29]),
    )
    normalized_x, normalized_k, stats = _normalise_for_training(
        data, np.array([0])
    )
    assert stats["normalization_fit_samples"] == 1
    assert stats["node_mean"] == [1.0] * 5
    assert stats["kinematic_mean"] == [1.0] * 18
    assert np.all(normalized_x[0] == 0.0)
    assert np.all(normalized_x[1] > 0.0)
    assert np.all(normalized_k[1] > 0.0)


def test_oof_metrics_include_per_class_scores_support_and_confusion_matrix():
    metrics = _metrics(
        np.array([0, 1, 1, 3]),
        np.array([0, 0, 1, 3]),
    )
    assert set(metrics["per_class"]) == set(CLASS_NAMES)
    assert metrics["per_class"][CLASS_NAMES[0]] == {
        "precision": 0.5,
        "recall": 1.0,
        "f1": pytest.approx(2.0 / 3.0),
        "support": 1,
    }
    assert metrics["per_class"][CLASS_NAMES[1]]["support"] == 2
    assert len(metrics["confusion_matrix"]) == len(CLASS_NAMES)
    assert metrics["confusion_matrix"][1][0] == 1
    assert metrics["confusion_matrix"][3][3] == 1


def test_oof_writers_export_all_class_probabilities(tmp_path):
    data = _small_graph_data()
    probabilities = np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32)
    graph_path = tmp_path / "graph.csv"
    _write_predictions(
        graph_path, data, np.array([2]), {("rm", 42): probabilities}
    )
    with graph_path.open(encoding="utf-8", newline="") as source:
        row = next(csv.DictReader(source))
    graph_columns = _probability_columns("graph_prob")
    assert all(column in row for column in graph_columns)
    assert np.allclose([float(row[column]) for column in graph_columns], probabilities[0])
    assert row["seed"] == "42"
    assert row["fold_seed"] == "42"

    hgb_path = tmp_path / "hgb.csv"
    _write_hgb_predictions(hgb_path, data, np.array([2]), probabilities)
    with hgb_path.open(encoding="utf-8", newline="") as source:
        row = next(csv.DictReader(source))
    hgb_columns = _probability_columns("hgb_prob")
    assert all(column in row for column in hgb_columns)
    assert np.allclose([float(row[column]) for column in hgb_columns], probabilities[0])


def test_output_preflight_and_writers_refuse_overwrite(tmp_path):
    paths = _run_output_paths(tmp_path, "existing")
    paths["results"].write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        _assert_output_paths_available(paths)
    assert paths["results"].read_text(encoding="utf-8") == "keep"

    data = _small_graph_data()
    with pytest.raises(FileExistsError):
        _write_predictions(
            paths["results"], data, np.array([0]),
            {("rm", 42): np.array([[1.0, 0.0, 0.0, 0.0]])},
        )
    assert paths["results"].read_text(encoding="utf-8") == "keep"


def test_runtime_and_source_hash_metadata_are_complete():
    runtime = _runtime_versions()
    assert {
        "python", "numpy", "torch", "scikit_learn", "scipy",
    }.issubset(runtime)
    assert all(
        runtime[name]
        for name in ("python", "numpy", "torch", "scikit_learn")
    )
    assert runtime["scipy"] is None or runtime["scipy"]
    hashes = _source_hashes()
    assert {
        "fyp/features.py",
        "GRAPH_EXPERIMENT/graph_gar_dataset.py",
        "GRAPH_EXPERIMENT/graph_gar_small.py",
        "GRAPH_EXPERIMENT/train_graph_gar.py",
    }.issubset(hashes)
    assert all(len(value) == 64 for value in hashes.values())


def test_rm_config_initialization_is_identical_for_all_requested_seeds():
    device = torch.device("cpu")
    for seed in range(42, 47):
        _seed_everything(seed)
        full = _new_model("rm", device, 18, dropout=0.2)
        _seed_everything(seed)
        no_spatial = _new_model("rm_no_spatial", device, 18, dropout=0.2)
        assert _model_state_sha256(full) == _model_state_sha256(no_spatial)
        assert sum(p.numel() for p in full.parameters()) == sum(
            p.numel() for p in no_spatial.parameters()
        )

    k_only = _new_model("k_only", device, 18, dropout=0.2)
    assert k_only.branch.k_proj.in_features == 18


@pytest.mark.parametrize("mode", MODES)
def test_all_modes_have_finite_backward_pass_with_missing_nodes(mode):
    torch.manual_seed(4)
    model = GraphGAR(feat_dim=5, k_dim=18, d=16, mode=mode)
    x = torch.randn(2, 7, TARGET_FRAMES, 5)
    mask = torch.ones(2, 7, TARGET_FRAMES)
    mask[0] = 0.0
    kinematics = torch.randn(2, TARGET_FRAMES, 18)
    targets = torch.tensor([0, 2])
    output = model(x, mask, kinematics)
    loss = compute_loss(output, targets, mode)
    loss.backward()
    assert output["pred"].shape == (2, 4)
    assert torch.isfinite(output["pred"]).all()
    assert torch.isfinite(loss)


def test_rm_no_spatial_keeps_temporal_and_exchange_token_paths_active():
    torch.manual_seed(12)
    model = GraphGAR(feat_dim=5, k_dim=18, d=16, mode="rm_no_spatial")
    x = torch.randn(2, 7, TARGET_FRAMES, 5)
    mask = torch.ones(2, 7, TARGET_FRAMES)
    kinematics = torch.randn(2, TARGET_FRAMES, 18)
    output = model(x, mask, kinematics)
    loss = compute_loss(output, torch.tensor([0, 2]), "rm_no_spatial")
    loss.backward()

    assert torch.isfinite(output["pred"]).all()
    assert all(
        parameter.grad is None
        for layer in (model.relation.spatial1, model.relation.spatial2)
        for parameter in layer.parameters()
    )
    assert any(
        parameter.grad is not None
        for layer in (
            model.relation.temporal1,
            model.relation.temporal2,
            model.relation.temporal,
        )
        for parameter in layer.parameters()
    )
    assert model.relation.empty.grad is not None
    assert _active_parameter_count(model) < sum(
        parameter.numel() for parameter in model.parameters()
    )


def test_k_only_configuration_has_finite_forward_and_gradients():
    torch.manual_seed(13)
    model = KOnlyGraphGAR(k_dim=18, d=16, max_frames=TARGET_FRAMES)
    x = torch.randn(2, 7, TARGET_FRAMES, 5)
    mask = torch.ones(2, 7, TARGET_FRAMES)
    kinematics = torch.randn(2, TARGET_FRAMES, 18)
    output = model(x, mask, kinematics)
    loss = compute_loss(output, torch.tensor([0, 2]), "k_only")
    loss.backward()
    assert output["pred"].shape == (2, 4)
    assert torch.isfinite(output["pred"]).all()
    assert torch.isfinite(loss)
    assert all(parameter.grad is not None for parameter in model.parameters())


@pytest.mark.parametrize(
    ("width", "expected_parameters"),
    [(80, 59_204), (104, 96_932)],
)
def test_widened_k_only_controls_have_finite_forward_and_gradients(
    width, expected_parameters
):
    torch.manual_seed(14)
    model = _new_model(
        "k_only", torch.device("cpu"), 18, dropout=0.2, k_only_width=width
    )
    x = torch.randn(2, 7, TARGET_FRAMES, 5)
    mask = torch.ones(2, 7, TARGET_FRAMES)
    kinematics = torch.randn(2, TARGET_FRAMES, 18)

    output = model(x, mask, kinematics)
    loss = compute_loss(output, torch.tensor([0, 2]), "k_only")
    loss.backward()

    assert sum(parameter.numel() for parameter in model.parameters()) == expected_parameters
    assert torch.isfinite(output["pred"]).all()
    assert torch.isfinite(loss)
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_im_no_ball_mode_is_invariant_to_ball_node_features():
    torch.manual_seed(9)
    model = GraphGAR(feat_dim=5, k_dim=18, d=16, mode="im_no_ball").eval()
    x = torch.randn(2, 7, TARGET_FRAMES, 5)
    changed = x.clone()
    changed[:, 6] += 100.0
    mask = torch.ones(2, 7, TARGET_FRAMES)
    kinematics = torch.randn(2, TARGET_FRAMES, 18)
    with torch.inference_mode():
        original_output = model(x, mask, kinematics)["pred"]
        changed_output = model(changed, mask, kinematics)["pred"]
    torch.testing.assert_close(original_output, changed_output)
