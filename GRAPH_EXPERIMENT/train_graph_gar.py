"""Run five-seed, source-video-held-out GraphGAR ablations and HGB reference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import make_pipeline
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
RESULTS_DIR = ROOT / "results"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO_ROOT / "fyp"))

from graph_dataset import CLASS_NAMES, _read_clip_csv  # noqa: E402
from graph_gar_dataset import (  # noqa: E402
    FEATURES_DIR,
    FEATURE_VARIANTS,
    KINEMATIC_DIM,
    MANIFEST_PATH,
    TEAM_FEATURE_DIM,
    TARGET_FRAMES,
    GraphGARData,
    load_graph_gar_dataset,
    primary_frame_count_distribution,
)
from graph_gar_small import (  # noqa: E402
    KOnlyGraphGAR,
    TRAINING_MODES,
    GraphGAR,
    augment,
    compute_loss,
)
from ml_classifier import extract as extract_classical_features  # noqa: E402


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = np.arange(len(CLASS_NAMES))
    precision, class_recall, class_f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0,
    )
    per_class = {
        CLASS_NAMES[i]: {
            "precision": float(precision[i]),
            "recall": float(class_recall[i]),
            "f1": float(class_f1[i]),
            "support": int(support[i]),
        }
        for i in labels
    }
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=np.arange(len(CLASS_NAMES)),
            average="macro", zero_division=0,
        )),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "per_class": per_class,
        "per_class_recall": {
            CLASS_NAMES[i]: float(class_recall[i])
            for i in labels
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=labels
        ).astype(int).tolist(),
    }


def _mean_std(rows: list[dict], keys: tuple[str, ...]) -> dict:
    result = {}
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        ddof = 1 if len(values) > 1 else 0
        result[key] = {"mean": float(values.mean()), "std": float(values.std(ddof=ddof))}
    result["per_class_recall"] = {}
    result["per_class_precision"] = {}
    result["per_class_f1"] = {}
    for name in CLASS_NAMES:
        values = np.asarray(
            [row["per_class_recall"][name] for row in rows], dtype=np.float64
        )
        ddof = 1 if len(values) > 1 else 0
        result["per_class_recall"][name] = {
            "mean": float(values.mean()), "std": float(values.std(ddof=ddof))
        }
        for metric, result_key in (
            ("precision", "per_class_precision"),
            ("f1", "per_class_f1"),
        ):
            class_values = np.asarray(
                [row["per_class"][name][metric] for row in rows],
                dtype=np.float64,
            )
            result[result_key][name] = {
                "mean": float(class_values.mean()),
                "std": float(class_values.std(ddof=ddof)),
            }
    return result


def _normalise_for_training(
    data: GraphGARData,
    train_indices: np.ndarray,
    feature_variant: str = "full",
) -> tuple[np.ndarray, np.ndarray, dict]:
    if feature_variant not in FEATURE_VARIANTS:
        raise ValueError(
            f"Unknown feature variant {feature_variant!r}; "
            f"expected one of {FEATURE_VARIANTS}"
        )
    node_mask = data.mask[train_indices] > 0.5
    observed = data.x[train_indices][node_mask]
    if not len(observed):
        raise ValueError("No visible nodes in the current training split")
    x_mean = observed.mean(axis=0).astype(np.float32)
    x_std = observed.std(axis=0).astype(np.float32)
    x_std[x_std < 1e-6] = 1.0
    k_train = data.kinematics[train_indices]
    k_mean = k_train.mean(axis=(0, 1)).astype(np.float32)
    k_std = k_train.std(axis=(0, 1)).astype(np.float32)
    k_std[k_std < 1e-6] = 1.0

    x = np.where(
        data.mask[..., None] > 0.5,
        (data.x - x_mean) / x_std,
        0.0,
    ).astype(np.float32)
    kinematics = ((data.kinematics - k_mean) / k_std).astype(np.float32)
    if feature_variant == "motion_masked":
        if kinematics.shape[-1] != KINEMATIC_DIM:
            raise ValueError("motion_masked requires all 18 kinematic channels")
        kinematics[..., TEAM_FEATURE_DIM:] = 0.0
    stats = {
        "node_mean": x_mean.tolist(),
        "node_std": x_std.tolist(),
        "kinematic_mean": k_mean.tolist(),
        "kinematic_std": k_std.tolist(),
        "normalization_fit_samples": int(len(train_indices)),
    }
    return x, kinematics, stats


def _class_weights(labels: np.ndarray, train_indices: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels[train_indices], minlength=len(CLASS_NAMES))
    if np.any(counts == 0):
        absent = [CLASS_NAMES[i] for i in np.flatnonzero(counts == 0)]
        raise ValueError(f"Training split is missing classes: {absent}")
    weights = 1.0 / counts.astype(np.float32)
    weights /= weights.mean()
    return torch.from_numpy(weights)


def _loader(
    x: np.ndarray,
    mask: np.ndarray,
    kinematics: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(x[indices]),
        torch.from_numpy(mask[indices]),
        torch.from_numpy(kinematics[indices]),
        torch.from_numpy(labels[indices].astype(np.int64)),
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        generator=generator,
    )


def _predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities, labels = [], []
    with torch.inference_mode():
        for x, mask, kinematics, target in loader:
            output = model(
                x.to(device), mask.to(device), kinematics.to(device)
            )["pred"]
            probabilities.append(torch.softmax(output, dim=-1).cpu().numpy())
            labels.append(target.numpy())
    return np.concatenate(probabilities), np.concatenate(labels)


def _prediction_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    probabilities, labels = [], []
    loss_sum = 0.0
    with torch.inference_mode():
        for x, mask, kinematics, target in loader:
            target_device = target.to(device)
            output = model(
                x.to(device), mask.to(device), kinematics.to(device)
            )["pred"]
            loss_sum += nn.functional.cross_entropy(
                output, target_device, reduction="sum"
            ).item()
            probabilities.append(torch.softmax(output, dim=-1).cpu().numpy())
            labels.append(target.numpy())
    return (
        np.concatenate(probabilities),
        np.concatenate(labels),
        loss_sum / sum(len(batch) for batch in labels),
    )


def _train_epochs(
    model: nn.Module,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    valid_loader: DataLoader | None,
    class_weights: torch.Tensor,
    mode: str,
    max_epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    device: torch.device,
    label_smoothing: float = 0.05,
    log_prefix: str = "",
) -> tuple[int, float, list[dict]]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-5
        )
        if valid_loader is not None
        else None
    )
    best_epoch = 0
    best_score = -1.0
    stale_epochs = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for x, mask, kinematics, target in train_loader:
            if mode != "k_only":
                x, mask = augment(x, mask)
            optimizer.zero_grad(set_to_none=True)
            output = model(
                x.to(device), mask.to(device), kinematics.to(device)
            )
            loss = compute_loss(
                output, target.to(device), mode,
                class_weights=class_weights.to(device),
                smooth=label_smoothing,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss in {mode}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            batch_count = int(target.numel())
            train_loss_sum += float(loss.item()) * batch_count
            train_count += batch_count

        if valid_loader is None:
            best_epoch = epoch
            continue
        train_probabilities, train_targets, train_eval_loss = _prediction_metrics(
            model, train_eval_loader, device
        )
        valid_probabilities, valid_targets, valid_loss = _prediction_metrics(
            model, valid_loader, device
        )
        train_metrics = _metrics(train_targets, train_probabilities.argmax(axis=1))
        valid_metrics = _metrics(valid_targets, valid_probabilities.argmax(axis=1))
        score = valid_metrics["macro_f1"]
        row = {
            "epoch": epoch,
            "train_loss": train_loss_sum / train_count,
            "train_eval_loss": train_eval_loss,
            "train_macro_f1": train_metrics["macro_f1"],
            "validation_loss": valid_loss,
            "validation_macro_f1": score,
            "validation_accuracy": valid_metrics["accuracy"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"{log_prefix}epoch={epoch:03d} "
            f"train_loss={row['train_loss']:.4f} "
            f"val_loss={valid_loss:.4f} "
            f"train_macro_f1={row['train_macro_f1']:.4f} "
            f"val_macro_f1={score:.4f} "
            f"lr={row['learning_rate']:.2g}",
            flush=True,
        )
        if score > best_score + 1e-12:
            best_score = float(score)
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
        if scheduler is not None:
            scheduler.step(score)
        if stale_epochs >= patience:
            break
    if best_epoch == 0:
        raise RuntimeError(f"No valid epoch selected for {mode}")
    return best_epoch, best_score, history


def _new_model(
    mode: str,
    device: torch.device,
    k_dim: int,
    dropout: float = 0.2,
    k_only_width: int = 48,
) -> nn.Module:
    if mode == "k_only":
        if k_only_width < 4 or k_only_width % 4:
            raise ValueError("k_only_width must be at least 4 and divisible by 4")
        return KOnlyGraphGAR(
            k_dim=k_dim, d=k_only_width, n_cls=len(CLASS_NAMES),
            drop=dropout, max_frames=TARGET_FRAMES,
        ).to(device)
    return GraphGAR(
        feat_dim=5, k_dim=k_dim, d=48, n_cls=len(CLASS_NAMES),
        drop=dropout, mode=mode, max_frames=TARGET_FRAMES,
    ).to(device)


def _model_state_sha256(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _active_parameter_count(model: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.grad is not None
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_hashes() -> dict[str, str]:
    paths = {
        "fyp/features.py": REPO_ROOT / "fyp" / "features.py",
        "GRAPH_EXPERIMENT/graph_gar_dataset.py": ROOT / "graph_gar_dataset.py",
        "GRAPH_EXPERIMENT/graph_gar_small.py": ROOT / "graph_gar_small.py",
        "GRAPH_EXPERIMENT/train_graph_gar.py": Path(__file__).resolve(),
    }
    return {name: _sha256_file(path) for name, path in paths.items()}


def _runtime_versions() -> dict[str, str | None]:
    versions = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
    }
    for package, distribution in (
        ("scikit_learn", "scikit-learn"),
        ("scipy", "scipy"),
    ):
        try:
            versions[package] = version(distribution)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _run_output_paths(output_dir: Path, tag: str) -> dict[str, Path]:
    output_dir = Path(output_dir)
    return {
        "results": output_dir / f"{tag}_results.json",
        "predictions": output_dir / f"{tag}_predictions.csv",
        "hgb_predictions": output_dir / f"{tag}_hgb_predictions.csv",
    }


def _assert_output_paths_available(paths: dict[str, Path]) -> None:
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing experiment output(s): "
            + ", ".join(existing)
        )


def _fit_graph_fold(
    data: GraphGARData,
    mode: str,
    test_fold: str,
    validation_fold: str,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[np.ndarray, int, float, dict]:
    fold_started = time.perf_counter()
    test_indices = np.flatnonzero(data.fold_ids == test_fold)
    outer_train = np.flatnonzero(data.fold_ids != test_fold)
    inner_train = np.flatnonzero(
        (data.fold_ids != test_fold) & (data.fold_ids != validation_fold)
    )
    validation_indices = np.flatnonzero(data.fold_ids == validation_fold)
    if not len(test_indices) or not len(validation_indices) or not len(inner_train):
        raise ValueError("Invalid nested source-video split")

    normalized_x, normalized_k, selection_stats = _normalise_for_training(
        data, inner_train, args.feature_variant
    )
    selection_train_loader = _loader(
        normalized_x, data.mask, normalized_k, data.labels, inner_train,
        args.batch_size, True, seed,
    )
    train_eval_loader = _loader(
        normalized_x, data.mask, normalized_k, data.labels, inner_train,
        args.eval_batch_size, False, seed,
    )
    validation_eval_loader = _loader(
        normalized_x, data.mask, normalized_k, data.labels, validation_indices,
        args.eval_batch_size, False, seed,
    )
    _seed_everything(seed)
    selector = _new_model(
        mode, device, data.kinematics.shape[-1], args.dropout,
        k_only_width=args.k_only_width,
    )
    selection_initialization_sha256 = _model_state_sha256(selector)
    total_parameter_count = sum(
        parameter.numel() for parameter in selector.parameters()
    )
    selected_epoch, validation_score, epoch_history = _train_epochs(
        selector, selection_train_loader, train_eval_loader,
        validation_eval_loader,
        _class_weights(data.labels, inner_train), mode, args.max_epochs,
        args.patience, args.learning_rate, args.weight_decay, device,
        args.label_smoothing,
        f"[{mode} test={test_fold} val={validation_fold}] ",
    )
    del selector, selection_train_loader, train_eval_loader
    del validation_eval_loader

    normalized_x, normalized_k, refit_stats = _normalise_for_training(
        data, outer_train, args.feature_variant
    )
    refit_loader = _loader(
        normalized_x, data.mask, normalized_k, data.labels, outer_train,
        args.batch_size, True, seed + 100_003,
    )
    _seed_everything(seed)
    model = _new_model(
        mode, device, data.kinematics.shape[-1], args.dropout,
        k_only_width=args.k_only_width,
    )
    refit_initialization_sha256 = _model_state_sha256(model)
    _train_epochs(
        model, refit_loader, refit_loader, None,
        _class_weights(data.labels, outer_train),
        mode, selected_epoch, selected_epoch, args.learning_rate,
        args.weight_decay, device, args.label_smoothing,
    )
    active_parameter_count = _active_parameter_count(model)
    test_loader = _loader(
        normalized_x, data.mask, normalized_k, data.labels, test_indices,
        args.eval_batch_size, False, seed,
    )
    probabilities, _ = _predict(model, test_loader, device)
    details = {
        "test_fold": test_fold,
        "validation_fold": validation_fold,
        "fold_seed": seed,
        "selected_epoch": selected_epoch,
        "best_validation_macro_f1": validation_score,
        "inner_train_samples": int(len(inner_train)),
        "refit_train_samples": int(len(outer_train)),
        "test_samples": int(len(test_indices)),
        "selection_normalization_fit_samples": selection_stats[
            "normalization_fit_samples"
        ],
        "refit_normalization_fit_samples": refit_stats[
            "normalization_fit_samples"
        ],
        "kinematic_dim": int(data.kinematics.shape[-1]),
        "total_instantiated_parameter_count": int(total_parameter_count),
        "active_parameter_count": int(active_parameter_count),
        "initialization_sha256": {
            "selection": selection_initialization_sha256,
            "refit": refit_initialization_sha256,
        },
        "epoch_history": epoch_history,
        "fold_wall_seconds": time.perf_counter() - fold_started,
    }
    return probabilities, selected_epoch, validation_score, details


def _hgb_oof(
    data: GraphGARData,
    features_dir: Path,
    class_weighted: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    feature_rows = []
    for filename in data.clip_filenames:
        raw, _ = _read_clip_csv(Path(features_dir) / str(filename))
        feature_rows.append(extract_classical_features(raw, mode="invariant"))
    features = np.vstack(feature_rows).astype(np.float32)
    predictions = np.full(len(data.labels), -1, dtype=np.int64)
    probabilities = np.full(
        (len(data.labels), len(CLASS_NAMES)), np.nan, dtype=np.float32
    )
    fold_results = []
    for fold in sorted(set(data.fold_ids.tolist())):
        fold_started = time.perf_counter()
        train_indices, test_indices = data.indices_for_fold(fold)
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.06, random_state=42
            ),
        )
        fit_params = {}
        if class_weighted:
            counts = np.bincount(
                data.labels[train_indices], minlength=len(CLASS_NAMES)
            )
            if np.any(counts == 0):
                absent = [
                    CLASS_NAMES[i] for i in np.flatnonzero(counts == 0)
                ]
                raise ValueError(f"HGB training fold is missing classes: {absent}")
            class_weights = len(train_indices) / (
                len(CLASS_NAMES) * counts.astype(np.float64)
            )
            sample_weights = class_weights[data.labels[train_indices]]
            fit_params["histgradientboostingclassifier__sample_weight"] = (
                sample_weights
            )
        model.fit(features[train_indices], data.labels[train_indices], **fit_params)
        fold_predictions = model.predict(features[test_indices])
        fold_probabilities = model.predict_proba(features[test_indices])
        model_classes = model[-1].classes_.astype(np.int64)
        probabilities[test_indices] = 0.0
        probabilities[np.ix_(test_indices, model_classes)] = fold_probabilities
        predictions[test_indices] = fold_predictions
        fold_results.append({
            "fold": fold,
            "collapsed_to_one_class": len(np.unique(fold_predictions)) == 1,
            "predicted_classes": sorted(
                {CLASS_NAMES[int(index)] for index in np.unique(fold_predictions)}
            ),
            "train_samples": int(len(train_indices)),
            "test_samples": int(len(test_indices)),
            "fold_wall_seconds": time.perf_counter() - fold_started,
            **_metrics(data.labels[test_indices], fold_predictions),
        })
    if np.any(predictions < 0) or not np.isfinite(probabilities).all():
        raise RuntimeError("HGB omitted one or more primary clips")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise RuntimeError("HGB OOF probabilities do not sum to one")
    return predictions, probabilities, {
        "metrics": _metrics(data.labels, predictions),
        "fold_metrics": fold_results,
        "protocol": "same eight primary_945 source-video folds; train on other seven",
        "class_weighted": class_weighted,
    }


def _kinematic_summary_features(data: GraphGARData) -> np.ndarray:
    means = data.kinematics.mean(axis=1)
    stds = data.kinematics.std(axis=1)
    return np.concatenate([means, stds], axis=1).astype(np.float32)


def _normalise_mlp_features(
    features: np.ndarray, train_indices: np.ndarray
) -> tuple[np.ndarray, dict]:
    mean = features[train_indices].mean(axis=0).astype(np.float32)
    std = features[train_indices].std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    normalized = ((features - mean) / std).astype(np.float32)
    return normalized, {
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "normalization_fit_samples": int(len(train_indices)),
    }


class KOnlyMLP(nn.Module):
    def __init__(self, input_dim: int = 36, dropout: float = 0.2) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, len(CLASS_NAMES)),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def _mlp_loader(
    features: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(features[indices]),
        torch.from_numpy(labels[indices].astype(np.int64)),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )


def _mlp_prediction_metrics(
    model: KOnlyMLP, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    probabilities, labels = [], []
    loss_sum = 0.0
    with torch.inference_mode():
        for features, target in loader:
            target_device = target.to(device)
            logits = model(features.to(device))
            loss_sum += nn.functional.cross_entropy(
                logits, target_device, reduction="sum"
            ).item()
            probabilities.append(torch.softmax(logits, dim=-1).cpu().numpy())
            labels.append(target.numpy())
    return (
        np.concatenate(probabilities),
        np.concatenate(labels),
        loss_sum / sum(len(batch) for batch in labels),
    )


def _train_mlp(
    model: KOnlyMLP,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    valid_loader: DataLoader | None,
    class_weights: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    log_prefix: str = "",
) -> tuple[int, float, list[dict]]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-5
        )
        if valid_loader is not None
        else None
    )
    best_epoch = 0
    best_score = -1.0
    stale_epochs = 0
    history = []
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for features, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(features.to(device))
            loss = nn.functional.cross_entropy(
                logits,
                targets.to(device),
                weight=class_weights.to(device),
                label_smoothing=args.label_smoothing,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite K-only MLP loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            count = int(targets.numel())
            train_loss_sum += float(loss.item()) * count
            train_count += count

        if valid_loader is None:
            best_epoch = epoch
            continue
        train_prob, train_y, train_eval_loss = _mlp_prediction_metrics(
            model, train_eval_loader, device
        )
        valid_prob, valid_y, valid_loss = _mlp_prediction_metrics(
            model, valid_loader, device
        )
        train_metric = _metrics(train_y, train_prob.argmax(axis=1))
        valid_metric = _metrics(valid_y, valid_prob.argmax(axis=1))
        score = valid_metric["macro_f1"]
        row = {
            "epoch": epoch,
            "train_loss": train_loss_sum / train_count,
            "train_eval_loss": train_eval_loss,
            "train_macro_f1": train_metric["macro_f1"],
            "validation_loss": valid_loss,
            "validation_macro_f1": score,
            "validation_accuracy": valid_metric["accuracy"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"{log_prefix}epoch={epoch:03d} "
            f"train_loss={row['train_loss']:.4f} "
            f"val_loss={valid_loss:.4f} "
            f"train_macro_f1={row['train_macro_f1']:.4f} "
            f"val_macro_f1={score:.4f} "
            f"lr={row['learning_rate']:.2g}",
            flush=True,
        )
        if score > best_score + 1e-12:
            best_score = float(score)
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
        if scheduler is not None:
            scheduler.step(score)
        if stale_epochs >= args.patience:
            break
    if best_epoch == 0:
        raise RuntimeError("No validation epoch selected for K-only MLP")
    return best_epoch, best_score, history


def _run_mlp_oof(
    data: GraphGARData,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
) -> tuple[np.ndarray, dict]:
    raw_features = _kinematic_summary_features(data)
    predictions = np.full((len(data.labels), len(CLASS_NAMES)), np.nan, np.float32)
    folds = sorted(set(data.fold_ids.tolist()))
    fold_results = []
    for fold_index, test_fold in enumerate(folds):
        fold_started = time.perf_counter()
        validation_fold = folds[(fold_index + 1) % len(folds)]
        outer_train = np.flatnonzero(data.fold_ids != test_fold)
        inner_train = np.flatnonzero(
            (data.fold_ids != test_fold) & (data.fold_ids != validation_fold)
        )
        validation_indices = np.flatnonzero(data.fold_ids == validation_fold)
        test_indices = np.flatnonzero(data.fold_ids == test_fold)
        normalized, selection_norm = _normalise_mlp_features(
            raw_features, inner_train
        )
        train_loader = _mlp_loader(
            normalized, data.labels, inner_train, args.batch_size, True,
            seed + fold_index * 100,
        )
        train_eval_loader = _mlp_loader(
            normalized, data.labels, inner_train, args.eval_batch_size, False,
            seed + fold_index * 100,
        )
        valid_loader = _mlp_loader(
            normalized, data.labels, validation_indices, args.eval_batch_size,
            False, seed + fold_index * 100,
        )
        _seed_everything(seed + fold_index * 100)
        selector = KOnlyMLP(dropout=args.dropout).to(device)
        selected_epoch, validation_score, history = _train_mlp(
            selector, train_loader, train_eval_loader, valid_loader,
            _class_weights(data.labels, inner_train), args, device,
            f"[K-MLP test={test_fold} val={validation_fold}] ",
        )
        del selector, train_loader, train_eval_loader, valid_loader

        normalized, refit_norm = _normalise_mlp_features(raw_features, outer_train)
        refit_loader = _mlp_loader(
            normalized, data.labels, outer_train, args.batch_size, True,
            seed + fold_index * 100 + 100_003,
        )
        _seed_everything(seed + fold_index * 100)
        model = KOnlyMLP(dropout=args.dropout).to(device)
        _train_mlp(
            model,
            refit_loader,
            refit_loader,
            None,
            _class_weights(data.labels, outer_train),
            argparse.Namespace(
                **{**vars(args), "max_epochs": selected_epoch}
            ),
            device,
        )
        test_loader = _mlp_loader(
            normalized, data.labels, test_indices, args.eval_batch_size, False,
            seed + fold_index * 100,
        )
        probabilities, _targets, _ = _mlp_prediction_metrics(
            model, test_loader, device
        )
        predictions[test_indices] = probabilities
        metric = _metrics(data.labels[test_indices], probabilities.argmax(axis=1))
        collapsed = len(np.unique(probabilities.argmax(axis=1))) == 1
        row = {
            "test_fold": test_fold,
            "validation_fold": validation_fold,
            "seed": seed,
            "selected_epoch": selected_epoch,
            "best_validation_macro_f1": validation_score,
            "train_samples": int(len(outer_train)),
            "inner_train_samples": int(len(inner_train)),
            "validation_samples": int(len(validation_indices)),
            "test_samples": int(len(test_indices)),
            "selection_normalization": selection_norm,
            "refit_normalization": refit_norm,
            "epoch_history": history,
            "collapsed_to_one_class": collapsed,
            "predicted_classes": sorted(
                {
                    CLASS_NAMES[int(i)]
                    for i in np.unique(probabilities.argmax(axis=1))
                }
            ),
            "fold_wall_seconds": time.perf_counter() - fold_started,
            **metric,
        }
        fold_results.append(row)
        print(
            f"[K-MLP] fold={test_fold} selected_epoch={selected_epoch} "
            f"macro_f1={metric['macro_f1']:.4f} "
            f"fold_wall={row['fold_wall_seconds']:.1f}s"
            + (" COLLAPSE" if collapsed else ""),
            flush=True,
        )
    if not np.isfinite(predictions).all():
        raise RuntimeError("K-only MLP OOF predictions are incomplete")
    return predictions, {
        "metrics": _metrics(data.labels, predictions.argmax(axis=1)),
        "fold_metrics": fold_results,
        "mean_selected_epoch": float(np.mean(
            [row["selected_epoch"] for row in fold_results]
        )),
        "protocol": (
            "36 K-only inputs (per-channel temporal mean and std), train-only "
            "fold-wise standardization, next source-video fold for validation"
        ),
    }


def _mcnemar(y_true: np.ndarray, first: np.ndarray, second: np.ndarray) -> dict:
    first_only = int(np.sum((first == y_true) & (second != y_true)))
    second_only = int(np.sum((first != y_true) & (second == y_true)))
    discordant = first_only + second_only
    if discordant == 0:
        p_value = 1.0
    else:
        from scipy.stats import binomtest

        p_value = float(
            binomtest(min(first_only, second_only), discordant, 0.5).pvalue
        )
    return {
        "graph_correct_hgb_wrong": first_only,
        "hgb_correct_graph_wrong": second_only,
        "discordant_clips": discordant,
        "exact_two_sided_p_value_descriptive_only": p_value,
        "warning": "Clips are clustered by source video; this p-value is descriptive.",
    }


def _write_predictions(
    path: Path,
    data: GraphGARData,
    hgb_predictions: np.ndarray,
    predictions_by_config_seed: dict[tuple[str, int], np.ndarray],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow([
            "config", "seed", "fold_seed", "feature_csv", "fold_id", "true_label",
            "graph_prediction", "graph_confidence",
            *_probability_columns("graph_prob"), "hgb_prediction",
        ])
        for (config, seed), probabilities in sorted(predictions_by_config_seed.items()):
            _validate_probability_matrix(
                probabilities, len(data.labels), f"{config} seed {seed}"
            )
            folds = sorted(set(data.fold_ids.tolist()))
            fold_seed_by_id = {
                fold: seed + fold_index * 100
                for fold_index, fold in enumerate(folds)
            }
            prediction = probabilities.argmax(axis=1)
            confidence = probabilities.max(axis=1)
            for index in range(len(data.labels)):
                writer.writerow([
                    config,
                    seed,
                    fold_seed_by_id[str(data.fold_ids[index])],
                    data.clip_filenames[index],
                    data.fold_ids[index],
                    CLASS_NAMES[int(data.labels[index])],
                    CLASS_NAMES[int(prediction[index])],
                    f"{confidence[index]:.8f}",
                    *[f"{value:.10f}" for value in probabilities[index]],
                    CLASS_NAMES[int(hgb_predictions[index])],
                ])


def _write_hgb_predictions(
    path: Path,
    data: GraphGARData,
    predictions: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    _validate_probability_matrix(probabilities, len(data.labels), "HGB")
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow([
            "feature_csv", "fold_id", "true_label", "hgb_prediction",
            *_probability_columns("hgb_prob"),
        ])
        for index, prediction in enumerate(predictions):
            writer.writerow([
                data.clip_filenames[index],
                data.fold_ids[index],
                CLASS_NAMES[int(data.labels[index])],
                CLASS_NAMES[int(prediction)],
                *[f"{value:.10f}" for value in probabilities[index]],
            ])


def _probability_columns(prefix: str) -> list[str]:
    return [
        f"{prefix}_{name.lower().replace(' ', '_')}"
        for name in CLASS_NAMES
    ]


def _validate_probability_matrix(
    probabilities: np.ndarray, sample_count: int, name: str
) -> None:
    if probabilities.shape != (sample_count, len(CLASS_NAMES)):
        raise ValueError(
            f"{name} probabilities must have shape "
            f"({sample_count}, {len(CLASS_NAMES)}); found {probabilities.shape}"
        )
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0.0):
        raise ValueError(f"{name} probabilities contain invalid values")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError(f"{name} probabilities do not sum to one")


def _validate_feature_variants(
    manifest_path: Path,
    features_dir: Path,
    device: torch.device,
) -> dict:
    full = load_graph_gar_dataset(
        manifest_path, features_dir, feature_variant="full"
    )
    no_gap_fill = load_graph_gar_dataset(
        manifest_path, features_dir, feature_variant="no_gap_fill_motion"
    )
    kinematic_14 = load_graph_gar_dataset(
        manifest_path, features_dir, feature_variant="kinematic_14"
    )
    variants = {
        "full": full,
        "motion_masked": full,
        "no_gap_fill_motion": no_gap_fill,
        "kinematic_14": kinematic_14,
    }

    folds = sorted(set(full.fold_ids.tolist()))
    if len(full.labels) != 945 or len(folds) != 8:
        raise ValueError(
            f"Expected frozen primary dataset (945 clips, 8 folds); "
            f"found {len(full.labels)} clips, folds={folds}"
        )
    if full.kinematics.shape != (945, TARGET_FRAMES, KINEMATIC_DIM):
        raise ValueError(f"Unexpected full K shape: {full.kinematics.shape}")
    if no_gap_fill.kinematics.shape != full.kinematics.shape:
        raise ValueError("No-gap-fill variant changed the K tensor shape")
    if kinematic_14.kinematics.shape != (
        945, TARGET_FRAMES, TEAM_FEATURE_DIM
    ):
        raise ValueError(f"Unexpected K14 shape: {kinematic_14.kinematics.shape}")

    metadata_fields = (
        "labels", "fold_ids", "clip_filenames", "raw_frame_counts",
        "x", "mask",
    )
    for variant_name, variant_data in variants.items():
        if not (
            np.isfinite(variant_data.x).all()
            and np.isfinite(variant_data.mask).all()
            and np.isfinite(variant_data.kinematics).all()
        ):
            raise ValueError(f"{variant_name} contains non-finite data")
        for field in metadata_fields:
            if not np.array_equal(
                getattr(full, field), getattr(variant_data, field)
            ):
                raise ValueError(
                    f"{variant_name} changed shared dataset field {field}"
                )

    if not np.array_equal(
        full.kinematics[..., :TEAM_FEATURE_DIM],
        no_gap_fill.kinematics[..., :TEAM_FEATURE_DIM],
    ):
        raise ValueError("No-gap-fill variant changed K's first 14 channels")
    if not np.array_equal(
        full.kinematics[..., :TEAM_FEATURE_DIM],
        kinematic_14.kinematics,
    ):
        raise ValueError("K14 does not exactly match the first 14 full-K channels")
    changed_motion_values = int(np.count_nonzero(
        full.kinematics[..., TEAM_FEATURE_DIM:]
        != no_gap_fill.kinematics[..., TEAM_FEATURE_DIM:]
    ))
    if changed_motion_values == 0:
        raise ValueError("No-gap-fill counterfactual changed no movement values")

    normalization_checks = 0
    for fold_index, test_fold in enumerate(folds):
        validation_fold = folds[(fold_index + 1) % len(folds)]
        train_splits = {
            "selection": np.flatnonzero(
                (full.fold_ids != test_fold)
                & (full.fold_ids != validation_fold)
            ),
            "refit": np.flatnonzero(full.fold_ids != test_fold),
        }
        for split_name, train_indices in train_splits.items():
            if not len(train_indices):
                raise ValueError(f"Empty {split_name} training split")
            for variant_name, variant_data in variants.items():
                normalized_x, normalized_k, stats = _normalise_for_training(
                    variant_data, train_indices, variant_name
                )
                if stats["normalization_fit_samples"] != len(train_indices):
                    raise ValueError(
                        f"{variant_name} {split_name} normalization used "
                        "the wrong sample count"
                    )
                observed = variant_data.x[train_indices][
                    variant_data.mask[train_indices] > 0.5
                ]
                expected_x_mean = observed.mean(axis=0).astype(np.float32)
                expected_k_mean = variant_data.kinematics[train_indices].mean(
                    axis=(0, 1)
                ).astype(np.float32)
                if not np.array_equal(
                    np.asarray(stats["node_mean"], dtype=np.float32),
                    expected_x_mean,
                ):
                    raise ValueError(
                        f"{variant_name} {split_name} node normalization "
                        "is not based on its training indices"
                    )
                if not np.array_equal(
                    np.asarray(stats["kinematic_mean"], dtype=np.float32),
                    expected_k_mean,
                ):
                    raise ValueError(
                        f"{variant_name} {split_name} K normalization "
                        "is not based on its training indices"
                    )
                if not (
                    np.isfinite(normalized_x).all()
                    and np.isfinite(normalized_k).all()
                ):
                    raise ValueError(
                        f"{variant_name} {split_name} normalization "
                        "produced non-finite values"
                    )
                if variant_name == "motion_masked" and not np.all(
                    normalized_k[..., TEAM_FEATURE_DIM:] == 0.0
                ):
                    raise ValueError(
                        "Motion-masked channels are not exactly zero after normalization"
                    )
                normalization_checks += 1

    initialization_hashes = {}
    parameter_counts = {}
    for seed in range(42, 47):
        seed_hashes = {}
        seed_counts = {}
        for variant_name in ("full", "motion_masked", "no_gap_fill_motion"):
            _seed_everything(seed)
            model = _new_model("rm", device, KINEMATIC_DIM, dropout=0.2)
            seed_hashes[variant_name] = _model_state_sha256(model)
            seed_counts[variant_name] = sum(
                parameter.numel() for parameter in model.parameters()
            )
            del model
        if len(set(seed_hashes.values())) != 1:
            raise ValueError(
                f"Primary variants differ at initialization for seed {seed}"
            )
        if len(set(seed_counts.values())) != 1:
            raise ValueError(
                f"Primary variants have different parameter counts for seed {seed}"
            )
        initialization_hashes[str(seed)] = seed_hashes["full"]
        parameter_counts[str(seed)] = seed_counts["full"]

    return {
        "status": "PASS",
        "clips": len(full.labels),
        "folds": folds,
        "tensor_shapes": {
            "X": list(full.x.shape),
            "M": list(full.mask.shape),
            "K18": list(full.kinematics.shape),
            "K14": list(kinematic_14.kinematics.shape),
        },
        "shared_fields_identical": list(metadata_fields),
        "no_gap_first_14_exact": True,
        "K14_equals_full_first_14_exact": True,
        "no_gap_motion_values_changed": changed_motion_values,
        "normalization_checks": normalization_checks,
        "motion_masked_channels_exactly_zero_after_normalization": True,
        "primary_total_instantiated_parameter_counts": parameter_counts,
        "primary_initialization_sha256": initialization_hashes,
        "feature_source_sha256": _source_hashes(),
        "manifest_sha256": _sha256_file(manifest_path),
        "source_csv_hashes_verified_per_variant": len(full.labels),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--configs", default="rm,both,bicausal")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument(
        "--k-only-width",
        type=int,
        default=48,
        help="K-only Transformer hidden width (must be divisible by 4)",
    )
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tag", default="graph_gar")
    parser.add_argument(
        "--feature-variant",
        choices=FEATURE_VARIANTS,
        default="full",
    )
    parser.add_argument(
        "--validate-feature-variants",
        action="store_true",
        help="Validate all frozen K variants and exit without training",
    )
    args = parser.parse_args()
    configs = tuple(item.strip() for item in args.configs.split(",") if item.strip())
    if not configs or len(set(configs)) != len(configs):
        parser.error("--configs must contain unique mode names")
    unknown = set(configs).difference(TRAINING_MODES)
    if unknown:
        parser.error(
            f"Unknown config(s): {sorted(unknown)}; valid: {TRAINING_MODES}"
        )
    if min(args.seeds, args.max_epochs, args.patience, args.batch_size,
           args.eval_batch_size, args.threads) < 1:
        parser.error(
            "seeds, epochs, patience, batch sizes, and threads must be positive"
        )
    if args.k_only_width < 4 or args.k_only_width % 4:
        parser.error("--k-only-width must be at least 4 and divisible by 4")
    if args.k_only_width != 48 and "k_only" not in configs:
        parser.error("--k-only-width can only be changed when --configs includes k_only")

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; configs={configs}; seeds={args.seeds}")
    distribution = primary_frame_count_distribution(args.manifest)
    print(
        "Primary feature frame-count distribution: "
        + ", ".join(f"{count} frames: {n} clips" for count, n in distribution.items())
    )
    if args.validate_feature_variants:
        validation = _validate_feature_variants(
            args.manifest, args.features_dir, device
        )
        print(json.dumps(validation, indent=2))
        return 0

    output_paths = _run_output_paths(args.output_dir, args.tag)
    _assert_output_paths_available(output_paths)
    data = load_graph_gar_dataset(
        args.manifest,
        args.features_dir,
        feature_variant=args.feature_variant,
    )
    folds = sorted(set(data.fold_ids.tolist()))
    if len(data.labels) != 945 or len(folds) != 8:
        raise ValueError(
            f"Expected frozen primary dataset (945 clips, 8 folds); "
            f"found {len(data.labels)} clips, folds={folds}"
        )
    print(
        f"Loaded X={data.x.shape}, M={data.mask.shape}, "
        f"K={data.kinematics.shape}; folds={folds}"
    )

    hgb_start = time.perf_counter()
    hgb_predictions, hgb_probabilities, hgb_summary = _hgb_oof(
        data, args.features_dir
    )
    print(
        f"HGB same-fold baseline: macro-F1={hgb_summary['metrics']['macro_f1']:.4f}, "
        f"balanced accuracy={hgb_summary['metrics']['balanced_accuracy']:.4f}"
    )
    all_fold_seed_metrics: dict[str, list[dict]] = {name: [] for name in configs}
    all_fold_details: dict[str, list[dict]] = {name: [] for name in configs}
    predictions_by_config_seed: dict[tuple[str, int], np.ndarray] = {}
    mcnemar_results: dict[str, dict] = {}
    started = time.perf_counter()
    seeds = [args.seed + i for i in range(args.seeds)]

    for mode in configs:
        for seed_index, base_seed in enumerate(seeds):
            seed = base_seed
            oof_probabilities = np.full(
                (len(data.labels), len(CLASS_NAMES)), np.nan, dtype=np.float32
            )
            for fold_index, test_fold in enumerate(folds):
                validation_fold = folds[(fold_index + 1) % len(folds)]
                fold_seed = seed + fold_index * 100
                print(
                    f"[{mode}] seed {seed_index + 1}/{args.seeds} "
                    f"fold {fold_index + 1}/8 test={test_fold} "
                    f"val={validation_fold}",
                    flush=True,
                )
                probabilities, selected_epoch, val_score, details = _fit_graph_fold(
                    data, mode, test_fold, validation_fold, fold_seed,
                    args, device,
                )
                test_indices = np.flatnonzero(data.fold_ids == test_fold)
                oof_probabilities[test_indices] = probabilities
                fold_predictions = probabilities.argmax(axis=1)
                fold_metric = _metrics(data.labels[test_indices], fold_predictions)
                fold_metric.update({
                    "seed": seed,
                    "fold_seed": fold_seed,
                    "fold": test_fold,
                    "selected_epoch": selected_epoch,
                    "best_validation_macro_f1": val_score,
                })
                all_fold_seed_metrics[mode].append(fold_metric)
                details.update(fold_metric)
                all_fold_details[mode].append(details)
                print(
                    f"[{mode}] seed={seed} test={test_fold} "
                    f"selected_epoch={selected_epoch} "
                    f"test_macro_f1={fold_metric['macro_f1']:.4f} "
                    f"fold_wall={details['fold_wall_seconds']:.1f}s"
                    + (
                        " COLLAPSE"
                        if len(np.unique(fold_predictions)) == 1
                        else ""
                    ),
                    flush=True,
                )

            if not np.isfinite(oof_probabilities).all():
                raise RuntimeError(f"OOF predictions incomplete for {mode}, seed={seed}")
            predictions_by_config_seed[(mode, seed)] = oof_probabilities
            seed_metrics = _metrics(data.labels, oof_probabilities.argmax(axis=1))
            print(
                f"[{mode}] seed {seed}: OOF macro-F1={seed_metrics['macro_f1']:.4f}, "
                f"balanced accuracy={seed_metrics['balanced_accuracy']:.4f}, "
                f"kappa={seed_metrics['cohen_kappa']:.4f}",
                flush=True,
            )
            mcnemar_results[f"{mode}|seed={seed}"] = _mcnemar(
                data.labels, oof_probabilities.argmax(axis=1), hgb_predictions
            )

    summary = {
        "experiment": "GraphGAR small-data source-video-held-out ablations",
        "class_order": list(CLASS_NAMES),
        "dataset": {
            "manifest": str(args.manifest.resolve()),
            "primary_clip_count": len(data.labels),
            "fold_count": len(folds),
            "fold_ids": folds,
            "raw_frame_count_distribution": {
                str(key): value for key, value in distribution.items()
            },
            "model_frames": TARGET_FRAMES,
            "resampling": "nearest original frame indices evenly spaced over both clip endpoints",
            "node_features": ["court_x_normalized", "court_y_normalized",
                              "vx_per_frame", "vy_per_frame", "speed_per_frame"],
            "kinematic_channels": int(data.kinematics.shape[-1]),
            "kinematic_feature_variant": args.feature_variant,
            "kinematic_source": (
                "first 14 channels from build_model_sequence; final four computed "
                "from recover_identity output before interpolate_gaps"
                if args.feature_variant == "no_gap_fill_motion"
                else (
                    "first 14 channels from build_model_sequence only"
                    if args.feature_variant == "kinematic_14"
                    else "fyp.features.build_model_sequence (perm_invariant_v2)"
                )
            ),
            "player_order": (
                "Per frame, observed players are sorted by normalized x ascending, "
                "then y ascending; missing slots follow. Velocities are computed "
                "after identity recovery and reordered with the same frame's detections."
            ),
        },
        "protocol": {
            "outer": "eight-fold leave-one-source-video-out",
            "inner_validation": (
                "next sorted source-video fold; excluded from test and inner training; "
                "early stopping selects epoch by validation macro-F1"
            ),
            "refit": (
                "reinitialize and refit on all seven non-test folds for selected epochs"
            ),
            "normalization": (
                "mean/std fit independently on each training split only; "
                "motion_masked zeros the final four channels after normalization"
            ),
            "kinematic_feature_variant": args.feature_variant,
            "seeds_per_config": args.seeds,
            "seed_values": seeds,
            "fold_seed_schedule": "base_seed + 100 * sorted_test_fold_index",
            "randomness": (
                "model initialization is reseeded per fold and recorded as a "
                "state hash; DataLoader shuffling has a separately seeded "
                "generator; augmentation and dropout use the global Torch RNG"
            ),
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "class_weighting": "inverse frequency from training fold counts, mean normalized",
            "label_smoothing": args.label_smoothing,
            "augmentation": (
                "graph modes only: train-only 15% random ball-node drop per frame "
                "and Gaussian node-feature jitter (std 0.01); not applicable to "
                "k_only because it does not consume node inputs"
            ),
        },
        "parameter_count_semantics": (
            "total_instantiated_parameter_count includes every registered module; "
            "active_parameter_count includes parameters with gradients in the final "
            "refit batch, excluding bypassed or unused modules"
        ),
        "limitations": [
            "Labels come from one annotator; no inter-annotator Cohen's kappa is available.",
            (
                "The im_no_ball ablation zeros only the ball node. Existing K includes "
                "ball_present, ball_x, ball_y, and ball_to_centroid, so this is not a "
                "complete removal of ball information."
            ),
            (
                "The 130 missing videoplayback (4) source videos do not affect this "
                "position-CSV experiment; they would block video-based validation or "
                "fresh video inference for those clips."
            ),
            (
                "Clip-level paired significance tests are descriptive because clips "
                "are clustered within eight source videos."
            ),
        ],
        "experiment_config": {
            "configs": list(configs),
            "feature_variant": args.feature_variant,
            "kinematic_channels": int(data.kinematics.shape[-1]),
            "seeds": seeds,
            "seed_start": args.seed,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "k_only_hidden_width": (
                args.k_only_width if "k_only" in configs else None
            ),
            "label_smoothing": args.label_smoothing,
            "threads": args.threads,
            "device": str(device),
            "tag": args.tag,
            "output_dir": str(args.output_dir.resolve()),
            "manifest_sha256": _sha256_file(args.manifest),
            "feature_source_sha256": _source_hashes(),
            "runtime": _runtime_versions(),
        },
        "hgb_reference": {
            **hgb_summary,
            "elapsed_seconds": time.perf_counter() - hgb_start,
        },
        "configurations": {},
        "paired_mcnemar_vs_hgb": mcnemar_results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    metric_keys = (
        "accuracy", "macro_f1", "balanced_accuracy", "cohen_kappa"
    )
    for mode in configs:
        seed_oof = []
        for (config, seed), probabilities in sorted(predictions_by_config_seed.items()):
            if config == mode:
                seed_oof.append({
                    "seed": seed,
                    **_metrics(data.labels, probabilities.argmax(axis=1)),
                })
        summary["configurations"][mode] = {
            "mean_std_across_seed_fold_pairs": _mean_std(
                all_fold_seed_metrics[mode], metric_keys
            ),
            "mean_std_across_seed_pooled_oof": _mean_std(seed_oof, metric_keys),
            "seed_pooled_oof_metrics": seed_oof,
            "fold_seed_metrics": all_fold_details[mode],
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_predictions(
        output_paths["predictions"], data, hgb_predictions,
        predictions_by_config_seed,
    )
    _write_hgb_predictions(
        output_paths["hgb_predictions"], data, hgb_predictions,
        hgb_probabilities,
    )
    with output_paths["results"].open("x", encoding="utf-8") as output:
        output.write(json.dumps(summary, indent=2) + "\n")
    print(f"Saved results: {output_paths['results']}")
    print(f"Saved graph OOF predictions: {output_paths['predictions']}")
    print(f"Saved HGB OOF predictions: {output_paths['hgb_predictions']}")
    for mode in configs:
        result = summary["configurations"][mode]["mean_std_across_seed_pooled_oof"]
        print(
            f"{mode}: macro-F1={result['macro_f1']['mean']:.4f}"
            f"±{result['macro_f1']['std']:.4f}, "
            f"balanced_acc={result['balanced_accuracy']['mean']:.4f}"
            f"±{result['balanced_accuracy']['std']:.4f}, "
            f"kappa={result['cohen_kappa']['mean']:.4f}"
            f"±{result['cohen_kappa']['std']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
