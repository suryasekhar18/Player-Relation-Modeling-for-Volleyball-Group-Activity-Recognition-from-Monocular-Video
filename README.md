# Player-Relation Modeling for Volleyball Group Activity Recognition from Monocular Video

This repository contains the paper source and the implementation used for the
reported relation-module experiments.

## Contents

- `main.tex` and `graphar_figs/`: the Overleaf-ready manuscript and its figures.
- `GRAPH_EXPERIMENT/`: graph-GAR data adapters, RM/K-only model code,
  training and manifest scripts, and focused tests.
- `fyp/`: the feature and classical-model helpers imported by the experiment
  code.

## Reproducibility

The training code expects the frozen feature CSVs under
`training_csv_v5_full/` and the matching source-fold manifest at
`GRAPH_EXPERIMENT/dataset_manifest.csv`. These inputs are not included. The
videos, labels, private annotation mappings, predictions, result files,
checkpoints, and generated tensor archives are also intentionally excluded.
Use only data that you are authorized to access and redistribute.

With the required local inputs in place, the primary architecture comparison
can be run with:

```powershell
python GRAPH_EXPERIMENT/train_graph_gar.py --configs k_only,rm_no_spatial,rm --seeds 5 --seed 42 --tag submission_relation_comparison_42-46_v1
```

The two RM feature variants can be run separately:

```powershell
python GRAPH_EXPERIMENT/train_graph_gar.py --configs rm --seeds 5 --seed 42 --feature-variant motion_masked --tag submission_k18_masked_42-46_v1
python GRAPH_EXPERIMENT/train_graph_gar.py --configs rm --seeds 5 --seed 42 --feature-variant no_gap_fill_motion --tag submission_k18_no_gap_42-46_v1
```

Focused tests:

```powershell
python -m pytest GRAPH_EXPERIMENT/test_graph_dataset.py GRAPH_EXPERIMENT/test_graph_gar.py -q
```

The code uses Python, NumPy, SciPy, PyTorch, scikit-learn, and pytest for the
tests. Results are descriptive across the eight filename-derived source
groups; these groups are not established as independent matches.

## Manuscript

The paper reports group-activity recognition, not verified tactical intent.
The approximate widened K-only runs are sensitivity checks, not
parameter-matched proof that relation processing causes the observed
difference. The manuscript also documents the single-annotator labels,
source-group limitations, and per-frame player-slot ordering limitation.

The feature data and public repository/archive identifier must be supplied
separately before the experiments can be independently rerun or the paper
considered fully reproducible.
