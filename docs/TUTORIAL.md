# Tutorial: from CT scans to trained and compared models

This tutorial goes through the SP pipeline step by step. Part A runs every command on
synthetic data, so you can try the whole workflow on a laptop in about 15 minutes. Part B
explains how to run the same commands on your own CT scans, and Part C covers options
and troubleshooting.

All commands are run from the repository root in the main environment
(`conda activate sp`), except PyRadiomics extraction, which uses the `sp-radiomics`
environment. Every command prints its options with `--help`.

```
CT + tumour mask ──► sp.extract_features ──► sp.build_graphs ──► sp.train ──► sp.compare
   (NIfTI)            TAP-CT + UPA3D           voxel graphs        SP           sp.predict
       │                                                           Baseline     sp.refit
       └─────────────► sp.extract_radiomics ─────────────────────► Radiomics
```

---

## Part A — the workflow on synthetic data

### A1. Make the data

```bash
python demo/make_synthetic_data.py --out tutorial_data
```

This writes 160 synthetic tumours in the format that feature extraction produces
(`tutorial_data/feature_visualization/<case_id>/upsampled_feature_map.npy` and
`mask_roi.npy`), a cohort table and a stand-in radiomics table. In label-1 tumours a
group of shifted voxels forms one contiguous region; in label-0 tumours the same number of
shifted voxels is scattered. Feature extraction itself (step B2) needs real CT scans and a
GPU, so the synthetic data start after it.

The cohort table `tutorial_data/cohort.csv` holds both kinds of target:

```
case_id,patient_id,label,time,event
case0000,patient0000,1,7.75,1
case0001,patient0001,0,34.3,0
...
```

### A2. Build the tumour graphs

```bash
python -m sp.build_graphs --feature-dir tutorial_data/feature_visualization --output-dir tutorial_data/graphs
```

Each tumour becomes `tutorial_data/graphs/<case_id>.pt`: one node per tumour voxel (node
features = the voxel's feature vector), edges between neighbouring voxels, and edge
features [cosine similarity, normalised distance]. You can inspect one:

```python
import torch
g = torch.load('tutorial_data/graphs/case0000.pt', weights_only=False)
print(g['x'].shape, g['edge_index'].shape, g['edge_attr'].shape)   # (N, 32) (2, E) (E, 2)
```

### A3. Train the three models (classification)

```bash
python -m sp.train --task classification \
    --cohort tutorial_data/cohort.csv \
    --graph-dir tutorial_data/graphs \
    --radiomics-file tutorial_data/radiomics_stats.csv \
    --results-dir tutorial_results/classification \
    --n-trials 10 --max-epochs 25 --min-epochs 5 --cache-graphs --device cpu \
    --search-space demo/search_space_demo.json
```

`--min-epochs 5` stops the synthetic validation set, which is easy to separate, from ending
training after one epoch; `--cache-graphs` keeps the small synthetic graphs in memory; and
`demo/search_space_demo.json` limits SP to at most 64 hidden units and 3 layers so that
the search runs on a CPU in minutes (see B6 for search spaces).

What happens:

1. The cohort is split by patient: 70% training and 30% test, stratified by label; 20% of
   the training patients are held out for validation. The split is written to
   `tutorial_results/classification/split.csv`.
2. For each model (SP, Baseline, Radiomics), Optuna runs 10 trials. Each trial trains on
   the fit split (training minus validation) and is scored by validation ROC-AUC.
3. The best configuration is refitted on the whole training split and predicts the test
   split. Test cases are not used before this point.

The run prints the split, then the result of each model, for example:

```
[sp] best validation roc_auc 1.0000 (trial 3)
[sp] train      roc_auc 1.000 (95% CI 1.000-1.000, n=112)
[sp] test       roc_auc 0.98 (95% CI 0.94-1.00, n=48)
```

The SP search takes a few minutes on a CPU; Baseline and Radiomics take seconds.

### A4. Look at the outputs

```
tutorial_results/classification/
├── split.csv                    # partition of every case
├── summary.csv                  # one row per model: validation and test scores with 95% CIs
├── sp/
│   ├── study.db                 # Optuna study (resumable)
│   ├── best_params.json         # chosen configuration, scores, metrics of every partition
│   ├── model.pt                 # the refitted SP model
│   └── predictions/
│       ├── train_predictions.csv
│       └── test_predictions.csv # case_id, true_label, pred_label, prob_<class>...
├── baseline/ ...                # model.joblib instead of model.pt
└── radiomics/ ...
```

Running the same command again with a larger `--n-trials` continues the stored studies
instead of starting again.

### A5. Compare SP with Baseline

```bash
python -m sp.compare tutorial_results/classification/sp/predictions/test_predictions.csv \
                     tutorial_results/classification/baseline/predictions/test_predictions.csv \
                     --names SP Baseline
```

```
ROC-AUC on 48 shared cases
  SP         0.98   (95% CI ...)
  Baseline   0.55   (95% CI ...)
  SP - Baseline: +0.43  (95% CI ...); paired permutation P = 0.0002
```

The bootstrap resamples the same patients for both models (1,000 replicates). The
permutation test swaps the two models' predictions within random halves of the patients
(5,000 permutations).

### A6. Survival

The same commands train Cox models when `--task survival` is given and the cohort has
`time` and `event` columns:

```bash
python -m sp.train --task survival \
    --cohort tutorial_data/cohort.csv --graph-dir tutorial_data/graphs \
    --radiomics-file tutorial_data/radiomics_stats.csv \
    --results-dir tutorial_results/survival --n-trials 10 --max-epochs 25 --min-epochs 5 --cache-graphs --device cpu \
    --search-space demo/search_space_demo.json
python -m sp.compare tutorial_results/survival/sp/predictions/test_predictions.csv \
                     tutorial_results/survival/baseline/predictions/test_predictions.csv --names SP Baseline
```

Survival predictions have the columns `case_id, time, event, risk`. A higher risk means a
worse expected outcome, and models are scored by Harrell's C-index.

### A7. Apply a model to new cases

```bash
python -m sp.predict --model-dir tutorial_results/classification/sp \
    --graph-dir tutorial_data/graphs --out tutorial_results/new_case_predictions.csv
```

With `--cohort` the predictions are restricted to the listed cases and, if the table has
the target columns, scored.

---

## Part B — your own data

### B1. Inputs

For every tumour you need a CT volume and a binary tumour mask, as NIfTI files with the
same name in two folders:

```
images/<case_id>.nii.gz      CT in Hounsfield units
masks/<case_id>.nii.gz       mask > 0 inside the tumour, same geometry as the CT
```

One case is one tumour. For several tumours of one patient, use one case per tumour
(for example `P001_a`, `P001_b`) and the same `patient_id`. Splits then keep the patient's
tumours together.

If your masks hold several labels (organ, vessels, tumour) or several lesions, convert
them first:

```bash
python -m sp.prepare_masks --mask-root masks_raw --out-root masks --label 5 --largest-component
```

### B2. Extract the voxel features (GPU)

```bash
python -m sp.extract_features --image-root images --mask-root masks --output-dir work/features \
    --target-spacing 1 1 1 --device cuda:0
```

- `--target-spacing X Y Z` (mm) is the resampling grid. The paper used 1 × 1 × 1 mm, and
  1 × 1 × 5 mm for two cohorts acquired with 5 mm slices. Use the same spacing for graph
  construction (`--spacing`) and for PyRadiomics.
- The first run downloads the TAP-CT weights (revision pinned by `--revision`).
- `--upa3d-device cpu` moves the UPA3D step to the CPU if GPU memory is short.
- `--figures` also saves PCA-RGB images of the features for visual checks.
- Finished cases are skipped, so an interrupted run resumes when started again. Two
  processes can share a cohort with `--reverse` on one of them.
- The upsampled map covers a box around the tumour and needs about 3 kB per voxel (768
  float32 channels), which is several GB for a large tumour: plan disk space accordingly.

### B3. Build the graphs

```bash
python -m sp.build_graphs --feature-dir work/features --output-dir work/graphs --spacing 1 1 1
```

After this step the feature folder is only needed again to rebuild graphs.

### B4. PyRadiomics features (optional, for the Radiomics comparator)

```bash
conda activate sp-radiomics
python -m sp.extract_radiomics --image-root images --mask-root masks --out work/radiomics.csv \
    --spacing 1 1 1 --workers 16
conda activate sp
```

Settings: B-spline resampling to `--spacing`, bin width 25 HU, first-order, shape and
texture features on the original, wavelet and Laplacian-of-Gaussian (σ = 2 and 4 mm)
images (1,037 features).

### B5. The cohort table

A CSV with one row per case:

| Column | Needed for | Meaning |
|---|---|---|
| `case_id` | always | the file name without `.nii.gz` |
| `patient_id` | optional | groups cases of one patient (default: `case_id`) |
| `label` | classification | class as an integer 0..K-1 or a name; `--class-names` sets the order of names |
| `time`, `event` | survival | follow-up time (any unit) and 1 = event, 0 = censored |
| `split` | optional | `train`, `val` or `test` fixes a case's partition; any other value (for example `external_centreB`) marks an independent cohort that is only scored |

Other column names can be given with `--label-column`, `--time-column`,
`--event-column`, `--patient-column` and `--split-column`, so one table can hold several
tasks. Cases with a missing label, or without a positive time, are left out of that task.

Without a `split` column the patient-level 7:3 / 8:2 split described in Part A is drawn
(`--test-size`, `--val-size` and `--seed` change it). Typical designs:

- **one cohort**: no `split` column;
- **development cohort + external test cohort(s)**: `split = train` for the development
  cohort (the test split is then drawn from it), and a cohort name for each external
  cohort; or `split = test` for one cohort that should be the test set;
- **fixed folds from a challenge or earlier study**: `train`, `val` and `test` by hand.

### B6. Train

```bash
python -m sp.train --task classification --cohort cohort.csv --graph-dir work/graphs \
    --radiomics-file work/radiomics.csv --results-dir results/my_task --n-trials 200
```

The paper ran several hundred to 1,000 trials per model. Useful options:

| Option | Use |
|---|---|
| `--models sp` | train only some of the models (default: all whose inputs are given) |
| `--max-nodes 15000` | larger tumour graphs are subsampled to this many voxels, always the same ones for a case; lower it if GPU memory runs out |
| `--max-epochs`, `--patience` | SP training length and early stopping (defaults 60/8; survival 120/15) |
| `--min-epochs 10` | no early stop before epoch 10; helps when the validation set is small and an untrained model can score well by chance |
| `--balanced-sampler` | class-balanced batches for rare classes |
| `--search-space ranges.json` | other search ranges (see below) |
| `--cache-graphs` | keep subsampled graphs in memory between epochs (faster; needs RAM) |
| `--gpu-memory-fraction 0.3` | cap the process's share of a shared GPU |

**Search ranges.** The defaults are in `sp/search.py`. A JSON file overrides any of them,
model by model:

```json
{
  "sp": {"hidden_dim": [64, 128, 256], "batch_size": [8, 16], "loss": ["ce", "focal"]},
  "radiomics": {"corr_threshold": {"low": 0.85, "high": 0.95}}
}
```

A list is a categorical choice, `{"low", "high"}` a float range (`"log": true` for a
log scale, `"type": "int"` for integers) and a single value is fixed. SP also accepts
`gnn_type` (`gine`, the SP default, or `gin`, `sage`, `gcn`, `gat`, `transformer` for
ablations), `max_nodes`, `focal_gamma` and `attn_heads`.

**Parallel search.** Several processes can work on one study: start them with the same
arguments, `--search-only` and different `--sampler-seed` values; when they are done, run
the command once more without `--search-only` (and with the same `--n-trials`) to refit
and write the outputs.

### B7. Refits of the top configurations (optional)

```bash
python -m sp.refit --task classification --cohort cohort.csv --graph-dir work/graphs \
    --results-dir results/my_task --model sp --top-k 10 --seeds 3
```

This refits the 10 best configurations, 3 seeds each, and writes all 30 test scores
to `results/my_task/sp/refits/draws.csv` with their median and range. With small cohorts
the spread between draws can be large, and the median is a more stable summary than a
single refit. `--keep best-test` replaces the model with the draw that scored best on the
test set. This rule was used for several tasks in the paper; because it selects on the test
set, the resulting test score is optimistic and must be reported as such, or confirmed on
an independent cohort.

### B8. Compare and predict

```bash
python -m sp.compare results/my_task/sp/predictions/test_predictions.csv \
                     results/my_task/radiomics/predictions/test_predictions.csv --names SP Radiomics
python -m sp.predict --model-dir results/my_task/sp --graph-dir new_cohort/graphs --out new_cohort/sp.csv
```

External cohorts given in the `split` column are predicted by `sp.train` already
(`predictions/<cohort name>_predictions.csv`). For a cohort that arrives later, run
steps B2–B3 with the same settings and then `sp.predict`. The Radiomics model needs
`--radiomics-file` instead of `--graph-dir`.

---

## Part C — notes

**Compute.** Feature extraction processes one tumour at a time on the GPU. Graph size
grows with tumour volume: a large tumour can have several hundred thousand voxels and
millions of edges, so `--max-nodes` and the batch size control SP's GPU memory. Baseline
and Radiomics run on the CPU in seconds to minutes.

**Reproducibility.** The split, the model initialisation, the batch order and the
sampler are seeded (`--seed`, default 42). Results on GPU can still differ slightly between
runs, because some graph operations are not deterministic on CUDA.

**Small cohorts.** With few validation cases or events, validation scores are noisy and
the search can overfit them. Report the median over refits (`sp.refit`), use
`--min-epochs`, and prefer an external test cohort where one exists.

**What the paper's code did differently.** The paper's experiments ran on
dataset-specific copies of these scripts. Search ranges, batch sizes and graph size caps
varied between datasets, and the survival searches of some datasets used larger
batches and other caps. The models, features, graphs, split proportions and search
procedure are those implemented here.
