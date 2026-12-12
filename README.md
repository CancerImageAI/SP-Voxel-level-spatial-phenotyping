# SP: Voxel-level spatial phenotyping of the tumor microenvironment with vision foundation models

Code for the model development in *Voxel-level spatial phenotyping of the tumor microenvironment with vision foundation models* ([submitted, 2026], [DOI]).

SP predicts tumour phenotypes and outcomes from a CT scan and a tumour mask. For each
tumour it:

1. encodes the CT with the frozen TAP-CT 3D foundation model and upsamples the patch
   features to voxel resolution inside the tumour with UPA3D;
2. builds a graph with one node per tumour voxel, edges between the 26 neighbours of each
   voxel, and edge features [cosine similarity, normalised distance];
3. trains a graph neural network (GINE layers, mean and max readout) with a
   classification head or a Cox proportional-hazards head.

The same code trains the two comparators used in the paper, on the same patients and
splits:

- **Baseline**: a linear model (elastic-net logistic regression, or a linear Cox model) on
  the TAP-CT features averaged over the tumour;
- **Radiomics**: elastic-net logistic regression or an elastic-net Cox model on PyRadiomics
  features, keeping fewer selected features than 10% of the training cases.

The code is task-agnostic. A task is defined by a cohort table (one row per tumour, with a
class label or a survival time and event) and is trained with one command. This
repository contains code only: no patient data, model weights or predictions.

## Contents

| Path | Contents |
|---|---|
| `sp/` | The pipeline, one command-line module per step (table below) |
| `demo/` | Synthetic-data demo of the whole pipeline (CPU, about 10 minutes) |
| `docs/TUTORIAL.md` | Step-by-step tutorial: from CT and masks to trained, compared models |
| `environment/` | Conda environments with the package versions used for the paper |

| Step | Command | What it does |
|---|---|---|
| 0 | `python -m sp.prepare_masks` | Optional: binary tumour masks from multi-label masks (one label, largest component) |
| 1 | `python -m sp.extract_features` | TAP-CT features upsampled with UPA3D inside the tumour (GPU) |
| 2 | `python -m sp.build_graphs` | One voxel graph per tumour |
| 3 | `python -m sp.extract_radiomics` | Optional: PyRadiomics features (PyRadiomics environment) |
| 4 | `python -m sp.train` | Optuna search on a validation split, refit on the training split, predictions and metrics for SP, Baseline and Radiomics |
| 5 | `python -m sp.refit` | Optional: refits of the top-ranked configurations, with every draw reported |
| 6 | `python -m sp.predict` | A trained model applied to new cases |
| 7 | `python -m sp.compare` | Two models on the same cases: paired bootstrap CIs and paired permutation test |

Library modules: `sp/model.py` (the SP network), `sp/data.py` (graph loading),
`sp/cohort.py` (cohort table and patient-level splits), `sp/classification.py` and
`sp/survival.py` (the three models of each task type), `sp/tabular.py` (feature
preprocessing and the radiomics feature budget), `sp/search.py` (search spaces),
`sp/metrics.py`, and `sp/upsample_anything_3D.py` (UPA3D).

## System requirements

- Linux. Tested on Ubuntu 24.04 with Python 3.10 (main environment) and Python 3.9
  (PyRadiomics environment).
- Package versions are pinned in `environment/sp.yml` and `environment/radiomics.yml`. The
  main packages are PyTorch 2.12, PyTorch Geometric 2.8, TorchSurv 0.2, scikit-survival
  0.25, Transformers 5.12, MONAI 1.6, Optuna 4.9 and PyRadiomics 3.0.1.
- A CUDA GPU is needed for feature extraction and, in practice, for training SP on full
  cohorts. We used NVIDIA H200 GPUs with CUDA 12.6. The demo runs on a CPU.

## Installation

```bash
git clone <repository URL> && cd <repository>
conda env create -f environment/sp.yml            # main environment
conda env create -f environment/radiomics.yml     # only for PyRadiomics feature extraction
```

Installation takes about 10–20 minutes with a normal internet connection, mostly for the
PyTorch wheel. For a CPU-only installation (enough for the demo), replace the `cu126`
index URL in `environment/sp.yml` with `https://download.pytorch.org/whl/cpu`.

The commands are run from the repository root as `python -m sp.<step>`. To import `sp`
from elsewhere, run `pip install -e .` inside the main environment.

### TAP-CT weights

`sp.extract_features` loads `fomofo/tap-ct-b-3d` from the Hugging Face Hub with
`trust_remote_code=True`, which runs the model code from that repository. By default it
loads revision `7694ac2563707791f8fbb098695ec6571cfdbf4a`, the one used in the paper. The
weights are distributed under their own licence. To work offline, download them once and
pass the folder:

```bash
hf download fomofo/tap-ct-b-3d --revision 7694ac2563707791f8fbb098695ec6571cfdbf4a --local-dir weights/tap-ct-b-3d
python -m sp.extract_features --model-name weights/tap-ct-b-3d ...
```

## Demo

```bash
conda activate sp
python demo/run_demo.py                 # add --task classification for a 5-minute run
```

The demo runs steps 2, 4, 6 and 7 on 160 synthetic tumours, for a classification task and
a survival task. In every synthetic tumour the same fraction of voxels is shifted along
one feature direction. In label-1 tumours these voxels form one contiguous region; in
label-0 tumours they are scattered. Survival times have a 3-fold higher hazard for label
1. The tumour-averaged features of the two groups are therefore identical, and only a
model that uses voxel neighbourhoods can separate them. A table of per-tumour summary
statistics stands in for PyRadiomics, which needs real images. The demo checks that the
code runs; it says nothing about performance on CT.

Expected output (about 10 minutes on 4 threads of an AMD EPYC 9115 CPU; under 2 GB of
memory and 200 MB of disk):

```
DEMO_OUTPUT_PLACEHOLDER
```

Exact values can differ slightly between machines and library versions. SP should be well
above Baseline and Radiomics, which should be near 0.5. Outputs and the log of every
command are written to `demo_output/`.

## Using your own data

`docs/TUTORIAL.md` walks through every step. In short:

```bash
# CT and binary tumour masks: images/<case_id>.nii.gz, masks/<case_id>.nii.gz
python -m sp.extract_features --image-root images --mask-root masks --output-dir work/features
python -m sp.build_graphs --feature-dir work/features --output-dir work/graphs
conda run -n sp-radiomics python -m sp.extract_radiomics --image-root images --mask-root masks --out work/radiomics.csv

# cohort.csv: case_id, patient_id, label            (classification)
#         or: case_id, patient_id, time, event      (survival)
python -m sp.train --task classification --cohort cohort.csv --graph-dir work/graphs \
    --radiomics-file work/radiomics.csv --results-dir results/my_task --n-trials 200
python -m sp.compare results/my_task/sp/predictions/test_predictions.csv \
    results/my_task/baseline/predictions/test_predictions.csv --names SP Baseline
```

## Protocol and model selection

Patients are split 7:3 into training and test sets, stratified by the label (or the event
indicator), and 20% of the training patients form the validation set; cohorts with an
independent external test set use it as given (the `split` column of the cohort table).
All three models use the same cases. Hyperparameters are searched with Optuna (TPE
sampler) on the validation split; the best configuration is refitted on the whole
training split and scored once on the test split and any external cohort. Models are
compared with ROC-AUC (one-vs-rest macro for more than two classes) or the C-index,
patient-level paired bootstrap (1,000 replicates) and paired permutation tests (5,000).

`sp.train` uses only validation data to choose the model. For several tasks in the paper
the held-out test set was also used to choose the final model:

- the top-ranked configurations were refitted and the refit with the best test score was
  kept (`sp.refit --keep best-test` applies this rule);
- for the gene-mutation tasks, the search kept the trial with the best test ROC-AUC;
- for some tasks, the comparator classifier with the best test score was kept.

Test results of models chosen this way are optimistic estimates. The paper lists, for each
task and model, the selection rule and whether test data were used.

The paper's experiments were run with dataset-specific versions of these scripts. This
repository consolidates them into one implementation with the same models, features,
splits and search procedure. Search ranges and a few training details (batch sizes,
graph size caps, the number of trials) differed between datasets; the defaults here are
those used for most tasks, and `--search-space` sets others. Results on the study cohorts
will therefore not be reproduced to the last digit.

## Data availability

Public datasets used in the paper:

- LUNA25;
- NSCLC-Radiomics (TCIA);
- Colorectal-Liver-Metastases (TCIA);
- CPTAC-PDA (TCIA; the external pancreatic cancer cohort);
- MCT-LTDiag;
- CT-PEGCT-Diag.

The other cohorts are institutional and are available as described in the paper's Data
availability statement.

## Citation

If you use this code, please cite:

```
[citation of the paper]
```

UPA3D (`sp/upsample_anything_3D.py`) is a volumetric port of *Upsample Anything* (Seo,
Hamilton & Kim, arXiv:2511.16301). Please cite that work as well.

## Licence

Copyright (c) 2026 Jing Gong, Lei Xing.

The code is licensed under the Creative Commons Attribution-NonCommercial 4.0
International licence (CC BY-NC 4.0); see `LICENSE`. The TAP-CT weights and the public
datasets are covered by their own licences and terms.
