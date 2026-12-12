"""SP: graph models of tumour voxel features from a CT foundation model.

Pipeline (each step is a command-line module, run from the repository root):

    python -m sp.prepare_masks      optional: multi-label masks -> one binary tumour mask per case
    python -m sp.extract_features   TAP-CT + UPA3D voxel features inside the tumour (GPU)
    python -m sp.build_graphs       one graph per tumour: voxel nodes, 26-neighbour edges
    python -m sp.extract_radiomics  optional: PyRadiomics features (radiomics environment)
    python -m sp.train              Optuna search + refit for SP, Baseline and Radiomics
    python -m sp.refit              optional: refits of the top-ranked configurations
    python -m sp.predict            apply a trained model to new cases
    python -m sp.compare            paired bootstrap and permutation test of two models

This file stays free of heavy imports so that sp.extract_radiomics can run in the
separate PyRadiomics environment.
"""

__version__ = '1.0.0'
