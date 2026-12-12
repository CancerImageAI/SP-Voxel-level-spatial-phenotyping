#!/usr/bin/env python3
"""Synthetic tumours for the SP demo and tutorial.

Writes, under --out:
    feature_visualization/<case_id>/upsampled_feature_map.npy   (D, H, W, C) float32
    feature_visualization/<case_id>/mask_roi.npy                (D, H, W)    uint8
        the two files sp.extract_features writes and sp.build_graphs reads;
    cohort.csv           case_id, patient_id, label, time, event
    radiomics_stats.csv  case_id + 33 per-tumour summary statistics, a stand-in for a
                         PyRadiomics table (PyRadiomics needs real CT images)

Only the spatial arrangement of the voxels carries the signal. Every tumour is an
ellipsoid of voxels with Gaussian noise features, and in every tumour the same fraction
of voxels (HABITAT_FRACTION) is shifted along one fixed feature direction:
    label 1: the shifted voxels form one contiguous sub-region (a spatial 'habitat');
    label 0: the shifted voxels are scattered at random through the tumour.
The mean feature vector is the same in both classes, so a model of mean-pooled features
should sit near chance, while a graph model that uses voxel neighbourhoods can separate
them. Survival times are exponential with a hazard 3 times higher for label 1, with
uniform censoring. This is a functional test of the code, not evidence about real CT.
"""
import argparse
import os

import numpy as np
import pandas as pd

HABITAT_FRACTION = 0.18
SHIFT = 2.0
HAZARD_RATIO = 3.0


def make_case(rng, label, channels, direction, size=16):
    radii = rng.uniform(4.5, 7.0, size=3)
    centre = (size - 1) / 2 + rng.uniform(-0.5, 0.5, size=3)
    zz, yy, xx = np.mgrid[:size, :size, :size]
    mask = (((zz - centre[0]) / radii[0]) ** 2 + ((yy - centre[1]) / radii[1]) ** 2
            + ((xx - centre[2]) / radii[2]) ** 2 <= 1.0).astype(np.uint8)
    coords = np.argwhere(mask > 0)
    n = len(coords)
    k = int(round(HABITAT_FRACTION * n))
    if label == 1:            # one contiguous sub-region around a random tumour voxel
        seed_voxel = coords[rng.integers(n)]
        chosen = np.argsort(((coords - seed_voxel) ** 2).sum(axis=1), kind='stable')[:k]
    else:                     # the same number of voxels, scattered
        chosen = rng.choice(n, size=k, replace=False)
    features = rng.standard_normal((size, size, size, channels)).astype(np.float32)
    z, y, x = coords[chosen].T
    features[z, y, x] += SHIFT * direction
    features[mask == 0] = 0.0
    return features, mask


def summary_statistics(features, mask, n_channels=8):
    voxels = features[mask > 0][:, :n_channels]
    row = {'n_voxels': float(len(voxels))}
    for c in range(n_channels):
        v = voxels[:, c]
        row.update({f'ch{c}_mean': float(v.mean()), f'ch{c}_std': float(v.std()),
                    f'ch{c}_p10': float(np.percentile(v, 10)), f'ch{c}_p90': float(np.percentile(v, 90))})
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--n-cases', type=int, default=160)
    ap.add_argument('--channels', type=int, default=32,
                    help='feature channels per voxel (TAP-CT gives 768; fewer keeps the demo small)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    direction = rng.standard_normal(args.channels).astype(np.float32)
    direction /= np.linalg.norm(direction)
    labels = rng.permutation(np.arange(args.n_cases) % 2)
    feature_root = os.path.join(args.out, 'feature_visualization')
    rows, stats = [], []
    for i, label in enumerate(labels):
        case_id = f'case{i:04d}'
        features, mask = make_case(rng, int(label), args.channels, direction)
        case_dir = os.path.join(feature_root, case_id)
        os.makedirs(case_dir, exist_ok=True)
        np.save(os.path.join(case_dir, 'upsampled_feature_map.npy'), features)
        np.save(os.path.join(case_dir, 'mask_roi.npy'), mask)
        hazard = 0.05 * (HAZARD_RATIO if label == 1 else 1.0)
        event_time = rng.exponential(1.0 / hazard)
        censor_time = rng.uniform(5.0, 60.0)
        rows.append({'case_id': case_id, 'patient_id': f'patient{i:04d}', 'label': int(label),
                     'time': max(0.01, round(float(min(event_time, censor_time)), 2)),
                     'event': int(event_time <= censor_time)})
        stats.append({'case_id': case_id, **summary_statistics(features, mask)})
    cohort = pd.DataFrame(rows)
    cohort.to_csv(os.path.join(args.out, 'cohort.csv'), index=False)
    pd.DataFrame(stats).to_csv(os.path.join(args.out, 'radiomics_stats.csv'), index=False)
    print(f'{len(cohort)} synthetic tumours ({int(cohort.label.sum())} with a contiguous habitat; '
          f'{int(cohort.event.sum())} events), {args.channels} channels -> {args.out}')


if __name__ == '__main__':
    main()
