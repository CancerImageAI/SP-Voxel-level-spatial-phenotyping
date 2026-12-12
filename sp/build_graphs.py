"""One graph per tumour from the UPA3D voxel features.

    python -m sp.build_graphs --feature-dir features --output-dir graphs

For each case folder written by sp.extract_features (upsampled_feature_map.npy and
mask_roi.npy):
  nodes       every voxel inside the tumour mask; node features x = the voxel's feature
              vector (N, C) and positions pos = (z, y, x) voxel indices (N, 3)
  edges       26-connectivity between tumour voxels (faces, edges and corners), both
              directions (2, E)
  edge_attr   [cosine similarity of the two feature vectors, normalised distance] (E, 2).
              The distance is the physical length of the voxel offset divided by the length
              of the voxel diagonal, so it lies in (0, 1]; with isotropic voxels it is
              |offset| / sqrt(3). Pass the extraction spacing with --spacing.

Each graph is saved as <output-dir>/<case_id>.pt, a plain dict that torch.load() reads
and torch_geometric.data.Data(**graph) accepts. Graphs are label-agnostic and are shared
by every task and by the Baseline (which averages the node features).
"""
import argparse
import os
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

OFFSETS = np.array([(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                    if (dz, dy, dx) != (0, 0, 0)], dtype=np.int16)          # (26, 3), z y x


def offset_distances(spacing_xyz=(1.0, 1.0, 1.0)):
    spacing_zyx = np.asarray(spacing_xyz, dtype=np.float64)[::-1]
    return (np.linalg.norm(OFFSETS * spacing_zyx, axis=1) / np.linalg.norm(spacing_zyx)).astype(np.float32)


def build_graph(feat_map, mask, case_id, spacing_xyz=(1.0, 1.0, 1.0)):
    """feat_map (D, H, W, C) float32 and mask (D, H, W) -> graph dict."""
    D, H, W, C = feat_map.shape
    assert mask.shape == (D, H, W), (mask.shape, feat_map.shape)
    coords = np.argwhere(mask > 0).astype(np.int32)            # (N, 3)
    N = len(coords)
    if N == 0:
        raise ValueError(f'[{case_id}] mask contains no foreground voxels')
    z, y, x = coords[:, 0], coords[:, 1], coords[:, 2]
    x_feat = np.ascontiguousarray(feat_map[z, y, x], dtype=np.float32)   # (N, C)
    node_idx = np.full((D, H, W), -1, dtype=np.int64)
    node_idx[z, y, x] = np.arange(N, dtype=np.int64)
    dists = offset_distances(spacing_xyz)

    src_parts, dst_parts, dist_parts = [], [], []
    for k, (dz, dy, dx) in enumerate(OFFSETS):
        nz, ny, nx = z + dz, y + dy, x + dx
        inside = (nz >= 0) & (nz < D) & (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
        nb = node_idx[nz[inside], ny[inside], nx[inside]]
        in_mask = nb >= 0
        src = np.where(inside)[0][in_mask]
        src_parts.append(src)
        dst_parts.append(nb[in_mask])
        dist_parts.append(np.full(len(src), dists[k], dtype=np.float32))
    src_t = torch.from_numpy(np.concatenate(src_parts).astype(np.int64))
    dst_t = torch.from_numpy(np.concatenate(dst_parts).astype(np.int64))
    x_t = torch.from_numpy(x_feat)
    cos = F.cosine_similarity(x_t[src_t], x_t[dst_t], dim=1)
    edge_attr = torch.stack([cos, torch.from_numpy(np.concatenate(dist_parts))], dim=1)
    return dict(x=x_t, edge_index=torch.stack([src_t, dst_t], dim=0), edge_attr=edge_attr,
                pos=torch.from_numpy(coords), case_id=case_id, mask_shape=tuple(mask.shape),
                spacing_xyz=tuple(float(s) for s in spacing_xyz))


def process_case(case_dir, case_id, output_dir, spacing_xyz):
    feat_path = os.path.join(case_dir, 'upsampled_feature_map.npy')
    mask_path = os.path.join(case_dir, 'mask_roi.npy')
    for p in (feat_path, mask_path):
        if not os.path.exists(p):
            print(f'  [{case_id}] SKIP — missing {os.path.basename(p)}')
            return False
    t0 = time.time()
    feat_map = np.load(feat_path)
    mask = np.load(mask_path)
    graph = build_graph(feat_map, mask, case_id, spacing_xyz)
    out_path = os.path.join(output_dir, f'{case_id}.pt')
    torch.save(graph, out_path + '.tmp')                # atomic: no truncated graph on a full disk
    os.replace(out_path + '.tmp', out_path)
    print(f'  [{case_id}]  nodes={graph["x"].shape[0]:>7d}  edges={graph["edge_index"].shape[1]:>9d}  '
          f'channels={feat_map.shape[-1]}  {time.time() - t0:.1f}s')
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--feature-dir', required=True, help='output folder of sp.extract_features')
    ap.add_argument('--output-dir', required=True, help='folder for the <case_id>.pt graphs')
    ap.add_argument('--spacing', nargs=3, type=float, default=[1.0, 1.0, 1.0], metavar=('X', 'Y', 'Z'),
                    help='voxel spacing (mm) used for feature extraction')
    ap.add_argument('--cases', nargs='*', default=None, help='only these case IDs')
    ap.add_argument('--overwrite', action='store_true', help='rebuild graphs that already exist')
    ap.add_argument('--min-free-gb', type=float, default=20.0)
    args = ap.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    case_ids = args.cases or sorted(d for d in os.listdir(args.feature_dir)
                                    if os.path.isdir(os.path.join(args.feature_dir, d)))
    print(f'Building {len(case_ids)} graphs -> {args.output_dir}')
    ok = skipped = failed = 0
    for case_id in case_ids:
        if shutil.disk_usage(args.output_dir).free < args.min_free_gb * 1024 ** 3:
            print(f'Stopping: less than {args.min_free_gb:g} GB free; {case_id} and later are left.')
            break
        if os.path.exists(os.path.join(args.output_dir, f'{case_id}.pt')) and not args.overwrite:
            skipped += 1
            continue
        try:
            if process_case(os.path.join(args.feature_dir, case_id), case_id, args.output_dir, args.spacing):
                ok += 1
            else:
                failed += 1
        except Exception as exc:
            print(f'  [{case_id}] ERROR: {exc}')
            failed += 1
    print(f'Done.  built={ok}  already-present={skipped}  failed={failed}')


if __name__ == '__main__':
    main()
