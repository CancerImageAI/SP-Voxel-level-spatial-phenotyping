"""TAP-CT voxel features inside the tumour, upsampled to CT resolution with UPA3D.

    python -m sp.extract_features --image-root images --mask-root masks --output-dir features

Inputs: one CT volume and one binary tumour mask per case, as NIfTI files with the same
name in --image-root and --mask-root (<case_id>.nii.gz; mask > 0 is tumour).

For each case:
  1. CT and mask are reoriented to LPS and resampled to --target-spacing (CT linear,
     mask nearest neighbour).
  2. The volume is cropped around the tumour (bounding box +/- margin_d slices in depth,
     a 224 x 224 window centred on the tumour in plane).
  3. The frozen TAP-CT 3D backbone (Hugging Face fomofo/tap-ct-b-3d) runs with a
     Gaussian-weighted sliding window and gives a patch-level feature map.
  4. UPA3D, fitted per case with the CT as guide, upsamples the features to voxel
     resolution inside a tumour region of interest.
  5. <output-dir>/<case_id>/ receives upsampled_feature_map.npy (D, H, W, C) and
     mask_roi.npy (D, H, W), which sp.build_graphs reads, plus the patch-level map
     (lowres_feature_map.npy), the aligned mask (mask_hr.npy) and the CT crop.
With --figures, PCA-RGB views of the features are saved as PNG files as well.

The step is label-agnostic: it is run once per cohort and its outputs serve every task.
Finished cases are skipped, so re-running resumes an interrupted extraction.

The backbone is loaded with trust_remote_code=True, which runs model code from the Hugging
Face repository. --revision pins the commit used in the paper; pass a local folder as
--model-name to use downloaded weights.
"""
import argparse
import os
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import SimpleITK as sitk  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from monai.inferers import SlidingWindowInferer  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from transformers import AutoImageProcessor, AutoModel  # noqa: E402

from .upsample_anything_3D import UPA3D  # noqa: E402

TAP_CT = 'fomofo/tap-ct-b-3d'
TAP_CT_REVISION = '7694ac2563707791f8fbb098695ec6571cfdbf4a'


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--image-root', required=True, help='folder of CT volumes (<case_id>.nii.gz)')
    parser.add_argument('--mask-root', required=True,
                        help='folder of binary tumour masks with the same file names')
    parser.add_argument('--output-dir', required=True, help='one sub-folder per case is written here')
    parser.add_argument('--model-name', default=TAP_CT, help='Hugging Face model id or local folder')
    parser.add_argument('--revision', default=TAP_CT_REVISION,
                        help='Hugging Face commit of the model (ignored for a local folder)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='device for the backbone')
    parser.add_argument('--upa3d-device', default=None, metavar='DEVICE',
                        help='device for UPA3D (default: --device)')
    parser.add_argument('--target-spacing', nargs=3, type=float, default=[1.0, 1.0, 1.0],
                        metavar=('X', 'Y', 'Z'),
                        help='voxel spacing in mm after resampling. The paper used 1 x 1 x 1 mm, '
                             'and 1 x 1 x 5 mm for two cohorts acquired with 5 mm slices')
    parser.add_argument('--margin-d', type=int, default=12, help='slices kept above and below the tumour')
    parser.add_argument('--margin-h', type=int, default=112, help='in-plane half-height of the crop (voxels)')
    parser.add_argument('--margin-w', type=int, default=112, help='in-plane half-width of the crop (voxels)')
    parser.add_argument('--roi-size', nargs=3, type=int, default=[12, 224, 224], metavar=('D', 'H', 'W'),
                        help='sliding-window size of the backbone')
    parser.add_argument('--overlap', type=float, default=0.75, help='sliding-window overlap')
    parser.add_argument('--upa3d-fit-steps', type=int, default=50, help='gradient steps of the per-case UPA3D fit')
    parser.add_argument('--upa3d-radius', type=int, default=2)
    parser.add_argument('--upa3d-z-chunk', type=int, default=2, help='depth chunk size of UPA3D inference')
    parser.add_argument('--figures', action='store_true', help='also save PCA-RGB figures of the features')
    parser.add_argument('--n-axial-slices', type=int, default=5)
    parser.add_argument('--dpi', type=int, default=150)
    parser.add_argument('--recompute', action='store_true', help='re-extract cases that are already done')
    parser.add_argument('--reverse', action='store_true',
                        help='process the cases in reverse order (a second process can start from the end)')
    parser.add_argument('--cases', nargs='*', default=None, help='only these case IDs')
    parser.add_argument('--min-free-gb', type=float, default=20.0,
                        help='stop before the disk holding --output-dir has less free space than this')
    return parser.parse_args(argv)


# ── Image / mask preprocessing ───────────────────────────────────────────────

def case_id_from_filename(filename):
    basename = os.path.basename(filename)
    return basename[:-7] if basename.endswith('.nii.gz') else os.path.splitext(basename)[0]


def resample_to_spacing(image_sitk, new_spacing, interpolator, default_value=-1024):
    original_spacing = image_sitk.GetSpacing()
    original_size    = image_sitk.GetSize()
    new_size = [
        int(round(osz * ospc / nspc))
        for osz, ospc, nspc in zip(original_size, original_spacing, new_spacing)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image_sitk.GetDirection())
    resampler.SetOutputOrigin(image_sitk.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(default_value)
    resampler.SetInterpolator(interpolator)
    return resampler.Execute(image_sitk)


def load_image_and_mask(image_path, mask_path, target_spacing):
    """Resample image to target spacing; resample mask onto the same grid."""
    image_sitk = sitk.ReadImage(image_path)
    image_sitk = sitk.DICOMOrient(image_sitk, 'LPS')
    image_sitk = resample_to_spacing(image_sitk, target_spacing, sitk.sitkLinear)
    image_np   = sitk.GetArrayFromImage(image_sitk).astype(np.float32)

    mask_sitk  = sitk.ReadImage(mask_path)
    mask_sitk  = sitk.DICOMOrient(mask_sitk, 'LPS')
    mask_sitk  = sitk.Resample(
        mask_sitk, image_sitk,
        sitk.Transform(), sitk.sitkNearestNeighbor, 0.0, mask_sitk.GetPixelID(),
    )
    mask_np = sitk.GetArrayFromImage(mask_sitk).astype(np.uint8)
    return image_np, mask_np


def crop_to_tumor_region(image, mask, margin_d, margin_h, margin_w):
    indices = np.argwhere(mask > 0)
    if indices.size == 0:
        raise ValueError('Mask contains no positive labels')
    start, end  = indices.min(axis=0), indices.max(axis=0) + 1
    center      = (start + end) // 2

    z0 = max(0, start[0] - margin_d);    z1 = min(image.shape[0], end[0] + margin_d)
    y0 = max(0, center[1] - margin_h);   y1 = min(image.shape[1], center[1] + margin_h)
    x0 = max(0, center[2] - margin_w);   x1 = min(image.shape[2], center[2] + margin_w)
    return image[z0:z1, y0:y1, x0:x1], mask[z0:z1, y0:y1, x0:x1]


def align_mask_to_pixel_grid(crop_mask, pixel_shape):
    """Nearest-neighbour resize mask to match pixel_values spatial dims (D', H', W')."""
    t = torch.from_numpy(crop_mask.astype(np.float32))[None, None]
    t = F.interpolate(t, size=tuple(pixel_shape), mode='nearest')
    return t[0, 0].numpy()


def resize_image_to_pixel_grid(crop_image, pixel_shape):
    """Trilinear resize CT image to match pixel_values spatial dims (D', H', W')."""
    t = torch.from_numpy(crop_image.astype(np.float32))[None, None]
    t = F.interpolate(t, size=tuple(pixel_shape), mode='trilinear', align_corners=False)
    return t[0, 0].numpy()


# ── Backbone feature extraction ───────────────────────────────────────────────

@torch.no_grad()
def extract_backbone_features(pixel_values, backbone, inferer, device):
    """Run sliding-window backbone → (D_f, H_f, W_f, C) numpy array on CPU."""
    x = pixel_values.unsqueeze(0).to(device)
    features = inferer(x, lambda x_in: backbone(x_in, output_hidden_states=True, reshape=True).last_hidden_state)
    features = features.detach().cpu().numpy()
    if features.ndim == 5:
        features = features[0]
    if features.ndim == 4 and features.shape[0] > features.shape[-1]:
        features = np.transpose(features, (1, 2, 3, 0))
    return features.astype(np.float32)


# ── UPA3D upsampling (with optional ROI crop) ─────────────────────────────────

def _crop_to_roi(pixel_values, feature_map, mask, patch_scale=(4, 8, 8), radius=2):
    """Crop guide/features/mask to tumour bounding box snapped to the patch grid."""
    indices = np.argwhere(mask > 0)
    if indices.size == 0:
        full_slices = tuple(slice(0, s) for s in mask.shape)
        return pixel_values, feature_map, mask, full_slices

    scale_d, scale_h, scale_w = patch_scale
    D_f, H_f, W_f, _ = feature_map.shape

    z_min, y_min, x_min = indices.min(axis=0).tolist()
    z_max, y_max, x_max = indices.max(axis=0).tolist()

    margin_d_px = radius * scale_d
    margin_h_px = radius * scale_h
    margin_w_px = radius * scale_w

    z_lo_f = max(0,   (z_min - margin_d_px) // scale_d)
    z_hi_f = min(D_f, (z_max + margin_d_px) // scale_d + 1)
    y_lo_f = max(0,   (y_min - margin_h_px) // scale_h)
    y_hi_f = min(H_f, (y_max + margin_h_px) // scale_h + 1)
    x_lo_f = max(0,   (x_min - margin_w_px) // scale_w)
    x_hi_f = min(W_f, (x_max + margin_w_px) // scale_w + 1)

    z_lo_px = z_lo_f * scale_d;  z_hi_px = z_hi_f * scale_d
    y_lo_px = y_lo_f * scale_h;  y_hi_px = y_hi_f * scale_h
    x_lo_px = x_lo_f * scale_w;  x_hi_px = x_hi_f * scale_w

    roi_slices = (slice(z_lo_px, z_hi_px), slice(y_lo_px, y_hi_px), slice(x_lo_px, x_hi_px))
    return (
        pixel_values[:, z_lo_px:z_hi_px, y_lo_px:y_hi_px, x_lo_px:x_hi_px],
        feature_map[z_lo_f:z_hi_f, y_lo_f:y_hi_f, x_lo_f:x_hi_f, :],
        mask[z_lo_px:z_hi_px, y_lo_px:y_hi_px, x_lo_px:x_hi_px],
        roi_slices,
    )


def upsample_with_upa3d(pixel_values, feature_map, mask, upa3d_device, args):
    """Crop to tumour ROI → UPA3D → pad back to full pixel-resolution volume.

    Returns:
        upsampled_roi:  numpy (D_roi, H_roi, W_roi, C) — cropped region only
        mask_roi:       numpy (D_roi, H_roi, W_roi)     — mask aligned to roi
        roi_slices:     tuple of slice objects (z_sl, y_sl, x_sl) for padding back
    """
    guide_roi, feat_roi, mask_roi, roi_slices = _crop_to_roi(
        pixel_values, feature_map, mask, patch_scale=(4, 8, 8), radius=args.upa3d_radius,
    )
    print(f'    ROI: guide {tuple(guide_roi.shape[-3:])} feat {feat_roi.shape[:3]}')

    guide_hr = guide_roi.unsqueeze(1).to(upa3d_device).float()
    feat_lr  = torch.from_numpy(feat_roi).permute(3, 0, 1, 2).unsqueeze(0).to(upa3d_device).float()

    try:
        feat_hr_t = UPA3D(
            guide_hr=guide_hr,
            lr_modality=feat_lr,
            fit_steps=args.upa3d_fit_steps,
            radius=args.upa3d_radius,
            use_amp=(upa3d_device.type == 'cuda'),
            z_chunk=args.upa3d_z_chunk,
        )
    except RuntimeError as exc:
        # out-of-memory is transient: fail the case so that it is retried with UPA3D,
        # rather than silently giving it different (trilinear) features
        if isinstance(exc, torch.OutOfMemoryError) or 'out of memory' in str(exc):
            raise
        print(f'    FALLBACK_TRILINEAR: UPA3D failed ({exc}); falling back to trilinear interpolation.')
        feat_hr_t = F.interpolate(
            feat_lr.float(), size=tuple(guide_roi.shape[-3:]), mode='trilinear', align_corners=False,
        )

    with torch.no_grad():
        upsampled_roi = feat_hr_t[0].permute(1, 2, 3, 0).cpu().float().numpy()  # (D_r, H_r, W_r, C)

    return upsampled_roi, mask_roi, roi_slices


# ── PCA helper ────────────────────────────────────────────────────────────────

def pca_rgb(feature_volume, n_fit_samples=50_000):
    """Fit 3-component PCA on feature_volume (D,H,W,C), return (D,H,W,3) normalised to [0,1].

    Fits on a random subsample (n_fit_samples) then transforms all voxels in one
    BLAS matrix-multiply — much faster than IncrementalPCA over millions of voxels.
    """
    shape = feature_volume.shape[:3]
    C = feature_volume.shape[-1]
    flat = feature_volume.reshape(-1, C).astype(np.float32)
    flat -= flat.mean(axis=0, keepdims=True)

    n = flat.shape[0]
    if n > n_fit_samples:
        idx = np.random.default_rng(0).choice(n, n_fit_samples, replace=False)
        fit_data = flat[idx]
    else:
        fit_data = flat

    pca = PCA(n_components=3, svd_solver='randomized', random_state=0)
    pca.fit(fit_data)
    rgb = pca.transform(flat).reshape(*shape, 3)
    lo, hi = rgb.min(), rgb.max()
    rgb = (rgb - lo) / max(1e-8, hi - lo)
    return rgb.astype(np.float32)


def _nearest_upsample(feature_map, target_shape):
    """Upsample (D_f,H_f,W_f,3) to target_shape=(D,H,W) with nearest neighbour for display."""
    t = torch.from_numpy(feature_map).permute(3, 0, 1, 2).unsqueeze(0).float()
    t = F.interpolate(t, size=tuple(target_shape), mode='nearest')
    return t[0].permute(1, 2, 3, 0).numpy()


# ── Visualisation ─────────────────────────────────────────────────────────────

def _normalise_ct(image):
    """Window CT to [-200, 400] HU and normalise to [0, 1]."""
    lo, hi = -200.0, 400.0
    return np.clip((image - lo) / (hi - lo), 0.0, 1.0)


def save_three_plane_figure(case_id, crop_image, mask_hr, lowres_pca_hr, upsampled_pca, out_path, dpi=150):
    """3-plane (axial / coronal / sagittal) × 4-row (CT | low-res PCA | UPA3D PCA | PCA+mask)."""
    D, H, W = crop_image.shape
    ct_norm  = _normalise_ct(crop_image)

    # Middle indices
    mid = {'axial': D // 2, 'coronal': H // 2, 'sagittal': W // 2}

    def _slice(vol, plane, idx):
        if plane == 'axial':    return vol[idx]
        if plane == 'coronal':  return vol[:, idx, :]
        return vol[:, :, idx]

    planes = ['axial', 'coronal', 'sagittal']
    rows   = ['CT', 'Low-res PCA', 'UPA3D PCA', 'UPA3D + mask']
    fig, axs = plt.subplots(len(rows), len(planes), figsize=(5 * len(planes), 4 * len(rows)))
    fig.suptitle(f'{case_id}', fontsize=14)

    for col, plane in enumerate(planes):
        idx = mid[plane]
        ct_sl   = _slice(ct_norm,        plane, idx)
        lr_sl   = _slice(lowres_pca_hr,  plane, idx)
        hr_sl   = _slice(upsampled_pca,  plane, idx)
        mk_sl   = _slice(mask_hr,        plane, idx)

        axs[0, col].imshow(ct_sl,  cmap='gray', vmin=0, vmax=1)
        axs[0, col].set_title(f'{plane.capitalize()} mid-{plane[:3]} (#{idx})')
        axs[1, col].imshow(lr_sl)
        axs[2, col].imshow(hr_sl)
        axs[3, col].imshow(hr_sl)
        axs[3, col].contour(mk_sl, colors='yellow', linewidths=1)

        for row in range(len(rows)):
            axs[row, col].axis('off')

    for row, label in enumerate(rows):
        axs[row, 0].set_ylabel(label, fontsize=10)

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def save_axial_strip_figure(case_id, crop_image, mask_hr, upsampled_pca, n_slices, out_path, dpi=150):
    """Equally spaced axial slices across the tumour depth: CT | UPA3D PCA | mask PCA."""
    D = crop_image.shape[0]
    ct_norm = _normalise_ct(crop_image)
    rows    = ['CT', 'UPA3D PCA', 'Masked PCA']

    # Pick slices at 10% to 90% of depth (avoiding edges)
    idxs = [int(D * p) for p in np.linspace(0.1, 0.9, n_slices)]
    idxs = [max(0, min(D - 1, i)) for i in idxs]

    fig, axs = plt.subplots(len(rows), n_slices, figsize=(3 * n_slices, 3 * len(rows)))
    if n_slices == 1:
        axs = axs[:, np.newaxis]
    fig.suptitle(f'{case_id} — axial slices', fontsize=13)

    for col, idx in enumerate(idxs):
        ct_sl  = ct_norm[idx]
        hr_sl  = upsampled_pca[idx]
        mk_sl  = mask_hr[idx]
        masked = hr_sl.copy();  masked[mk_sl == 0] = 0.0

        axs[0, col].imshow(ct_sl,  cmap='gray', vmin=0, vmax=1)
        axs[0, col].set_title(f'z={idx}', fontsize=9)
        axs[1, col].imshow(hr_sl)
        axs[2, col].imshow(masked)

        # Overlay mask contour on all rows
        for row in range(len(rows)):
            if mk_sl.any():
                axs[row, col].contour(mk_sl, colors='yellow', linewidths=0.8)
            axs[row, col].axis('off')

    for row, label in enumerate(rows):
        axs[row, 0].set_ylabel(label, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def save_comparison_figure(case_id, crop_image, mask_hr, lowres_pca_hr, upsampled_pca, out_path, dpi=150):
    """Side-by-side low-res vs UPA3D comparison on the axial mid-slice."""
    D = crop_image.shape[0]
    mid = D // 2
    ct_norm  = _normalise_ct(crop_image[mid])
    lr_sl    = lowres_pca_hr[mid]
    hr_sl    = upsampled_pca[mid]
    mk_sl    = mask_hr[mid]
    masked   = hr_sl.copy();  masked[mk_sl == 0] = 0.0

    fig, axs = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle(f'{case_id} — axial z={mid}', fontsize=12)

    axs[0].imshow(ct_norm, cmap='gray', vmin=0, vmax=1)
    axs[0].set_title('CT (windowed)')
    if mk_sl.any():
        axs[0].contour(mk_sl, colors='red', linewidths=1)

    axs[1].imshow(lr_sl)
    axs[1].set_title('Low-res PCA (nearest-upsampled)')

    axs[2].imshow(hr_sl)
    axs[2].set_title('UPA3D PCA')
    if mk_sl.any():
        axs[2].contour(mk_sl, colors='yellow', linewidths=1)

    axs[3].imshow(masked)
    axs[3].set_title('Masked region UPA3D PCA')

    for ax in axs:
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


# ── Per-case extraction ───────────────────────────────────────────────────────

def process_case(case_id, case_dir, image_path, mask_path, upsampled_path,
                 processor, backbone, inferer, device, upa3d_device, args):
    """Extract (and optionally visualise) features for one case.

    Raises on unusable input so the caller can skip the case and carry on.
    """
    print(f'\n[{case_id}] Loading and resampling to spacing {args.target_spacing} mm ...')
    image_np, mask_np = load_image_and_mask(image_path, mask_path, args.target_spacing)
    print(f'  Resampled image: {image_np.shape}')

    # Guard the common data defect: image and mask disagree on geometry, so the
    # mask resamples to nothing on the image grid. Caught here (rather than
    # deep inside crop_to_tumor_region) to give an actionable message.
    if not (mask_np > 0).any():
        raise ValueError(
            'mask has no positive voxels after resampling onto the image grid — '
            'check that image and mask share direction/origin/spacing'
        )

    print(f'  Cropping to tumour (margin_d={args.margin_d}, margin_h={args.margin_h}, margin_w={args.margin_w}) ...')
    crop_image, crop_mask = crop_to_tumor_region(
        image_np, mask_np, args.margin_d, args.margin_h, args.margin_w,
    )
    print(f'  Crop: {crop_image.shape}, mask foreground: {crop_mask.sum()} voxels')

    # Processor → pixel_values (1, D', H', W')
    array = np.expand_dims(crop_image, axis=(0, 1))
    pixel_values = processor(array)['pixel_values'][0]  # (1, D', H', W')

    # Align mask to the preprocessed spatial grid
    mask_hr = align_mask_to_pixel_grid(crop_mask, pixel_values.shape[1:])
    print(f'  pixel_values: {tuple(pixel_values.shape)},  mask_hr: {mask_hr.shape}')

    # ── Phase 1: backbone on GPU ──────────────────────────────────────────────
    print('  [Phase 1] Backbone inference ...')
    backbone.to(device).eval()
    feature_map = extract_backbone_features(pixel_values, backbone, inferer, device)
    print(f'  LR feature map: {feature_map.shape}  (scale '
          f'{tuple(g // f for g, f in zip(pixel_values.shape[-3:], feature_map.shape[:3]))})')

    os.makedirs(case_dir, exist_ok=True)
    np.save(os.path.join(case_dir, 'lowres_feature_map.npy'),  feature_map)
    np.save(os.path.join(case_dir, 'mask_hr.npy'),             mask_hr.astype(np.uint8))
    np.save(os.path.join(case_dir, 'crop_image.npy'),          crop_image)

    # ── Phase 2: UPA3D on upa3d_device ───────────────────────────────────────
    backbone.cpu()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    print(f'  [Phase 2] UPA3D upsampling on {upa3d_device} ...')

    upsampled_roi, mask_roi, roi_slices = upsample_with_upa3d(
        pixel_values, feature_map, mask_hr, upa3d_device, args,
    )
    print(f'  UPA3D output (roi): {upsampled_roi.shape}')
    np.save(upsampled_path, upsampled_roi)
    np.save(os.path.join(case_dir, 'mask_roi.npy'), mask_roi.astype(np.uint8))
    print(f'  Saved upsampled feature map → {upsampled_path}')

    # ── PCA for visualisation ─────────────────────────────────────────────────
    if not args.figures:
        return

    print('  Computing PCA for visualisation ...')
    D_px, H_px, W_px = pixel_values.shape[1:]

    # Low-res PCA: computed on patch features, then nearest-upsampled for display
    lowres_pca_lr  = pca_rgb(feature_map)     # (D_f, H_f, W_f, 3)
    lowres_pca_hr  = _nearest_upsample(lowres_pca_lr, (D_px, H_px, W_px))    # (D', H', W', 3)

    # UPA3D PCA: computed on the ROI-only volume
    upsampled_pca_roi = pca_rgb(upsampled_roi)  # (D_r, H_r, W_r, 3)

    np.save(os.path.join(case_dir, 'lowres_pca.npy'),    lowres_pca_lr)
    np.save(os.path.join(case_dir, 'upsampled_pca.npy'), upsampled_pca_roi)

    # Crop pixel-space CT and low-res PCA to the same ROI bounds as upsampled_roi.
    # roi_slices indexes into pixel_values space (D', H', W'), so we first resize
    # crop_image and lowres_pca_hr to that space, then crop — keeping all three
    # arrays (CT, low-res PCA, UPA3D PCA) in the same spatial coordinate frame.
    crop_image_px    = resize_image_to_pixel_grid(crop_image, (D_px, H_px, W_px))
    crop_image_roi   = crop_image_px[roi_slices]            # (D_roi, H_roi, W_roi)
    lowres_pca_hr_roi = lowres_pca_hr[roi_slices]           # (D_roi, H_roi, W_roi, 3)
    # mask_roi is already cropped from mask_hr with the same roi_slices — use directly.

    # ── Save figures ──────────────────────────────────────────────────────────
    print('  Saving figures ...')
    save_three_plane_figure(
        case_id, crop_image_roi, mask_roi, lowres_pca_hr_roi, upsampled_pca_roi,
        os.path.join(case_dir, 'three_plane_view.png'), dpi=args.dpi,
    )
    save_axial_strip_figure(
        case_id, crop_image_roi, mask_roi, upsampled_pca_roi,
        args.n_axial_slices,
        os.path.join(case_dir, 'axial_strip.png'), dpi=args.dpi,
    )
    save_comparison_figure(
        case_id, crop_image_roi, mask_roi, lowres_pca_hr_roi, upsampled_pca_roi,
        os.path.join(case_dir, 'lowres_vs_upa3d.png'), dpi=args.dpi,
    )
    print(f'  Saved figures to: {case_dir}')


# ── Main ──────────────────────────────────────────────────────────────────────

def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device(args.device)
    upa3d_device = torch.device(args.upa3d_device if args.upa3d_device else args.device)
    print(f'Backbone device: {device}   UPA3D device: {upa3d_device}')

    image_files = sorted(f for f in os.listdir(args.image_root) if f.lower().endswith('.nii.gz'))
    if not image_files:
        raise FileNotFoundError(f'No .nii.gz files found in: {args.image_root}')
    if args.cases:
        image_files = [f for f in image_files if case_id_from_filename(f) in args.cases]
        if not image_files:
            raise FileNotFoundError(f'None of the requested cases found in: {args.image_root}')
    if args.reverse:
        image_files = image_files[::-1]
    print(f'Found {len(image_files)} cases.')

    print('Loading TAP-CT backbone ...')
    revision = None if os.path.isdir(args.model_name) else args.revision
    processor = AutoImageProcessor.from_pretrained(args.model_name, revision=revision, trust_remote_code=True)
    backbone = AutoModel.from_pretrained(args.model_name, revision=revision, trust_remote_code=True)
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.to(device).eval()
    inferer = SlidingWindowInferer(roi_size=list(args.roi_size), sw_batch_size=1, overlap=args.overlap,
                                   mode='gaussian')

    n_ok = n_skip = n_fail = 0
    failures = []
    for image_name in image_files:
        case_id = case_id_from_filename(image_name)
        # a full disk truncates feature maps; stop cleanly and resume later
        if shutil.disk_usage(args.output_dir).free < args.min_free_gb * 1024 ** 3:
            print(f'Stopping: less than {args.min_free_gb:g} GB free on {args.output_dir}; '
                  f'{case_id} and later cases are left for the next run.')
            break
        case_dir = os.path.join(args.output_dir, case_id)
        upsampled_path = os.path.join(case_dir, 'upsampled_feature_map.npy')
        if os.path.isfile(upsampled_path) and not args.recompute:
            n_skip += 1
            continue
        image_path = os.path.join(args.image_root, image_name)
        mask_path = os.path.join(args.mask_root, image_name)
        if not os.path.exists(mask_path):
            print(f'[{case_id}] WARNING: mask not found at {mask_path} — skipping.')
            failures.append((case_id, 'mask file not found'))
            n_fail += 1
            continue
        try:                                  # one unusable case must not stop the cohort
            process_case(case_id, case_dir, image_path, mask_path, upsampled_path,
                         processor, backbone, inferer, device, upa3d_device, args)
            n_ok += 1
        except Exception as exc:
            print(f'[{case_id}] ERROR: {type(exc).__name__}: {exc} — skipping.')
            failures.append((case_id, f'{type(exc).__name__}: {exc}'))
            n_fail += 1
            if os.path.isdir(case_dir) and not os.path.isfile(upsampled_path):
                shutil.rmtree(case_dir, ignore_errors=True)   # no half-written case downstream
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    print(f'\nDone.  extracted={n_ok}  already-present={n_skip}  failed={n_fail}')
    for case_id, reason in failures:
        print(f'  {case_id}: {reason}')


if __name__ == '__main__':
    main()
