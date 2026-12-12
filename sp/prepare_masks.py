"""Binary tumour masks for the pipeline, from label masks.

    python -m sp.prepare_masks --mask-root masks_multilabel --out-root masks --label 5 --largest-component

The pipeline expects one binary mask per case (mask > 0 = tumour) with the same name and
geometry as the CT. This writes such masks from masks that hold several labels or several
lesions: --label keeps one label value (default: every non-zero voxel), and
--largest-component keeps only the largest 3D connected component (one tumour per case).
"""
import argparse
import os

import numpy as np
import SimpleITK as sitk


def largest_component(binary):
    cc = sitk.RelabelComponent(sitk.ConnectedComponent(sitk.GetImageFromArray(binary.astype(np.uint8))),
                               sortByObjectSize=True)
    return (sitk.GetArrayFromImage(cc) == 1).astype(np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mask-root', required=True)
    ap.add_argument('--out-root', required=True)
    ap.add_argument('--label', type=int, default=None, help='tumour label value (default: any non-zero)')
    ap.add_argument('--largest-component', action='store_true')
    args = ap.parse_args(argv)
    os.makedirs(args.out_root, exist_ok=True)
    names = sorted(f for f in os.listdir(args.mask_root) if f.endswith('.nii.gz'))
    empty = []
    for name in names:
        image = sitk.ReadImage(os.path.join(args.mask_root, name))
        array = sitk.GetArrayFromImage(image)
        tumour = (array == args.label) if args.label is not None else (array > 0)
        if not tumour.any():
            empty.append(name)
            continue
        out = largest_component(tumour) if args.largest_component else tumour.astype(np.uint8)
        result = sitk.GetImageFromArray(out)
        result.CopyInformation(image)
        sitk.WriteImage(result, os.path.join(args.out_root, name))
    print(f'{len(names) - len(empty)} binary masks -> {args.out_root}')
    if empty:
        print(f'{len(empty)} masks had no tumour voxels and were not written: {empty[:10]}')


if __name__ == '__main__':
    main()
