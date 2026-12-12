"""PyRadiomics features of every tumour (for the Radiomics comparator).

Run in the separate PyRadiomics environment (environment/radiomics.yml), from the
repository root:

    conda activate sp-radiomics
    python -m sp.extract_radiomics --image-root images --mask-root masks --out radiomics.csv --workers 16

Settings used in the paper: images resampled to --spacing (1 mm isotropic, or the spacing
used for the deep features) with B-spline interpolation, intensity bin width 25 HU, and
first-order, shape and texture features (GLCM, GLRLM, GLSZM, GLDM, NGTDM) on the original
image, its wavelet decompositions and Laplacian-of-Gaussian filtered images (sigma 2 and
4 mm). The output has one row per case (case_id) and one column per feature.
"""
import argparse
import logging
import os
from multiprocessing import Pool

import pandas as pd

_EXTRACTOR = None
_ARGS = None


def make_extractor(spacing, bin_width=25, label=1):
    from radiomics import featureextractor
    settings = {'binWidth': bin_width, 'resampledPixelSpacing': list(spacing), 'interpolator': 'sitkBSpline',
                'label': label, 'geometryTolerance': 1e-3, 'correctMask': True}
    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    extractor.enableImageTypeByName('Original')
    extractor.enableImageTypeByName('Wavelet')
    extractor.enableImageTypeByName('LoG', customArgs={'sigma': [2.0, 4.0]})
    extractor.enableAllFeatures()
    return extractor


def _init(args):
    global _EXTRACTOR, _ARGS
    import radiomics
    radiomics.logger.setLevel(logging.ERROR)
    _ARGS = args
    _EXTRACTOR = make_extractor(args.spacing, args.bin_width, args.label)


def _work(case_id):
    try:
        result = _EXTRACTOR.execute(os.path.join(_ARGS.image_root, f'{case_id}.nii.gz'),
                                    os.path.join(_ARGS.mask_root, f'{case_id}.nii.gz'))
        return case_id, {k: float(v) for k, v in result.items() if not k.startswith('diagnostics')}, None
    except Exception as exc:
        return case_id, None, f'{type(exc).__name__}: {exc}'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--image-root', required=True)
    ap.add_argument('--mask-root', required=True, help='binary tumour masks with the same file names')
    ap.add_argument('--out', required=True, help='output CSV')
    ap.add_argument('--spacing', nargs=3, type=float, default=[1.0, 1.0, 1.0], metavar=('X', 'Y', 'Z'))
    ap.add_argument('--bin-width', type=float, default=25)
    ap.add_argument('--label', type=int, default=1, help='mask value of the tumour')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    case_ids = sorted(f[:-7] for f in os.listdir(args.image_root)
                      if f.endswith('.nii.gz') and os.path.exists(os.path.join(args.mask_root, f)))
    print(f'{len(case_ids)} cases, {args.workers} workers', flush=True)
    rows, failures = {}, []
    with Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for i, (case_id, feats, err) in enumerate(pool.imap_unordered(_work, case_ids), 1):
            if feats is None:
                failures.append((case_id, err))
            else:
                rows[case_id] = feats
            if i % 25 == 0 or i == len(case_ids):
                print(f'  {i}/{len(case_ids)} done, {len(failures)} failed', flush=True)
    table = pd.DataFrame.from_dict(rows, orient='index').sort_index()
    table.index.name = 'case_id'
    table.to_csv(args.out)
    print(f'wrote {args.out} ({table.shape[0]} cases x {table.shape[1]} features)')
    for case_id, err in failures[:20]:
        print(f'  {case_id}: {err}')


if __name__ == '__main__':
    main()
