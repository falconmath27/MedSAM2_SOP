"""JHU ASPECTS registration for one patient or all manifest patients."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from task7_prompt_generators import (
    load_ct, preprocess_ct_for_registration, preprocess_t1_for_registration,
    register_template, ensure_on_original_grid, read_manifest, select_patients, sha256,
)
import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def metadata(path):
    im = nib.load(path)
    a = np.asarray(im.dataobj)
    if len(im.shape) != 3 or not np.isfinite(a).all():
        raise ValueError(f'Invalid 3D image: {path}')
    return {'path': str(path), 'sha256': sha256(path), 'shape': list(im.shape),
            'spacing_mm': nib.affines.voxel_sizes(im.affine).tolist(),
            'affine_RAS': im.affine.tolist(), 'orientation': ''.join(nib.aff2axcodes(im.affine)),
            'dtype': str(im.get_data_dtype()),
            'intensity_min_p01_median_p99_max': np.percentile(a, [0, 1, 50, 99, 100]).tolist()}


def verify_atlas(template, atlas, lookup):
    t, a = nib.load(template), nib.load(atlas)
    if t.shape != a.shape or not np.allclose(t.affine, a.affine, atol=1e-5):
        raise ValueError('JHU template and atlas grids differ')
    values = np.asarray(a.dataobj)
    if not np.array_equal(np.unique(values), np.arange(22)):
        raise ValueError('Unexpected ADS atlas labels; inspect lookup before proceeding')
    with lookup.open(newline='') as f:
        rows = list(csv.reader(f))
    names, counts = rows[0], np.asarray(rows[1], float)
    measured = np.bincount(values.astype(int).ravel(), minlength=22)[1:]
    if len(names) != 21 or names[-1] != 'brain' or not np.array_equal(counts, measured):
        raise ValueError('ADS lookup volumes do not match atlas IDs 1..21')
    for rid in range(1, 21, 2):
        left = nib.affines.apply_affine(a.affine, np.argwhere(values == rid).mean(0))
        right = nib.affines.apply_affine(a.affine, np.argwhere(values == rid+1).mean(0))
        if not names[rid-1].endswith('_L') or not names[rid].endswith('_R') or left[0] >= right[0]:
            raise ValueError('Atlas hemisphere/lookup disagreement')
    return names, measured.tolist()


def canonical(image):
    return nib.as_closest_canonical(image)


def panel(ax, image, axis, index, title, labels=None):
    data = np.asarray(image.dataobj)
    spacing = nib.affines.voxel_sizes(image.affine)
    remaining = [i for i in range(3) if i != axis]
    plane = np.take(data, index, axis=axis).T
    extent = [0, data.shape[remaining[0]]*spacing[remaining[0]],
              0, data.shape[remaining[1]]*spacing[remaining[1]]]
    ax.imshow(plane, origin='lower', cmap='gray', vmin=0,
              vmax=80 if 'CT' in title else max(float(np.percentile(data[data > 0], 99)), 1),
              extent=extent)
    if labels is not None:
        layer = np.take(labels, index, axis=axis).T
        colors = ListedColormap(['black', *plt.get_cmap('tab20').colors])
        ax.imshow(np.ma.masked_equal(layer, 0), origin='lower', cmap=colors,
                  norm=BoundaryNorm(np.arange(-.5, 21.5), 21), alpha=.5,
                  interpolation='nearest', extent=extent)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(['P → A', 'L → R', 'L → R'][axis])
    ax.set_ylabel('P → A' if axis == 2 else 'I → S')
    ax.set_xticks([]); ax.set_yticks([])


def figures(ct, template, warped, segmentation, names, folder):
    c, t, w, s = map(canonical, [ct, template, warped, segmentation])
    labels = np.asarray(s.dataobj)
    indices = [int(np.argmax(np.count_nonzero(labels, axis=tuple(j for j in range(3) if j != i))))
               for i in range(3)]
    fig, axes = plt.subplots(4, 3, figsize=(13, 15))
    for col, axis in enumerate([2, 1, 0]):
        k = indices[axis]
        for row, im, title in [(0, c, 'CT original'), (2, w, 'JHU registered'), (3, c, 'CT + ASPECTS')]:
            panel(axes[row, col], im, axis, k, title, labels if row == 3 else None)
        panel(axes[1, col], t, axis, t.shape[axis]//2, 'JHU before (own grid)')
    handles = [Patch(color=plt.get_cmap('tab20')(i), label=f'{i+1}: {names[i]}') for i in range(20)]
    fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=8)
    fig.suptitle('JHU ASPECTS atlas transfer | sagittal/coronal views follow acquired oblique grid\n'
                 'Canonical axis order; neurological display (patient left on image left)')
    fig.tight_layout(rect=[0, .09, 1, .95]); fig.savefig(folder/'overview.png', dpi=220); plt.close(fig)
    fig, axes = plt.subplots(4, 5, figsize=(17, 14))
    for rid, ax in enumerate(axes.flat, 1):
        region = np.where(labels == rid, rid, 0)
        k = int(np.argmax(np.count_nonzero(region, axis=(0, 1))))
        panel(ax, c, 2, k, f'CT: {rid} {names[rid-1]}', region)
    fig.tight_layout(); fig.savefig(folder/'individual_regions.png', dpi=220); plt.close(fig)


def region_qc(values, ct, names):
    rows, flags = [], []
    volume = abs(np.linalg.det(ct.affine[:3, :3]))
    centers = {}
    for rid in range(1, 21):
        points = np.argwhere(values == rid)
        center = nib.affines.apply_affine(ct.affine, points.mean(0)).tolist() if len(points) else None
        centers[rid] = center
        edge = bool(len(points) and np.any((points == 0) | (points == np.array(ct.shape)-1)))
        rows.append({'id': rid, 'name': names[rid-1], 'voxels': len(points),
                     'volume_ml': len(points)*volume/1000, 'centroid_RAS_mm': center, 'touches_edge': edge})
        if len(points) < 10 or edge:
            flags.append(f'{names[rid-1]}: small/empty region or touches volume boundary')
    for rid in range(1, 21, 2):
        if centers[rid] and centers[rid+1] and centers[rid][0] >= centers[rid+1][0]:
            flags.append(f'{names[rid-1]}: left/right centroid order reversed')
    return rows, flags


def run_patient(patient, config, paths, names, source_counts, out):
    import ants
    ct_path = Path(patient['ncct']['path']).resolve()
    ct, _ = load_ct(ct_path)
    out.mkdir(parents=True, exist_ok=False)
    report = {'patient': config['patient'], 'config': config, 'CT': metadata(ct_path),
              'template': metadata(paths['template']), 'atlas': metadata(paths['atlas']),
              'lookup': str(paths['lookup']), 'lookup_sha256': sha256(paths['lookup']),
              'code_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in
                              [Path(__file__), ROOT/'src/task7_prompt_generators.py']},
              'labels': {str(i+1): name for i, name in enumerate(names)},
              'source_voxels': source_counts,
              'mapping_evidence': 'ADS get_category_features indexes ID i+1; CSV column volumes match every ID exactly.',
              'label_21': 'brain in source lookup; retained in full atlas transfer, excluded from ASPECTS-only map',
              'preprocessing': 'Reuse Task7: CT clip 0..80 HU /80; HU <-5 or >110 set to zero. '
                               'Not a skull-stripped brain mask. JHU positive intensities percentile 1..99 scaled to 0..1.',
              'versions': {'ants': ants.__version__, 'nibabel': nib.__version__, 'numpy': np.__version__},
              'limitations': ['No independent anatomical ground truth or segmentation accuracy estimate.',
                             'Cross-modality MRI b0 to CT; thick CT slices; expert review required.',
                             'Hemisphere centroid ordering is a heuristic, not full anatomical validation.'],
              'runs': {}}
    write_json(out/'registration_report.json', report)
    print(f'Output: {out}', flush=True)
    ca, ta, aa = [ants.image_read(str(p)) for p in [ct_path, paths['template'], paths['atlas']]]
    fixed = ca.new_image_like(preprocess_ct_for_registration(ca.numpy()))
    moving = ta.new_image_like(preprocess_t1_for_registration(ta.numpy()))
    template = nib.load(paths['template'])
    affine_transforms = None
    for method in ['affine', 'nonlinear'] if config['nonlinear'] else ['affine']:
        dest = out/method
        dest.mkdir(); (dest/'transforms').mkdir()
        settings = {'random_seed': config['seed'], 'aff_iterations': tuple(config['aff_iterations'])}
        if method == 'nonlinear':
            settings.update(initial_transform=affine_transforms, reg_iterations=tuple(config['syn_iterations']))
        print(f'Running {method} ...', flush=True)
        reg = register_template(fixed, moving, dest/'transforms/jhu_to_ct_',
                                'Affine' if method == 'affine' else 'SyNOnly', **settings)
        if method == 'affine':
            affine_transforms = reg['fwdtransforms']
        for path in reg['fwdtransforms']:
            if not Path(path).is_file() or Path(path).stat().st_size == 0:
                raise ValueError('Missing/empty registration transform')
        full = ants.apply_transforms(fixed=ca, moving=aa, transformlist=reg['fwdtransforms'],
                                     interpolator='genericLabel')
        full_path = dest/'full_atlas_on_ct.nii.gz'
        ants.image_write(full, str(full_path))
        image = ensure_on_original_grid(full_path, ct)
        raw = np.asarray(image.dataobj)
        if not np.isfinite(raw).all() or not np.array_equal(raw, np.rint(raw)) or not set(np.unique(raw)) <= set(range(22)):
            raise ValueError('Invalid transformed label values')
        header = ct.header.copy(); header.set_data_dtype(np.uint8); header.set_slope_inter(1, 0)
        nib.save(nib.Nifti1Image(raw.astype(np.uint8), ct.affine, header), full_path)
        values = np.where(raw == 21, 0, raw).astype(np.uint8)
        seg_path = dest/'aspects_on_ct.nii.gz'
        nib.save(nib.Nifti1Image(values, ct.affine, header), seg_path)
        saved = ensure_on_original_grid(seg_path, ct, strict_tol=1e-5)
        if not np.array_equal(np.asarray(saved.dataobj), values):
            raise ValueError('Saved label data mismatch')
        warped_path = dest/'jhu_registered_to_ct.nii.gz'
        ants.image_write(reg['warpedmovout'], str(warped_path))
        warped = ensure_on_original_grid(warped_path, ct)
        rows, flags = region_qc(values, ct, names)
        result = {'status': 'generated_review_required', 'forward_transforms': reg['fwdtransforms'],
                  'inverse_transforms': reg['invtransforms'], 'settings': settings,
                  'regions': rows, 'flags': flags,
                  'negative_mutual_information': float(ants.image_mutual_information(fixed, reg['warpedmovout'])),
                  'metric_note': 'Lower is better alignment objective, not segmentation accuracy; same CT grid.'}
        warps = [p for p in reg['fwdtransforms'] if p.endswith('.nii.gz')]
        if warps:
            jac = ants.create_jacobian_determinant_image(fixed, warps[0], do_log=False, geom=True)
            ants.image_write(jac, str(dest/'jacobian.nii.gz'))
            j = jac.numpy()[full.numpy() > 0]
            result['jacobian'] = {'min': float(j.min()), 'max': float(j.max()),
                                   'nonpositive_voxels': int(np.count_nonzero(j <= 0)),
                                   'p01_p50_p99': np.percentile(j, [1, 50, 99]).tolist()}
        figures(ct, template, warped, saved, names, dest)
        report['runs'][method] = result
        write_json(dest/'validation.json', result)
        write_json(out/'registration_report.json', report)
        print(f'{method}: {sum(r["voxels"] > 0 for r in rows)}/20 regions; {len(flags)} flags', flush=True)
        if method == 'affine' and flags:
            report['nonlinear_skipped'] = 'Affine technical plausibility flags require review first.'
            write_json(out/'registration_report.json', report)
            break
    if len(report['runs']) == 2:
        c = canonical(ct)
        fig, axes = plt.subplots(2, 3, figsize=(13, 9))
        affine_labels = np.asarray(canonical(nib.load(out/'affine/aspects_on_ct.nii.gz')).dataobj)
        for row, method in enumerate(['affine', 'nonlinear']):
            labels = np.asarray(canonical(nib.load(out/method/'aspects_on_ct.nii.gz')).dataobj)
            for col, axis in enumerate([2, 1, 0]):
                k = int(np.argmax(np.count_nonzero(affine_labels, axis=tuple(j for j in range(3) if j != axis))))
                panel(axes[row, col], c, axis, k, f'CT + {method}', labels)
        fig.tight_layout(); fig.savefig(out/'affine_vs_nonlinear.png', dpi=220); plt.close(fig)
    if sha256(ct_path) != report['CT']['sha256']:
        raise RuntimeError('Original CT checksum changed')
    print('Complete; outputs require anatomical review.', flush=True)
    return {'status': 'generated_review_required', 'output': str(out),
            'methods': list(report['runs']),
            'qc_flags': {method: result['flags'] for method, result in report['runs'].items()},
            'nonlinear_skipped': report.get('nonlinear_skipped')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/aspects_registration.json')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--all', action='store_true', help='Include every manifest patient, across all splits')
    selection.add_argument('--patient', help='Override the configured patient ID')
    parser.add_argument('--dry-run', action='store_true', help='Check selected input paths without registering or writing outputs')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    os.environ['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'] = str(config['threads'])
    paths = {k: (ROOT/config[k]).resolve() for k in ['manifest', 'template', 'atlas', 'lookup', 'output']}
    document = read_manifest(paths['manifest'])
    ids = sorted(p['patient_id'] for p in document['patients']) if args.all else [args.patient or config['patient']]
    names, source_counts = verify_atlas(paths['template'], paths['atlas'], paths['lookup'])
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    summary_path = paths['output']/f'batch_{stamp}.json'
    summary = {'status': 'running', 'all_splits': args.all, 'requested': len(ids), 'patients': []}
    if not args.dry_run:
        paths['output'].mkdir(parents=True, exist_ok=True)
        write_json(summary_path, summary)
    for index, pid in enumerate(ids, 1):
        out = paths['output']/pid/stamp
        print(f'[{index}/{len(ids)}] {pid}', flush=True)
        try:
            # Explicit selection permits reserved splits without changing their assignments.
            patient = select_patients(document, pid, False, args.all or bool(args.patient))[0]
            if args.dry_run:
                result = {'status': 'input_path_valid', 'split': patient.get('split')}
            else:
                result = run_patient(patient, {**config, 'patient': pid}, paths, names, source_counts, out)
        except Exception as error:
            result = {'status': 'failed', 'error': f'{type(error).__name__}: {error}',
                      'partial_output': str(out) if out.exists() else None}
            print(f'FAILED {pid}: {result["error"]}', flush=True)
        finally:
            plt.close('all')
        summary['patients'].append({'patient': pid, **result})
        if not args.dry_run:
            write_json(summary_path, summary)
    failed = sum(p['status'] == 'failed' for p in summary['patients'])
    summary.update(status='finished_with_failures' if failed else 'finished', failed=failed,
                   completed=len(ids)-failed)
    if not args.dry_run:
        write_json(summary_path, summary)
        print(f'Summary: {summary_path}', flush=True)
    print(f'{len(ids)-failed}/{len(ids)} {"input paths checked" if args.dry_run else "cases generated"}; {failed} failed.')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
