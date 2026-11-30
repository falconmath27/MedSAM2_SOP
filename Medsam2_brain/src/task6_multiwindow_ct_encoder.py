"""Task 6 — CT-only multi-window encoder for atlas-prompted 3D MedSAM2.

Run from the Medsam2_brain project root:
    python src/step3_multiwindow_ct_encoder.py --list-development
    python src/step3_multiwindow_ct_encoder.py --patient train_040
    python src/step3_multiwindow_ct_encoder.py --all-development

Task 2 manifest: data/manifests/patients.json
Outputs: data/ct_multiwindow/<patient_id>/{ct_windows_zyx3.npz,metadata.json,preview.png}

Key conventions:
    NIfTI voxel array: (i, j, k) = (x_index, y_index, slice_index)
    CT/model stack:     (z, y, x, c) = (k, j, i, RGB_channel)
    MedSAM2 tensor:     (Z, 3, S, S), float32, ImageNet-standardized exactly ONCE
    S = model image_size (default 512; confirm using your local predictor).

No affine flips/reorientations or through-plane resampling. Original CT data and
spatial metadata are not modified; the original NIfTI file remains the authority.
ADC-MRI and MRI-derived references are not read by this script.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WINDOWS = (
    ("narrow_brain", 35.0, 40.0),  # [15,55] HU
    ("brain", 40.0, 80.0),         # [0,80] HU
    ("csf", 20.0, 40.0),           # [0,40] HU
)
IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
IMAGENET_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)
DEFAULT_SIZE = 512


def apply_hu_window(values: np.ndarray, level: float, width: float) -> np.ndarray:
    """Fixed HU window -> uint8 [0,255]. No per-volume or per-slice rescaling."""
    if width <= 0:
        raise ValueError('Window width must be positive')
    low = level - width / 2
    unit = np.clip((np.asarray(values, dtype=np.float32) - low) / width, 0, 1)
    return np.rint(unit * 255.0).astype(np.uint8)


def encode_windows(ct_zyx: np.ndarray) -> np.ndarray:
    """Returns uint8 (Z,H,W,3), ordered: narrow_brain, brain, csf."""
    if ct_zyx.ndim != 3 or min(ct_zyx.shape) < 2:
        raise ValueError(f'Expected a 3D CT stack, got {ct_zyx.shape}')
    if not np.isfinite(ct_zyx).all():
        raise ValueError('CT has NaN or Inf voxel values; cannot encode safely')
    return np.stack([apply_hu_window(ct_zyx, l, w) for _, l, w in WINDOWS], axis=-1)


def to_model_array(windows_zyx3: np.ndarray, size: int = DEFAULT_SIZE) -> np.ndarray:
    """Return ImageNet-normalized float32 (Z,3,size,size), ready for NPZ predictor.

    This matches the preprocessing in bowang-lab/MedSAM2 medsam2_infer_3D_CT.py
    except that we preserve three distinct HU channels instead of duplicating a
    grayscale channel. The predictor's init_state receives the already-standardized
    tensor: do NOT standardize it again.
    """
    if windows_zyx3.ndim != 4 or windows_zyx3.shape[-1] != 3 or windows_zyx3.dtype != np.uint8:
        raise ValueError('Expected uint8 array shaped (Z,H,W,3)')
    if size <= 0:
        raise ValueError('Model image size must be positive')
    z = windows_zyx3.shape[0]
    output = np.empty((z, 3, size, size), dtype=np.float32)
    # Pillow RGB resampling uses pixel-center alignment; no aspect-ratio crop.
    bilinear = Image.Resampling.BILINEAR
    for k in range(z):
        rgb = Image.fromarray(windows_zyx3[k], mode='RGB')
        resized = np.asarray(rgb.resize((size, size), resample=bilinear), dtype=np.float32)
        # Values are in [0,1] before ImageNet standardization.
        output[k] = ((resized / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
    if not np.isfinite(output).all():
        raise RuntimeError('Non-finite output from model preprocessing')
    return output


def load_medsam2_tensor(archive: str | Path, device: str = 'cpu', size: int = DEFAULT_SIZE,
                         predictor=None):
    """Load generated stack as torch float32; no second normalization.

    Usage later in Task 8:
       frames = load_medsam2_tensor('.../ct_windows_zyx3.npz', 'cuda', predictor=predictor)
       state = predictor.init_state(frames, video_height=H, video_width=W)
    Here H,W come from metadata.json['original_shape_zyx'][1:].
    """
    if predictor is not None:
        check_live_predictor(predictor, size)
    import torch
    with np.load(archive, allow_pickle=False) as package:
        raw = package['windows_zyx3']
    ready = to_model_array(raw, size=size)
    return torch.from_numpy(ready).to(device=device)


def check_live_predictor(predictor, size: int) -> None:
    """Fail on incompatible runtime predictor, before inference."""
    image_size = getattr(predictor, 'image_size', None)
    if image_size is None or int(image_size) != int(size):
        raise ValueError(f'Predictor image_size={image_size!r}; expected {size}. '
                         'Match the script --model-size to predictor.image_size.')
    sig = inspect.signature(predictor.init_state)
    params = sig.parameters
    if not {'images', 'video_height', 'video_width'}.issubset(params):
        raise TypeError(f'Expected MedSAM2 NPZ predictor init_state(images, video_height, '
                        f'video_width); got {sig}. Do not pass these tensors to a '
                        'different predictor without adapting preprocessing.')


def _predictor_candidates() -> list[Path]:
    base = PROJECT_ROOT.parent
    return [
        base / 'pipeline_medsam2' / 'MedSAM2' / 'sam2' / 'sam2_video_predictor_npz.py',
        base / 'pipeline_medsam2' / 'sam2' / 'sam2_video_predictor_npz.py',
        base / 'pipeline_medsam2_3d' / 'MedSAM2' / 'sam2' / 'sam2_video_predictor_npz.py',
        base / 'pipeline_medsam2_3d' / 'sam2' / 'sam2_video_predictor_npz.py',
    ]


def audit_predictor_source(source: Path | None) -> dict:
    """Static sanity check only. Runtime check_live_predictor remains necessary."""
    if source is None:
        return {'status': 'not_checked', 'reason': 'Local NPZ predictor source not located. '
                'Supply --predictor-source if necessary; verify model size at inference.'}
    if not source.is_file():
        raise FileNotFoundError(f'Predictor source not found: {source}')
    code = source.read_text(encoding='utf-8')
    tree = ast.parse(code, filename=str(source))
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'SAM2VideoPredictorNPZ']
    if len(classes) != 1:
        raise RuntimeError(f'Expected SAM2VideoPredictorNPZ in {source}')
    methods = [n for n in classes[0].body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and n.name == 'init_state']
    if len(methods) != 1:
        raise RuntimeError('Could not locate NPZ predictor init_state')
    method = methods[0]
    args = [a.arg for a in method.args.args]
    if not {'images', 'video_height', 'video_width'}.issubset(args):
        raise RuntimeError(f'Local NPZ predictor init_state signature differs: {args}')
    body = ast.get_source_segment(code, method) or ''
    # The known NPZ variant stores supplied images as-is. If code changed to
    # preprocess them, stop rather than risk normalizing twice.
    stores_direct = any(isinstance(node, ast.Assign) and
                        any(isinstance(target, ast.Subscript) and
                            isinstance(target.value, ast.Name) and
                            target.value.id == 'inference_state' and
                            isinstance(target.slice, ast.Constant) and
                            target.slice.value == 'images'
                            for target in node.targets) and
                        isinstance(node.value, ast.Name) and node.value.id == 'images'
                        for node in ast.walk(method))
    if not stores_direct:
        raise RuntimeError('NPZ init_state does not directly store supplied images. '
                           'Inspect local preprocessing; double normalization is possible.')
    if re.search(r'img_mean|img_std|/\s*255(?:\.0)?|normalize\(', body):
        raise RuntimeError('Possible normalization found inside local init_state; '
                           'inspect your predictor before using this encoder.')
    return {'status': 'source_signature_checked',
            'source_path': str(source.resolve()),
            'source_sha256': sha256_file(source),
            'note': 'NPZ init_state takes preprocessed tensors. Confirm predictor.image_size '
                    'at Task 8 with check_live_predictor(); source check is not a model smoke test.'}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for b in iter(lambda: fp.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def voxel_to_model_xy(x: np.ndarray, y: np.ndarray, original_w: int,
                      original_h: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Original pixel *center* (i,j) -> resized pixel center, for QC/point coordinates."""
    return ((np.asarray(x) + 0.5) * size / original_w - 0.5,
            (np.asarray(y) + 0.5) * size / original_h - 0.5)


def model_to_voxel_xy(x: np.ndarray, y: np.ndarray, original_w: int,
                      original_h: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    return ((np.asarray(x) + 0.5) * original_w / size - 0.5,
            (np.asarray(y) + 0.5) * original_h / size - 0.5)


def box_to_model_xyxy(box: np.ndarray, original_w: int, original_h: int,
                      size: int) -> np.ndarray:
    """Original pixel boundary xyxy -> model pixel boundary xyxy (no crop or pad)."""
    b = np.asarray(box, dtype=np.float64)
    if b.shape != (4,):
        raise ValueError('Expected [x1,y1,x2,y2] bounding box')
    return b * np.array([size / original_w, size / original_h] * 2)


def volume_zyx_to_native_xyz(array_zyx: np.ndarray) -> np.ndarray:
    """Undo transpose for masks/logits: NIfTI (i,j,k) with original affine."""
    if array_zyx.ndim != 3:
        raise ValueError('Expected (Z,H,W) 3D volume')
    return np.transpose(array_zyx, (2, 1, 0))


def _safe_id(value: str) -> str:
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', value):
        raise ValueError(f'Invalid patient ID: {value!r}')
    return value


def load_manifest(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'Task 2 manifest missing: {path}')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(manifest.get('patients'), list):
        raise ValueError('Malformed patient manifest: missing patients list')
    return manifest


def selected_cases(manifest: dict, patient_id: str | None,
                   all_development: bool, allow_reserved: bool) -> list[dict]:
    cases = manifest['patients']
    if patient_id:
        selected = [p for p in cases if p['patient_id'] == patient_id]
        if not selected:
            raise ValueError(f'Unknown patient {patient_id!r}')
    else:
        dev = sorted((p for p in cases if p.get('split') == 'development'),
                     key=lambda p: p['patient_id'])
        if not dev:
            raise ValueError('No development patients in Task 2 manifest')
        selected = dev if all_development else dev[:1]
    for p in selected:
        _safe_id(p['patient_id'])
        if p.get('split') != 'development' and not allow_reserved:
            raise ValueError(f"{p['patient_id']} is {p.get('split')}; supply --allow-reserved "
                             'only for intentionally selected reserved patients')
        if p.get('issues'):
            raise ValueError(f"Unresolved Task 2 issues for {p['patient_id']}: {p['issues']}")
        if not p.get('ncct') or not p['ncct'].get('path'):
            raise ValueError(f"CT path unavailable for {p['patient_id']}")
        if not Path(p['ncct']['path']).is_file():
            raise FileNotFoundError(p['ncct']['path'])
    return selected


def save_preview(stack: np.ndarray, dest: Path, patient_id: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    k = stack.shape[0] // 2
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for n, ax in enumerate(axes):
        name, level, width = WINDOWS[n]
        ax.imshow(stack[k, :, :, n], cmap='gray', vmin=0, vmax=255, origin='lower')
        ax.set_title(f'{name} (WL={level:g}, WW={width:g})')
        ax.set_axis_off()
    fig.suptitle(f'{patient_id}  | native voxel slice k={k} | NO orientation flip')
    fig.tight_layout()
    fig.savefig(dest, dpi=140, bbox_inches='tight')
    plt.close(fig)


def build_case(p: dict, output_root: Path, size: int, save_model_array: bool,
               overwrite: bool, predictor_report: dict) -> Path:
    import nibabel as nib
    patient_id = _safe_id(p['patient_id'])
    ct_path = Path(p['ncct']['path']).resolve()
    image = nib.load(str(ct_path))
    if len(image.shape) != 3 or min(image.shape) < 2:
        raise ValueError(f'{patient_id}: expected 3D CT, got {image.shape}')
    affine = np.asarray(image.affine, dtype=np.float64)
    if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise ValueError(f'{patient_id}: invalid CT spatial affine')
    data_xyz = np.asarray(image.dataobj, dtype=np.float32)  # NIfTI HU scaling applied
    if not np.isfinite(data_xyz).all():
        raise ValueError(f'{patient_id}: CT contains NaN/Inf values')
    if np.count_nonzero((data_xyz >= 0) & (data_xyz <= 100)) < 10:
        raise ValueError(f'{patient_id}: no plausible brain-HU voxels; check CT calibration')
    data_zyx = np.transpose(data_xyz, (2, 1, 0))  # index k -> z, j -> y, i -> x
    stack = encode_windows(data_zyx)
    z, h, w, c = stack.shape
    assert (w, h, z) == image.shape and c == 3
    # Exact original-world coordinate checks at native (i,j,k) voxel centers.
    for xyz in ((0, 0, 0), (w-1, h-1, z-1), (w//2, h//2, z//2)):
        world = nib.affines.apply_affine(affine, xyz)
        recovered = nib.affines.apply_affine(np.linalg.inv(affine), world)
        if not np.allclose(recovered, xyz, atol=1e-5, rtol=0):
            raise RuntimeError(f'{patient_id}: voxel/world affine round-trip failed')
        mx, my = voxel_to_model_xy(xyz[0], xyz[1], w, h, size)
        ix, iy = model_to_voxel_xy(mx, my, w, h, size)
        if not np.allclose([ix, iy], xyz[:2], atol=1e-7, rtol=0):
            raise RuntimeError(f'{patient_id}: resize coordinate round-trip failed')
    output = output_root / patient_id
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f'{output} exists; use --overwrite to rebuild')
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'ct_windows_zyx3.npz', windows_zyx3=stack)
    save_preview(stack, output / 'preview.png', patient_id)
    if save_model_array:
        np.save(output / 'model_input_nchw_float32.npy', to_model_array(stack, size))
    else:
        # Smoke test one slice without allocating the whole (Z,3,S,S) float tensor.
        test = to_model_array(stack[:1], size)
        if test.shape != (1, 3, size, size) or test.dtype != np.float32:
            raise RuntimeError('Model preprocessing smoke test failed')
    metadata = {
        'task': 6, 'patient_id': patient_id, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_ct_path': str(ct_path), 'source_ct_sha256': sha256_file(ct_path),
        'source_modality': 'NCCT only (no ADC or reference labels)',
        'hu_intensity_stats': {'min': float(data_xyz.min()), 'max': float(data_xyz.max())},
        'original_shape_xyz': list(map(int, image.shape)),
        'original_shape_zyx': [z, h, w],
        'original_affine_voxel_xyz_to_world_ras_mm': affine.tolist(),
        'original_voxel_spacing_xyz_mm': [float(x) for x in nib.affines.voxel_sizes(affine)],
        'original_orientation_axcodes': list(nib.aff2axcodes(affine)),
        'slice_order': 'native NIfTI k=0..K-1; no flips; k need not increase superiorly',
        'axes': {'nifti': ['i', 'j', 'k'], 'windows': ['k', 'j', 'i', 'channel'],
                 'model': ['k', 'channel', 'resized_j', 'resized_i']},
        'channels_rgb': [{'name': n, 'window_level_hu': l, 'window_width_hu': wid,
                          'lower_hu': l - wid/2, 'upper_hu': l + wid/2}
                         for n, l, wid in WINDOWS],
        'windowed_stack': {'file': 'ct_windows_zyx3.npz', 'key': 'windows_zyx3',
                           'shape_zyx3': [z,h,w,3], 'dtype': 'uint8'},
        'model_input': {'shape_nchw': [z,3,size,size], 'dtype': 'float32',
                        'resize': 'Pillow bilinear (no crop, no rotation)',
                        'normalization': 'uint8 / 255; then (value - ImageNet mean) / ImageNet std; exactly once',
                        'imagenet_mean': IMAGENET_MEAN.tolist(),
                        'imagenet_std': IMAGENET_STD.tolist(),
                        'saved_array': 'model_input_nchw_float32.npy' if save_model_array else None,
                        'loader': 'load_medsam2_tensor() from this module'},
        'coord_mapping': {
            'original_to_model_pixel_centers': 'x_model=(i+0.5)*S/W-0.5; y_model=(j+0.5)*S/H-0.5',
            'model_to_original_pixel_centers': 'i=(x_model+0.5)*W/S-0.5; j=(y_model+0.5)*H/S-0.5',
            'native_box_to_model_boundaries': '[x1*S/W,y1*S/H,x2*S/W,y2*S/H]',
            'predictor_prompt_contract': 'MedSAM2 NPZ expects boxes in ORIGINAL W,H pixel coordinates when normalize_coords=True; supply video_height=H, video_width=W',
            'model_logits_to_original': 'bilinear resize from (S,S) to (H,W), align_corners=False; stack (Z,H,W) -> native volume (W,H,Z) via transpose(2,1,0)',
            'world_from_original_voxel': 'original affine @ [i,j,k,1]'
        },
        'predictor_source_audit': predictor_report,
        'qc_status': 'passed_array_and_mapping_checks; NOT a MedSAM2 segmentation test',
    }
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    # Read persisted array to catch shape/file corruption before success print.
    with np.load(output / 'ct_windows_zyx3.npz', allow_pickle=False) as test:
        check = test['windows_zyx3']
        if check.shape != stack.shape or check.dtype != np.uint8 or not np.array_equal(check, stack):
            raise RuntimeError(f'{patient_id}: saved windows failed readback validation')
    return output


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', type=Path, default=PROJECT_ROOT/'data/manifests/patients.json')
    ap.add_argument('--output-root', type=Path, default=PROJECT_ROOT/'data/ct_multiwindow')
    choice = ap.add_mutually_exclusive_group()
    choice.add_argument('--patient', type=str, help='One manifest patient ID, e.g. train_040')
    choice.add_argument('--all-development', action='store_true', help='Encode all development patients')
    choice.add_argument('--list-development', action='store_true', help='List IDs, then exit')
    ap.add_argument('--allow-reserved', action='store_true', help='Allow an explicitly selected evaluation patient')
    ap.add_argument('--model-size', type=int, default=DEFAULT_SIZE,
                    help='Model input spatial size (must equal local predictor.image_size; default 512)')
    ap.add_argument('--save-model-array', action='store_true',
                    help='Also save large (Z,3,S,S) float32 .npy; otherwise construct on demand')
    ap.add_argument('--predictor-source', type=Path, default=None,
                    help='Optional explicit local sam2_video_predictor_npz.py to validate its init_state')
    ap.add_argument('--overwrite', action='store_true', help='Regenerate existing case output files')
    args = ap.parse_args()
    if args.model_size <= 0:
        ap.error('--model-size must be positive')
    manifest = load_manifest(args.manifest.resolve())
    if args.list_development:
        for p in sorted(manifest['patients'], key=lambda p: p['patient_id']):
            if p.get('split') == 'development':
                print(p['patient_id'])
        return 0
    selected = selected_cases(manifest, args.patient, args.all_development, args.allow_reserved)
    source = args.predictor_source.resolve() if args.predictor_source else next(
        (p for p in _predictor_candidates() if p.is_file()), None)
    report = audit_predictor_source(source)
    print(f"[MedSAM2 predictor audit] {report['status']}")
    if report['status'] == 'not_checked':
        print('[WARNING] NPZ predictor not found. Pass --predictor-source for a source check; '
              'confirm predictor.image_size at Task 8.')
    failed = 0
    for p in selected:
        try:
            result = build_case(p, args.output_root.resolve(), args.model_size,
                                args.save_model_array, args.overwrite, report)
            print(f"[OK] {p['patient_id']}: {result}")
        except Exception as e:
            failed += 1
            print(f"[FAILED] {p['patient_id']}: {type(e).__name__}: {e}", file=sys.stderr)
    print(f'[TASK 6] {len(selected)-failed}/{len(selected)} cases completed')
    return 1 if failed else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        print(f'[ERROR] {type(e).__name__}: {e}', file=sys.stderr)
        sys.exit(1)
