"""Task 8: inference-only 3D anatomical CT segmentation with pretrained MedSAM2.

Run from Medsam2_brain, with the Task 1 virtual environment activated:

  python src/step5_medsam2_3d_inference.py --patient train_040 --dry-run
  python src/step5_medsam2_3d_inference.py --patient train_040
  python src/step5_medsam2_3d_inference.py --all-development

Optional when model assets are not automatically found:
  --model-repo ../pipeline_medsam2/MedSAM2
  --checkpoint ../pipeline_medsam2/MedSAM2/checkpoints/MedSAM2_latest.pt
  --config configs/sam2.1_hiera_t512.yaml

Inputs (CT-only; NO MRI data used):
  data/manifests/patients.json
  data/ct_multiwindow/<patient>/ct_windows_zyx3.npz, metadata.json (Task 6)
  data/prompts_json/modeA_atlas/<patient>/prompts.json (Task 7)
  original patient CT NIfTI (for affine and preview ONLY)
  local MedSAM2 source, configuration, pretrained checkpoint

Outputs:
  outputs/predictions_modeA_atlas_medsam2/<patient>/
      anatomy_prediction.nii.gz      uint8 labels 0..12, original CT grid
      inference_report.json          exact inputs, model, per-region QC, runtime
      previews/prediction_3planes.png
      previews/prediction_axial_slices.png

Native NIfTI axis (i,j,k) maps to CT stack (k,j,i): NO flips or reorientations.
Each Task 7 bounding box is in ORIGINAL CT pixel coordinates [x1,y1,x2,y2].
The official MedSAM2 NPZ predictor internally normalizes box coords using
video_width and video_height. DO NOT resize boxes to 512 yourself.

The MedSAM2 NPZ predictor returns logits (N, 1, original_H, original_W).
For each region, track within [z_min,z_max] in both directions from z_key.
Merge positive foreground scores with strict > (earlier/smaller ID wins ties).
Only one best-score volume and one label volume are retained on CPU, not 12
full-resolution region-logit volumes on GPU.

This is research code, not clinically validated medical software.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import re
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / 'data' / 'manifests' / 'patients.json'
TASK6_ROOT = ROOT / 'data' / 'ct_multiwindow'
TASK7_ROOT = ROOT / 'data' / 'prompts_json' / 'modeA_atlas'
OUTPUT_ROOT = ROOT / 'outputs' / 'predictions_modeA_atlas_medsam2'
DEFAULT_CONFIG = 'configs/sam2.1_hiera_t512.yaml'
NAMES = {
    1: 'Left precentral gyrus', 2: 'Right precentral gyrus',
    3: 'Left insular cortex', 4: 'Right insular cortex',
    5: 'Left caudate', 6: 'Right caudate',
    7: 'Left lentiform (putamen + pallidum)',
    8: 'Right lentiform (putamen + pallidum)',
    9: 'Left thalamus', 10: 'Right thalamus',
    11: 'Left lateral ventricle', 12: 'Right lateral ventricle',
}
COLORS = [
    '#d65057', '#f29a9d', '#df9237', '#f0d491', '#44a186', '#90d2b8',
    '#527dd2', '#a2b5e6', '#8c68c6', '#bba6e1', '#3185ad', '#82c6de',
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    obj = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(obj, dict):
        raise ValueError(f'Expected JSON object in {path}')
    return obj


def safe_patient_id(value: str) -> str:
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value):
        raise ValueError(f'Unsafe patient ID: {value!r}')
    return value


def select_patients(manifest: dict, patient: str | None,
                    all_development: bool, allow_reserved: bool) -> list[dict]:
    records = manifest.get('patients', [])
    if not isinstance(records, list):
        raise ValueError('Task 2 manifest has no patient list')
    ids = [p.get('patient_id') for p in records]
    if len(set(ids)) != len(ids):
        raise ValueError('Task 2 manifest contains repeated patient IDs')
    if patient:
        chosen = [p for p in records if p.get('patient_id') == patient]
        if not chosen:
            raise ValueError(f'Patient {patient} not found in Task 2 manifest')
    else:
        dev = sorted([p for p in records if p.get('split') == 'development'],
                     key=lambda p: p['patient_id'])
        if not dev:
            raise ValueError('No development cases in Task 2 manifest')
        chosen = dev if all_development else dev[:1]
    for p in chosen:
        safe_patient_id(p['patient_id'])
        if p.get('issues') or p.get('status') == 'needs_attention':
            raise ValueError(f"{p['patient_id']}: unresolved Task 2 input issues")
        if p.get('split') != 'development' and not allow_reserved:
            raise ValueError(f"{p['patient_id']}: reserved; use --allow-reserved ONLY after development")
        if not isinstance(p.get('ncct'), dict) or not p['ncct'].get('path'):
            raise ValueError(f"{p['patient_id']}: NCCT missing from manifest")
        if not Path(p['ncct']['path']).is_file():
            raise FileNotFoundError(p['ncct']['path'])
    return chosen


def parse_region_prompts(obj: dict, patient: str, shape_zyx: tuple[int, int, int],
                         allow_missing: bool = False) -> tuple[dict[int, dict], list[int]]:
    """Task 7: regions keyed by '1'..'12', boxes are inclusive native pixels."""
    if obj.get('patient_id') != patient or obj.get('mode') != 'A_atlas_CT_only':
        raise ValueError('Task 7 prompts belong to another patient or are not CT-only Mode A')
    if tuple(obj.get('image_shape_zyx', ())) != tuple(shape_zyx):
        raise ValueError('Task 7 prompt image shape differs from Task 6 CT stack')
    if obj.get('box_coordinate_space') != 'original CT voxel indices (i=x,j=y), INCLUSIVE extrema':
        raise ValueError('Unexpected Task 7 prompt coordinate convention; inspect before running')
    if obj.get('model_frame_order') != 'k=0..K-1, exactly as Task 6':
        raise ValueError('Task 7 slice order does not match Task 6')
    regions = obj.get('regions')
    if not isinstance(regions, dict):
        raise ValueError('Task 7 missing regions object')
    Z, H, W = shape_zyx
    normalized = {}
    for key, p in regions.items():
        rid = int(key)
        if rid not in NAMES or not isinstance(p, dict):
            raise ValueError(f'Unexpected Task 7 prompt id/data {key!r}')
        if int(p.get('region_id', -1)) != rid:
            raise ValueError(f'Mismatched region_id for key {key}')
        zmin, zmax, zkey = (int(p[k]) for k in ('z_min','z_max','z_key'))
        box = np.asarray(p.get('box'), dtype=np.float32)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError(f'Region {rid}: malformed bounding box')
        x1, y1, x2, y2 = map(float, box)
        if not (0 <= zmin <= zkey <= zmax < Z and
                0 <= x1 < x2 < W and 0 <= y1 < y2 < H):
            raise ValueError(f'Region {rid}: out-of-range slice or box: {p}')
        normalized[rid] = {
            'z_min': zmin, 'z_max': zmax, 'z_key': zkey,
            'box': box, 'name': NAMES[rid],
        }
    missing = sorted(set(NAMES) - set(normalized))
    if missing and not allow_missing:
        raise ValueError(f'Missing {len(missing)} Task 7 prompts: {missing}. '
                         'Use --allow-missing only for explicit exploratory runs.')
    return dict(sorted(normalized.items())), missing


def load_and_validate_case(patient: dict, task6_root: Path, task7_root: Path,
                           allow_missing: bool) -> dict:
    import nibabel as nib
    pid = patient['patient_id']
    ct_path = Path(patient['ncct']['path']).resolve()
    task6 = task6_root / pid
    archive = task6 / 'ct_windows_zyx3.npz'
    meta = read_json(task6 / 'metadata.json')
    prompt_path = task7_root / pid / 'prompts.json'
    prompt_doc = read_json(prompt_path)
    report_path = task7_root / pid / 'qc_report.json'
    prompt_qc = read_json(report_path)
    if meta.get('patient_id') != pid or prompt_qc.get('patient_id') != pid:
        raise ValueError(f'{pid}: patient identifiers do not match in Task 6/7 inputs')
    if Path(meta['source_ct_path']).resolve() != ct_path:
        raise ValueError(f'{pid}: Task 6 used a different CT source file')
    if Path(prompt_doc['ct_path']).resolve() != ct_path:
        raise ValueError(f'{pid}: Task 7 used a different CT source file')
    img = nib.load(str(ct_path))
    if len(img.shape) != 3 or min(img.shape) < 2:
        raise ValueError(f'{pid}: CT is not a valid 3D volume')
    if tuple(meta.get('original_shape_xyz', ())) != tuple(img.shape):
        raise ValueError(f'{pid}: Task 6 CT voxel dimensions do not match original')
    original_affine = np.asarray(meta.get('original_affine_voxel_xyz_to_world_ras_mm'))
    if original_affine.shape != (4, 4) or not np.allclose(original_affine, img.affine, atol=1e-4, rtol=0):
        raise ValueError(f'{pid}: Task 6 CT affine mismatch')
    if not np.allclose(np.asarray(prompt_qc.get('original_CT_affine')), img.affine,
                       atol=1e-4, rtol=0):
        raise ValueError(f'{pid}: Task 7 CT affine mismatch')
    Z, H, W = img.shape[2], img.shape[1], img.shape[0]
    if tuple(meta.get('original_shape_zyx', ())) != (Z, H, W):
        raise ValueError('Task 6 array axis mapping is inconsistent with NIfTI')
    if not archive.is_file():
        raise FileNotFoundError(archive)
    with np.load(archive, allow_pickle=False) as package:
        frames = package['windows_zyx3']
        if frames.shape != (Z, H, W, 3) or frames.dtype != np.uint8:
            raise ValueError(f'{pid}: Task 6 encoded frames have wrong shape/dtype')
    channels = meta.get('channels_rgb', [])
    expected = [('narrow_brain',35,40),('brain',40,80),('csf',20,40)]
    if len(channels) != 3 or any(
        (row.get('name'),row.get('window_level_hu'),row.get('window_width_hu')) != exp
        for row,exp in zip(channels, expected)
    ):
        raise ValueError(f'{pid}: Task 6 HU channel contract changed')
    model_size = meta.get('model_input', {}).get('shape_nchw', [None, None, None, None])[-1]
    if not isinstance(model_size,int) or model_size <= 0:
        raise ValueError(f'{pid}: Task 6 model_size unavailable')
    prompts, missing = parse_region_prompts(prompt_doc, pid, (Z,H,W), allow_missing)
    if prompt_qc.get('MRI_ADC_lesion_inputs_used') is not False:
        raise ValueError('Task 7 did not explicitly confirm CT-only prompt provenance')
    # Task 7 warnings are informative, not automatically rejected.
    flags = prompt_qc.get('qc',{}).get('flags',[])
    return {
        'patient': pid, 'ct_path': ct_path, 'ct_img': img,
        'archive': archive, 'task6_meta': task6/'metadata.json',
        'prompt_path': prompt_path, 'prompt_qc_path': report_path,
        'prompt_qc_flags': flags, 'prompt_map': prompts,
        'missing_prompts': missing, 'shape_zyx': (Z,H,W), 'model_size': model_size,
    }


def locate_model_repo(user_path: Path | None) -> Path | None:
    if user_path is not None:
        repo = user_path.resolve()
        if not (repo/'sam2'/'build_sam.py').is_file():
            raise FileNotFoundError(f'Not a MedSAM2 source repository: {repo}')
        return repo
    base = ROOT.parent
    candidates = [
        base/'pipeline_medsam2'/'MedSAM2', base/'pipeline_medsam2',
        base/'pipeline_medsam2_3d'/'MedSAM2', base/'pipeline_medsam2_3d',
    ]
    return next((p.resolve() for p in candidates if (p/'sam2'/'build_sam.py').is_file()), None)


def locate_checkpoint(user_path: Path | None, repo: Path | None) -> Path:
    if user_path is not None:
        path = user_path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f'MedSAM2 checkpoint missing: {path}')
        return path
    candidates = [ROOT/'checkpoints'/'MedSAM2_latest.pt']
    if repo is not None:
        candidates += [repo/'checkpoints'/'MedSAM2_latest.pt', repo/'MedSAM2_latest.pt',
                       repo.parent/'checkpoints'/'MedSAM2_latest.pt']
    found = next((p.resolve() for p in candidates if p.is_file()), None)
    if found is None:
        raise FileNotFoundError('MedSAM2_latest.pt not found. Provide --checkpoint PATH '
                                '(Task 1 existing pretrained weights).')
    return found


def verify_config(repo: Path | None, config_name: str) -> None:
    if Path(config_name).is_absolute():
        raise ValueError('Hydra config must be relative to sam2/configs, not an absolute filesystem path')
    if repo is None:
        return  # installed editable package may provide its own Hydra search path
    f = repo / 'sam2' / config_name
    if not f.is_file():
        raise FileNotFoundError(f'MedSAM2 config {config_name!r} not found at {f}. '
                                'Provide --config with the actual Hydra-relative filename.')


def load_predictor(repo: Path | None, config_name: str, checkpoint: Path, device: str):
    if repo is not None:
        sys.path.insert(0, str(repo))
    try:
        import torch
        from sam2.build_sam import build_sam2_video_predictor_npz
    except ImportError as e:
        raise RuntimeError('Unable to import MedSAM2 NPZ predictor. Activate the Task 1 '
                           'venv and install the local MedSAM2 package (editable install).') from e
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU available to PyTorch. Validate Task 1 environment '
                           'or use --device cpu for a slow debugging run.')
    pred = build_sam2_video_predictor_npz(config_name, str(checkpoint), device=device)
    required = ['init_state', 'add_new_points_or_box', 'propagate_in_video', 'reset_state']
    for meth in required:
        if not callable(getattr(pred, meth, None)):
            raise TypeError(f'Predictor lacks method {meth}')
    params = inspect.signature(pred.init_state).parameters
    if not {'images','video_height','video_width'}.issubset(params):
        raise TypeError(f'This is not the expected MedSAM2 NPZ predictor: {inspect.signature(pred.init_state)}')
    box_params = inspect.signature(pred.add_new_points_or_box).parameters
    if not {'frame_idx','obj_id','box','normalize_coords'}.issubset(box_params):
        raise TypeError('Local predictor box prompt API differs; do not resize/normalize blindly')
    propagate_params = inspect.signature(pred.propagate_in_video).parameters
    if 'reverse' not in propagate_params:
        raise TypeError('Local MedSAM2 predictor lacks reverse propagation')
    if not isinstance(getattr(pred,'image_size',None),int):
        raise TypeError('Unable to read MedSAM2 predictor image_size')
    return pred


def precision_context(precision: str, device: str):
    import torch
    if device != 'cuda' or precision == 'fp32':
        return nullcontext(), 'fp32'
    if precision == 'auto':
        precision = 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'
    dtype = torch.bfloat16 if precision == 'bf16' else torch.float16
    if precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('GPU does not support bfloat16, use --precision auto or fp16')
    return torch.autocast(device_type='cuda', dtype=dtype), precision


def normalize_returned_logit(logits, obj_ids, h: int, w: int):
    """Return a finite float32 (H,W) array, preserving real logit values."""
    import torch
    if 1 not in [int(x) for x in obj_ids]:
        raise RuntimeError(f'MedSAM2 returned unexpected object IDs {obj_ids}')
    j = [int(x) for x in obj_ids].index(1)
    if isinstance(logits, torch.Tensor):
        layer = logits[j]
        if layer.ndim == 3 and layer.shape[0] == 1:
            layer = layer[0]
        if layer.ndim != 2:
            raise ValueError(f'Unexpected MedSAM2 logit dimensions {tuple(logits.shape)}')
        layer = layer.detach().float()
        if layer.shape != (h,w):
            layer = torch.nn.functional.interpolate(
                layer[None,None], size=(h,w), mode='bilinear', align_corners=False)[0,0]
        array = layer.cpu().numpy()
    else:
        layer = np.asarray(logits[j], dtype=np.float32)
        if layer.ndim == 3 and layer.shape[0] == 1:
            layer = layer[0]
        if layer.shape != (h,w):
            raise ValueError('Non-tensor model logits cannot be safely resized')
        array = layer
    if array.shape != (h,w) or not np.isfinite(array).all():
        raise ValueError('Model returned invalid/non-finite logits')
    return np.asarray(array, dtype=np.float32)


def merge_slice(best_scores: np.ndarray, labels: np.ndarray, z: int,
                rid: int, score: np.ndarray) -> None:
    """Strict greater-than ensures background at <=0 and smaller ID wins exact ties.

    Process regions in ascending numerical order. Within a single region,
    forward and reverse logits compete by maximum score on each voxel.
    """
    current = best_scores[z]
    take = (score > current) & (score > 0.0)
    current[take] = score[take]
    labels[z][take] = rid


def track_region(predictor, frames_cpu, box_info: dict, rid: int,
                 best_scores: np.ndarray, labels: np.ndarray,
                 height: int, width: int, device: str, precision: str) -> dict:
    """Fresh state for each direction; never propagate outside clipped slice stack."""
    import torch
    zmin, zmax, key = (box_info[k] for k in ('z_min','z_max','z_key'))
    seq = frames_cpu[zmin:zmax+1]  # native k indices, never flip/reorder
    local_key = key - zmin
    expected_forward = set(range(local_key, zmax-zmin+1))
    expected_backward = set(range(0, local_key+1))
    seen_by_direction = {}
    start = time.perf_counter()
    for backwards, expected in ((False,expected_forward),(True,expected_backward)):
        direction = 'backward' if backwards else 'forward'
        state = None
        visited = set()
        try:
            # CPU frames reduce VRAM, predictor._get_image_feature moves slices to GPU.
            with torch.inference_mode():
                state = predictor.init_state(seq, video_height=height, video_width=width,
                                             offload_video_to_cpu=True, offload_state_to_cpu=True)
                predictor.add_new_points_or_box(
                    inference_state=state, frame_idx=local_key, obj_id=1,
                    box=box_info['box'].copy(), normalize_coords=True,
                )
                for index, obj_ids, logits in predictor.propagate_in_video(
                        state, start_frame_idx=local_key, reverse=backwards):
                    idx = int(index)
                    if idx not in expected:
                        raise RuntimeError(f'{rid} {direction} returned illegal frame {idx}')
                    if idx in visited:
                        raise RuntimeError(f'{rid} {direction} yielded duplicate frame {idx}')
                    visited.add(idx)
                    score = normalize_returned_logit(logits, obj_ids, height, width)
                    merge_slice(best_scores, labels, zmin+idx, rid, score)
        finally:
            if state is not None:
                predictor.reset_state(state)
                del state
        if visited != expected:
            raise RuntimeError(f'Region {rid} {direction}: expected {len(expected)} frames '
                               f'but received {len(visited)}; missing {sorted(expected-visited)[:6]}')
        seen_by_direction[direction] = len(visited)
    return {'region_id': rid, 'region_name': box_info['name'],
            'z_min': zmin, 'z_max': zmax, 'z_key': key,
            'bbox_xyxy_native_inclusive': [float(x) for x in box_info['box']],
            'tracked_frames_forward': seen_by_direction['forward'],
            'tracked_frames_backward': seen_by_direction['backward'],
            'elapsed_seconds': round(time.perf_counter()-start, 3)}


def compute_qc(labels_zyx: np.ndarray, affine: np.ndarray, prompt_map: dict) -> dict:
    import nibabel as nib
    Z, H, W = labels_zyx.shape
    counts = {str(i): int(np.count_nonzero(labels_zyx==i)) for i in range(13)}
    flags = []
    centroids = {}
    for rid in sorted(prompt_map):
        zz, yy, xx = np.where(labels_zyx == rid)
        if len(xx) == 0:
            flags.append(f'{rid} {NAMES[rid]}: prediction is empty')
            continue
        slices = np.unique(zz)
        if np.any(np.diff(slices) > 1):
            flags.append(f'{rid} {NAMES[rid]}: noncontiguous predicted axial slices')
        if slices[0] == 0 or slices[-1] == Z-1:
            flags.append(f'{rid} {NAMES[rid]}: prediction reaches first/last CT slice')
        if np.any(xx == 0) or np.any(xx == W-1) or np.any(yy == 0) or np.any(yy == H-1):
            flags.append(f'{rid} {NAMES[rid]}: prediction touches CT image boundary')
        center = np.array([xx.mean(), yy.mean(), zz.mean()],dtype=float)
        centroids[str(rid)] = nib.affines.apply_affine(affine, center).tolist()
    for left_id in (1,3,5,7,9,11):
        left,right = centroids.get(str(left_id)), centroids.get(str(left_id+1))
        if left is not None and right is not None and left[0] >= right[0]:
            flags.append(f'{left_id}/{left_id+1}: left/right centroids reversed in RAS')
    return {'status':'review_required', 'region_voxel_counts':counts,
            'centroids_ras_mm':centroids,'qc_flags':flags,
            'note':'Automated checks cannot establish anatomical correctness; '
                   'especially review if atlas prompts were near scan boundaries.'}


def save_previews(ct_xyz: np.ndarray, labels_xyz: np.ndarray,
                  affine: np.ndarray, dest: Path, patient: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    import nibabel as nib
    dest.mkdir(parents=True, exist_ok=True)
    sx,sy,sz = (float(x) for x in nib.affines.voxel_sizes(affine))
    X,Y,Z = ct_xyz.shape
    k = int(np.argmax(np.count_nonzero(labels_xyz,axis=(0,1))))
    i,j = X//2,Y//2
    panels = [
        (ct_xyz[:,:,k].T,labels_xyz[:,:,k].T,[0,X*sx,0,Y*sy],f'Axial k={k}'),
        (ct_xyz[:,j,:].T,labels_xyz[:,j,:].T,[0,X*sx,0,Z*sz],f'Coronal j={j}'),
        (ct_xyz[i,:,:].T,labels_xyz[i,:,:].T,[0,Y*sy,0,Z*sz],f'Sagittal i={i}'),
    ]
    cmap = ListedColormap(['#00000000',*COLORS])
    norm = BoundaryNorm(np.arange(-0.5,13.5,1),cmap.N)
    fig,axes = plt.subplots(1,3,figsize=(15,5))
    for ax,(ct,seg,extent,title) in zip(axes,panels):
        ax.imshow(ct,cmap='gray',vmin=0,vmax=80,origin='lower',extent=extent,interpolation='nearest')
        colored = np.ma.masked_equal(seg,0)
        ax.imshow(colored,cmap=cmap,norm=norm,alpha=0.58,origin='lower',extent=extent,
                  interpolation='nearest')
        ax.set_title(title)
        ax.set_aspect('equal')
        ax.axis('off')
    fig.suptitle(f'{patient}: MedSAM2 prediction on ORIGINAL CT grid | manual review needed')
    fig.tight_layout()
    fig.savefig(dest/'prediction_3planes.png',dpi=130,bbox_inches='tight')
    plt.close(fig)
    # Several axial slices help assess propagation continuity.
    ks = np.unique(np.rint(np.linspace(0,Z-1,min(12,Z))).astype(int))
    ncols=4
    nrows=int(np.ceil(len(ks)/ncols))
    fig,axs=plt.subplots(nrows,ncols,figsize=(13,3.3*nrows),squeeze=False)
    for ax in axs.flat:
        ax.axis('off')
    for ax,kk in zip(axs.flat,ks):
        ct,seg=ct_xyz[:,:,kk].T,labels_xyz[:,:,kk].T
        ax.imshow(ct,cmap='gray',vmin=0,vmax=80,origin='lower')
        ax.imshow(np.ma.masked_equal(seg,0),cmap=cmap,norm=norm,alpha=0.55,origin='lower')
        ax.set_title(f'k={kk}')
    fig.suptitle(f'{patient} | across-slice anatomy (model prediction, not ground truth)')
    fig.tight_layout()
    fig.savefig(dest/'prediction_axial_slices.png',dpi=120,bbox_inches='tight')
    plt.close(fig)


def run_case(info: dict, predictor, model_repo: Path | None, checkpoint: Path,
             model_config: str, output_root: Path, args) -> Path:
    import nibabel as nib
    from task6_multiwindow_ct_encoder import load_medsam2_tensor
    import torch
    pid = info['patient']
    target = output_root/pid
    if target.exists() and any(target.iterdir()) and not args.overwrite:
        raise FileExistsError(f'{target} already contains outputs; use --overwrite deliberately')
    Z,H,W = info['shape_zyx']
    if predictor.image_size != info['model_size']:
        raise ValueError(f'Predictor image_size={predictor.image_size} vs Task 6 '
                         f'image_size={info["model_size"]}. Fix config mismatch.')
    print(f'[{pid}] Loading Task 6 CT stack and building normalized CPU frames ...',flush=True)
    frames = load_medsam2_tensor(info['archive'],device='cpu',size=predictor.image_size,
                                 predictor=predictor)
    if tuple(frames.shape) != (Z,3,predictor.image_size,predictor.image_size):
        raise RuntimeError(f'{pid}: model frame shape mismatch')
    best_scores=np.zeros((Z,H,W),dtype=np.float32)  # baseline = background 0 logit
    labels=np.zeros((Z,H,W),dtype=np.uint8)
    progress=[]
    start=time.perf_counter()
    precision_scope,chosen_precision = precision_context(args.precision,args.device)
    with precision_scope:
        for rid,prompt in info['prompt_map'].items():
            print(f'[{pid}] Region {rid:02d}/12: {NAMES[rid]} '
                  f'slices {prompt["z_min"]}..{prompt["z_max"]} key={prompt["z_key"]}',flush=True)
            result=track_region(predictor,frames,prompt,rid,best_scores,labels,
                                H,W,args.device,chosen_precision)
            progress.append(result)
            print(f'[{pid}]   forward={result["tracked_frames_forward"]}, '
                  f'reverse={result["tracked_frames_backward"]}, '
                  f's={result["elapsed_seconds"]}',flush=True)
    del frames
    if args.device == 'cuda':
        torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    labels_xyz = np.transpose(labels,(2,1,0)).copy()  # (i,j,k) native NIfTI
    ct_img=info['ct_img']
    if labels_xyz.shape != ct_img.shape or labels_xyz.dtype != np.uint8:
        raise RuntimeError('Output geometry/label dtype mismatch')
    if labels_xyz.max()>12:
        raise ValueError('Unexpected predicted ID above 12')
    qc=compute_qc(labels,ct_img.affine,info['prompt_map'])
    output_path=target/'anatomy_prediction.nii.gz'
    target.mkdir(parents=True,exist_ok=True)
    header=ct_img.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1.0,0.0)
    nib.save(nib.Nifti1Image(labels_xyz,ct_img.affine,header=header),str(output_path))
    saved=nib.load(str(output_path))
    if (saved.shape != ct_img.shape or
        not np.allclose(saved.affine,ct_img.affine,atol=1e-5,rtol=0) or
        not np.array_equal(np.asarray(saved.dataobj),labels_xyz)):
        raise RuntimeError('Saved NIfTI failed readback/native affine test')
    hu=np.asarray(ct_img.dataobj,dtype=np.float32)
    save_previews(hu,labels_xyz,ct_img.affine,target/'previews',pid)
    report={
        'task':8,'patient_id':pid,
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'prediction_status':'generated_review_required',
        'method':'CT multiwindow + CT-only atlas bbox prompts + pretrained MedSAM2 NPZ',
        'uses_MRI_ADC_or_lesion_labels':False,
        'source_ct':str(info['ct_path']),
        'task6_windows':str(info['archive']),
        'task6_metadata':str(info['task6_meta']),
        'task7_prompt_json':str(info['prompt_path']),
        'task7_qc_report':str(info['prompt_qc_path']),
        'task7_qc_flags':info['prompt_qc_flags'],
        'model_repo':str(model_repo) if model_repo else 'installed sam2 package',
        'model_config':model_config,'checkpoint':str(checkpoint),
        'checkpoint_sha256':sha256(checkpoint),
        'predictor_class':type(predictor).__name__,
        'device':args.device,'precision':chosen_precision,
        'model_input_image_size':predictor.image_size,
        'frames_order':'native CT NIfTI k ascending; stack (z=k,j,i)',
        'box_coords':'native original CT pixels, inclusive [x1,y1,x2,y2], normalize_coords=True',
        'inference_mode':'pretrained weights, no training/fine-tuning',
        'merge_rule':'highest strictly positive foreground logit; lower region ID wins equal logits',
        'foreground_threshold_logit':0.0,
        'output_label_shape_xyz':list(labels_xyz.shape),
        'output_affine_xyz_to_ras_mm':ct_img.affine.tolist(),
        'output_spacing_xyz_mm':[float(v) for v in nib.affines.voxel_sizes(ct_img.affine)],
        'regions_inferred':sorted(info['prompt_map']),
        'missing_prompts':info['missing_prompts'],
        'region_runs':progress,'elapsed_inference_seconds':round(elapsed,3),
        'output_prediction':str(output_path), 'output_sha256':sha256(output_path),
        'qc':qc,
        'note':'Not expert-reviewed anatomy. Task 10 will compare against silver-standard '
               'MRI-derived references and document their shared-atlas limitation.',
    }
    (target/'inference_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(f'[{pid}] DONE: labels={sorted(np.unique(labels_xyz).tolist())}, '
          f'QC flags={len(qc["qc_flags"])}; {elapsed:.1f}s; {output_path}',flush=True)
    return target


def mock_self_test() -> None:
    """Pure mock test of clipping, independent passes, logit merge and coordinate maps.
    Does NOT prove that real checkpoint inference works.
    """
    import torch
    class Fake:
        def init_state(self, images, video_height, video_width, **kwargs):
            assert tuple(images.shape[1:])==(3,8,8)
            return {'num_frames':len(images),'h':video_height,'w':video_width}
        def add_new_points_or_box(self,inference_state,frame_idx,obj_id,box,normalize_coords):
            assert normalize_coords and obj_id==1 and len(box)==4
            inference_state['key']=frame_idx
        def propagate_in_video(self,state,start_frame_idx,reverse):
            rng=range(start_frame_idx,-1,-1) if reverse else range(start_frame_idx,state['num_frames'])
            for frame in rng:
                arr=torch.full((1,1,state['h'],state['w']),-5.0)
                arr[0,0,1:4,1:5]=2.0
                yield frame,[1],arr
        def reset_state(self,state):
            state.clear()
    from task6_multiwindow_ct_encoder import volume_zyx_to_native_xyz
    frames=torch.zeros((6,3,8,8))
    b=np.zeros((6,5,7),np.float32)
    l=np.zeros((6,5,7),np.uint8)
    info={'z_min':1,'z_max':4,'z_key':3,'box':np.array([1,1,4,3],dtype=np.float32),
          'name':NAMES[1]}
    r=track_region(Fake(),frames,info,1,b,l,5,7,'cpu','fp32')
    assert r['tracked_frames_forward']==2 and r['tracked_frames_backward']==3
    assert set(np.unique(l))=={0,1} and l[0].max()==0 and l[5].max()==0
    assert l[1:5,1:4,1:5].min()==1
    merge_slice(b,l,3,2,np.full((5,7),2.0,np.float32))  # equal score: ID 1 wins
    assert np.all(l[3,1:4,1:5]==1)
    assert l[3,0,0]==2
    native=volume_zyx_to_native_xyz(l)
    assert native.shape==(7,5,6) and native[2,2,3]==1
    prompts={'patient_id':'test','mode':'A_atlas_CT_only',
             'image_shape_zyx':[6,5,7],
             'box_coordinate_space':'original CT voxel indices (i=x,j=y), INCLUSIVE extrema',
             'model_frame_order':'k=0..K-1, exactly as Task 6',
             'regions':{'1':{'region_id':1,'z_min':1,'z_max':4,'z_key':3,'box':[1,1,4,3]}}}
    r,missing=parse_region_prompts(prompts,'test',(6,5,7),allow_missing=True)
    assert list(r)==[1] and len(missing)==11
    print('[SELF-TEST PASSED] mock bidirectional tracking, z-clamping, merge/tie rules, '
          'original orientation, prompt validation')


def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest',type=Path,default=DEFAULT_MANIFEST)
    ap.add_argument('--task6-root',type=Path,default=TASK6_ROOT)
    ap.add_argument('--task7-root',type=Path,default=TASK7_ROOT)
    ap.add_argument('--output-root',type=Path,default=OUTPUT_ROOT)
    selection=ap.add_mutually_exclusive_group()
    selection.add_argument('--patient',help='Patient ID, e.g. train_040')
    selection.add_argument('--all-development',action='store_true')
    selection.add_argument('--list-development',action='store_true')
    selection.add_argument('--self-test',action='store_true',help='Offline mock tests, no model/dataset')
    ap.add_argument('--allow-reserved',action='store_true')
    ap.add_argument('--allow-missing',action='store_true',help='Run with incomplete prompts (exploratory)')
    ap.add_argument('--model-repo',type=Path,default=None)
    ap.add_argument('--checkpoint',type=Path,default=None)
    ap.add_argument('--config',default=DEFAULT_CONFIG,
                    help='Hydra-relative model YAML (default: configs/sam2.1_hiera_t512.yaml)')
    ap.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    ap.add_argument('--precision',choices=['auto','bf16','fp16','fp32'],default='auto')
    ap.add_argument('--dry-run',action='store_true',help='Validate case files and model asset paths without GPU inference')
    ap.add_argument('--overwrite',action='store_true')
    ap.add_argument('--verbose',action='store_true')
    args=ap.parse_args()
    if args.self_test:
        mock_self_test()
        return 0
    manifest=read_json(args.manifest.resolve())
    if args.list_development:
        for record in sorted(manifest['patients'],key=lambda x:x['patient_id']):
            if record.get('split')=='development':
                print(record['patient_id'])
        return 0
    patients=select_patients(manifest,args.patient,args.all_development,args.allow_reserved)
    loaded=[]
    for p in patients:
        loaded.append(load_and_validate_case(p,args.task6_root.resolve(),
                                             args.task7_root.resolve(),args.allow_missing))
    repo=locate_model_repo(args.model_repo)
    checkpoint=locate_checkpoint(args.checkpoint,repo)
    verify_config(repo,args.config)
    print(f'[Task 8] {len(loaded)} CT-only case(s) | model={repo or "installed sam2"} | '
          f'checkpoint={checkpoint} | config={args.config}',flush=True)
    for info in loaded:
        print(f'  {info["patient"]}: {len(info["prompt_map"])} prompts, '
              f'{len(info["prompt_qc_flags"])} Task 7 QC flags, frames={info["shape_zyx"][0]}')
    if args.dry_run:
        print('[DRY RUN PASSED] Files, shapes, native CT geometry and model paths checked; '
              'NO model execution performed.')
        return 0
    predictor=load_predictor(repo,args.config,checkpoint,args.device)
    if any(x['model_size']!=predictor.image_size for x in loaded):
        raise ValueError('Task 6 model size does not match loaded predictor.image_size')
    failed=[]
    for info in loaded:
        try:
            run_case(info,predictor,repo,checkpoint,args.config,args.output_root.resolve(),args)
        except Exception as e:
            failed.append(info['patient'])
            print(f'[FAILED] {info["patient"]}: {type(e).__name__}: {e}',file=sys.stderr,flush=True)
            if args.verbose:
                traceback.print_exc()
    print(f'[TASK 8] {len(loaded)-len(failed)}/{len(loaded)} cases generated, failed={failed}',flush=True)
    return 1 if failed else 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(f'[ERROR] {type(exc).__name__}: {exc}',file=sys.stderr,flush=True)
        sys.exit(1)
