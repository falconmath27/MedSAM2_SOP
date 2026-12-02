"""Map the JHU ASPECTS atlas to a CT tensor's native voxel grid."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from .task7_prompt_generators import (
    preprocess_ct_for_registration,
    preprocess_t1_for_registration,
    register_template,
)


ROOT = Path(__file__).resolve().parents[1]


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


def prepare_jhu_registration(ct, template_path, atlas_path):
    import ants

    template = ants.image_read(str(template_path))
    atlas = ants.image_read(str(atlas_path))
    fixed = ct.new_image_like(preprocess_ct_for_registration(ct.numpy()))
    moving = template.new_image_like(preprocess_t1_for_registration(template.numpy()))
    return fixed, moving, atlas


def warp_jhu_labels(ct, atlas, transforms):
    import ants

    if not transforms or any(not Path(path).is_file() or Path(path).stat().st_size == 0
                             for path in transforms):
        raise ValueError('Missing/empty registration transform')
    return ants.apply_transforms(fixed=ct, moving=atlas, transformlist=transforms,
                                 interpolator='genericLabel')


def aspects_labels(raw):
    if not np.isin(raw, np.arange(22)).all():
        raise ValueError('Invalid transformed label values')
    return np.where(raw == 21, 0, raw).astype(np.uint8)


def segment_aspects(ct_tensor, affine, *, hemisphere='both'):
    """Return an int64 ASPECTS mask on the input CT tensor's shape and device.

    The 3D CT tensor contains HU in native (X, Y, Z) voxel order. The 4x4
    affine maps those indices to RAS coordinates in millimetres. Pass 'both'
    for JHU IDs 1–20 or 'left'/'right' for that side's labels remapped to 1–10
    in lookup order. Background is 0. Atlas registration runs on the CPU.
    """
    import torch

    if hemisphere not in ('both', 'left', 'right'):
        raise ValueError("hemisphere must be 'both', 'left', or 'right'")
    if not isinstance(ct_tensor, torch.Tensor) or ct_tensor.ndim != 3 or min(ct_tensor.shape) < 3:
        raise ValueError('Expected a 3D PyTorch CT tensor with at least 3 voxels per axis')
    if ct_tensor.is_complex() or ct_tensor.dtype == torch.bool:
        raise ValueError('CT tensor must contain real-valued Hounsfield units')
    hu = ct_tensor.detach().to(device='cpu', dtype=torch.float32).numpy()
    if not np.isfinite(hu).all() or np.count_nonzero((hu >= 0) & (hu <= 100)) < 10:
        raise ValueError('CT must contain finite values and plausible 0..100 HU voxels')

    if isinstance(affine, torch.Tensor):
        affine = affine.detach().cpu().numpy()
    affine = np.asarray(affine, dtype=np.float64)
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], (0, 0, 0, 1), atol=1e-8, rtol=0)):
        raise ValueError('Expected a finite 4x4 voxel-to-RAS affine')
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if np.any(spacing <= 0):
        raise ValueError('CT affine has invalid voxel spacing')
    direction = affine[:3, :3] / spacing
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-5, rtol=0):
        raise ValueError('CT affine must have orthogonal voxel axes for ANTs registration')

    with (ROOT / 'configs/aspects_registration.json').open(encoding='utf-8') as file:
        config = json.load(file)
    paths = {key: ROOT / config[key] for key in ('template', 'atlas', 'lookup')}
    verify_atlas(**paths)

    import ants

    # ANTs uses LPS physical coordinates, while the supplied affine uses RAS.
    ras_to_lps = np.array([-1.0, -1.0, 1.0])
    ct = ants.from_numpy(hu, origin=tuple(ras_to_lps * affine[:3, 3]),
                         spacing=tuple(spacing), direction=ras_to_lps[:, None] * direction)
    fixed, moving, atlas = prepare_jhu_registration(ct, paths['template'], paths['atlas'])
    with TemporaryDirectory(prefix='aspects_registration_') as folder:
        reg = register_template(fixed, moving, Path(folder) / 'jhu_to_ct_',
                                random_seed=config['seed'], aff_iterations=tuple(config['aff_iterations']))
        warped = warp_jhu_labels(ct, atlas, reg['fwdtransforms'])

    if warped.shape != ct_tensor.shape or any(
        not np.allclose(getattr(warped, field), getattr(ct, field), atol=1e-5, rtol=0)
        for field in ('origin', 'spacing', 'direction')
    ):
        raise RuntimeError('Registered atlas grid differs from the input CT grid')
    labels = aspects_labels(warped.numpy())
    if not labels.any():
        raise RuntimeError('Registration returned an empty ASPECTS mask')
    if hemisphere != 'both':
        parity = 1 if hemisphere == 'left' else 0
        labels = np.where(labels % 2 == parity, (labels + 1) // 2, 0)
    return torch.from_numpy(labels).to(device=ct_tensor.device, dtype=torch.int64)
