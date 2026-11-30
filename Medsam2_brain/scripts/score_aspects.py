"""Estimate ASPECTS from a registered JHU label map and an aligned infarct mask."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch


# The JHU label order places M6 before M5 and M4. Odd IDs are left.
REGIONS = ("C", "L", "IC", "I", "M1", "M2", "M3", "M6", "M5", "M4")


def load_aligned_tensors(atlas_path, infarct_path):
    """Load same-scan NIfTI masks as tensors in native voxel axis order (X, Y, Z)."""
    atlas_image = nib.load(atlas_path)
    infarct_image = nib.load(infarct_path)
    if len(atlas_image.shape) != 3 or atlas_image.shape != infarct_image.shape:
        raise ValueError("Atlas and infarct mask must be 3D and have the same shape.")
    if not np.allclose(atlas_image.affine, infarct_image.affine, atol=1e-4, rtol=0):
        raise ValueError("Atlas and infarct affines differ. Align the mask to the CT grid first.")

    labels = np.asarray(atlas_image.dataobj)
    lesion = np.asarray(infarct_image.dataobj)
    if not np.isin(labels, np.arange(21)).all():
        raise ValueError("Expected JHU ASPECTS-only labels 0 through 20.")
    if not np.isin(lesion, (0, 1)).all():
        raise ValueError("Expected a binary infarct mask with values 0 and 1.")

    atlas = torch.from_numpy(labels.astype(np.int64))
    infarct = torch.from_numpy(lesion == 1)
    return atlas, infarct


def score_tensors(atlas, infarct, threshold_percent):
    """Score aligned torch.int64 atlas and torch.bool infarct tensors."""
    if atlas.ndim != 3 or atlas.shape != infarct.shape or atlas.numel() == 0:
        raise ValueError("Expected nonempty, aligned 3D tensors with identical shapes.")
    if atlas.dtype != torch.int64 or infarct.dtype != torch.bool:
        raise ValueError("Expected torch.int64 atlas labels and a torch.bool infarct mask.")
    if atlas.device != infarct.device:
        raise ValueError("Both tensors must be on the same device.")
    if atlas.min().item() < 0 or atlas.max().item() > 20:
        raise ValueError("Expected JHU ASPECTS-only labels 0 through 20.")
    if not 0 <= threshold_percent < 100:
        raise ValueError("Threshold must be at least 0 and less than 100 percent.")

    # Restricting the atlas to positive infarct voxels gives one intersection count per label.
    region_counts = torch.bincount(atlas.reshape(-1), minlength=21).tolist()
    overlap_counts = torch.bincount(atlas[infarct], minlength=21).tolist()
    result = {
        "shape": list(atlas.shape),
        "threshold_percent": threshold_percent,
        "threshold_comparison": ">",
        "infarct_voxels_outside_aspects": overlap_counts[0],
        "hemispheres": {},
    }
    for side, first_id in (("left", 1), ("right", 2)):
        regions = {}
        for label_id, name in zip(range(first_id, 21, 2), REGIONS):
            total = region_counts[label_id]
            overlap = overlap_counts[label_id]
            percent = 100 * overlap / total if total else None
            regions[name] = {
                "label_id": label_id,
                "region_voxels": total,
                "overlap_voxels": overlap,
                "overlap_percent": percent,
                "affected": percent > threshold_percent if total else None,
            }

        missing = [name for name, region in regions.items() if region["affected"] is None]
        affected = [name for name, region in regions.items() if region["affected"] is True]
        result["hemispheres"][side] = {
            "estimated_aspects": None if missing else len(REGIONS) - len(affected),
            "missing_regions": missing,
            "affected_regions": affected,
            "regions": regions,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, required=True, help="Registered aspects_on_ct.nii.gz")
    parser.add_argument("--infarct", type=Path, required=True, help="Binary NIfTI on the same CT grid")
    parser.add_argument(
        "--threshold-percent", type=float, required=True,
        help="Flag overlap strictly above this percentage. Use 0 for an any-overlap baseline.",
    )
    args = parser.parse_args()
    try:
        atlas, infarct = load_aligned_tensors(args.atlas, args.infarct)
        result = score_tensors(atlas, infarct, args.threshold_percent)
    except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
        parser.error(str(error))

    result["atlas_path"] = str(args.atlas.resolve())
    result["infarct_path"] = str(args.infarct.resolve())
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
