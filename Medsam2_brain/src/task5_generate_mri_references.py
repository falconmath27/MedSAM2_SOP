"""Task 5 — Generate atlas-derived MRI evaluation references on original CT grids.

From the Medsam2_brain project root, after Tasks 2 and 4:

    python src/step2_generate_mri_references.py --list-development
    python src/step2_generate_mri_references.py
    python src/step2_generate_mri_references.py --all-development
    python src/step2_generate_mri_references.py --patient-id train_000 --allow-reserved

Inputs (never modified):
    data/manifests/patients.json
    data/master_atlas_3d/mni_template_1mm.nii.gz
    data/master_atlas_3d/anatomy_12regions_atlas.nii.gz

Outputs (per patient):
    data/silver_standard_mri_gt/<patient_id>/anatomy_reference_on_ct.nii.gz
    data/silver_standard_mri_gt/<patient_id>/anatomy_reference_on_adc.nii.gz
    data/silver_standard_mri_gt/<patient_id>/transforms/*
    data/silver_standard_mri_gt/<patient_id>/previews/*
    data/silver_standard_mri_gt/<patient_id>/qc_report.json

Uses atlas -> ADC SyN registration and, if needed, ADC -> CT rigid
registration. ONLY atlas-derived labels are generated. There are NO lesion labels.

CAUTION: These are *silver-standard* anatomical references, NOT expert ground
truth. Neither matching image headers nor automated registration metrics prove
anatomical correctness. Review QC overlays before using a patient for evaluation.
The atlas used here is also the source of CT-only prompts in Task 7; this
creates shared-atlas bias in any subsequent benchmark.

Python dependencies: numpy, nibabel, scipy, matplotlib, antspyx (import ants).
Optional: ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS environment variable.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "manifests" / "patients.json"
DEFAULT_ATLAS_DIR = ROOT / "data" / "master_atlas_3d"
DEFAULT_OUTPUT = ROOT / "data" / "silver_standard_mri_gt"

REGIONS = {
    1: "Left precentral gyrus", 2: "Right precentral gyrus",
    3: "Left insular cortex", 4: "Right insular cortex",
    5: "Left caudate", 6: "Right caudate",
    7: "Left lentiform (putamen + pallidum)",
    8: "Right lentiform (putamen + pallidum)",
    9: "Left thalamus", 10: "Right thalamus",
    11: "Left lateral ventricle", 12: "Right lateral ventricle",
}

COLORS = [
    "#d65057", "#f29a9d", "#df9237", "#f0d491", "#44a186", "#90d2b8",
    "#527dd2", "#a2b5e6", "#8c68c6", "#bba6e1", "#3185ad", "#82c6de",
]


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_patient_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"Unsafe patient_id: {value!r}")
    return value


def load_manifest(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Task 2 manifest not found: {path}")
    m = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(m.get("patients"), list):
        raise ValueError("Invalid manifest: expected 'patients' list")
    ids = [p.get("patient_id") for p in m["patients"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Manifest contains duplicate patient IDs")
    return m


def select_patients(manifest: dict, patient_id: str | None,
                    all_development: bool, allow_reserved: bool) -> list[dict]:
    patients = manifest["patients"]
    if patient_id:
        matches = [p for p in patients if p["patient_id"] == patient_id]
        if not matches:
            raise ValueError(f"Patient {patient_id!r} is not in the Task 2 manifest")
        p = matches[0]
        if p.get("split") != "development" and not allow_reserved:
            raise ValueError(
                f"{patient_id} belongs to split={p.get('split')!r}. Use a development "
                "patient to tune registrations, or explicitly pass --allow-reserved "
                "only when the method and settings are frozen."
            )
        selection = [p]
    else:
        dev = sorted((p for p in patients if p.get("split") == "development"),
                     key=lambda p: p["patient_id"])
        if not dev:
            raise ValueError("No development patients in manifest")
        selection = dev if all_development else dev[:1]
    for p in selection:
        safe_patient_id(str(p["patient_id"]))
        if p.get("issues") or p.get("status") == "needs_attention":
            raise ValueError(f"{p['patient_id']}: Task 2 issues must be resolved first: {p.get('issues')}")
        for kind in ("ncct", "adc"):
            info = p.get(kind)
            if not isinstance(info, dict) or not info.get("valid") or not info.get("path"):
                raise ValueError(f"{p['patient_id']}: missing validated {kind} scan")
            if not Path(info["path"]).is_file():
                raise FileNotFoundError(f"{p['patient_id']}: {kind} scan not found: {info['path']}")
    return selection


def validate_atlas(template_path: Path, atlas_path: Path):
    import nibabel as nib

    if not template_path.is_file() or not atlas_path.is_file():
        raise FileNotFoundError("Task 4 files missing from data/master_atlas_3d/")
    mni = nib.load(str(template_path))
    atlas = nib.load(str(atlas_path))
    if len(mni.shape) != 3 or mni.shape != atlas.shape:
        raise ValueError("MNI template and 12-region atlas must be matching 3D volumes")
    if not np.allclose(mni.affine, atlas.affine, rtol=0, atol=1e-4):
        raise ValueError("MNI and atlas affine matrices differ")
    arr = np.asarray(atlas.dataobj)
    if not np.isfinite(arr).all() or not np.allclose(arr, np.rint(arr), atol=1e-5):
        raise ValueError("Master atlas must have finite integer labels")
    unique = set(np.unique(arr).astype(int).tolist())
    if unique != set(range(13)):
        raise ValueError(f"Expected all Task 4 atlas labels 0..12, got {sorted(unique)}")
    return mni, atlas


def check_ct_adc_grid(ct_img, adc_img, tolerance_mm: float = 0.5) -> dict:
    """Physical coordinate agreement of corresponding voxels (NOT anatomical QC)."""
    import nibabel as nib

    same_shape = ct_img.shape == adc_img.shape
    result = {"same_shape": bool(same_shape), "max_corresponding_corner_delta_mm": None,
              "header_grid_close": False,
              "caution": "Matching headers cannot establish anatomical CT/ADC alignment"}
    if not same_shape:
        return result
    shape = ct_img.shape
    corners = np.asarray([
        (i, j, k) for i in (0, shape[0] - 1)
        for j in (0, shape[1] - 1) for k in (0, shape[2] - 1)
    ], dtype=float)
    ct_world = nib.affines.apply_affine(ct_img.affine, corners)
    adc_world = nib.affines.apply_affine(adc_img.affine, corners)
    max_delta = float(np.max(np.linalg.norm(ct_world - adc_world, axis=1)))
    result.update({"max_corresponding_corner_delta_mm": round(max_delta, 5),
                   "header_grid_close": bool(max_delta <= tolerance_mm)})
    return result


def prepare_for_registration(img, modality: str):
    """Create float32 images with unchanged ANTs physical metadata.

    This is intensity preparation only; no changes to the original NIfTI files.
    Contrast differences between T1-MNI, ADC, and CT are handled via Mattes MI.
    """
    arr = img.numpy().astype(np.float32)
    if modality == "ct":
        # Restrict the contribution of air and dense bone for ADC -> CT registration.
        prepared = np.clip(arr, 0.0, 100.0) / 100.0
        prepared[(arr < 0) | ~np.isfinite(arr)] = 0
    else:
        foreground = (arr > 0) & np.isfinite(arr)
        if np.count_nonzero(foreground) < 100:
            raise ValueError(f"{modality}: insufficient positive-valued voxels for registration")
        lo, hi = np.percentile(arr[foreground], [1, 99])
        if hi <= lo:
            raise ValueError(f"{modality}: no useful intensity range")
        prepared = np.clip((arr - lo) / (hi - lo), 0, 1)
        prepared[~foreground] = 0
    return img.new_image_like(prepared.astype(np.float32))


def validated_label_array(image, expected_shape, where: str) -> np.ndarray:
    arr = np.asarray(image.dataobj, dtype=np.float32)
    if arr.shape != tuple(expected_shape):
        raise ValueError(f"{where}: shape {arr.shape} differs from required {expected_shape}")
    if not np.isfinite(arr).all() or not np.allclose(arr, np.rint(arr), atol=1e-3):
        raise ValueError(f"{where}: labels have nonfinite or non-integer values")
    rounded = np.rint(arr)
    if rounded.min() < 0 or rounded.max() > 12:
        raise ValueError(f"{where}: labels outside 0..12")
    return rounded.astype(np.uint8)


def save_on_original_ct_grid(label_image, ct_img, output_path: Path) -> np.ndarray:
    """Final nearest-neighbor sampling plus exact original CT geometry."""
    import nibabel as nib
    from nibabel.processing import resample_from_to

    warped = resample_from_to(label_image, (ct_img.shape, ct_img.affine),
                              order=0, mode="constant", cval=0)
    labels = validated_label_array(warped, ct_img.shape, "CT-grid output")
    header = ct_img.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1.0, 0.0)
    final = nib.Nifti1Image(labels, ct_img.affine.copy(), header=header)
    nib.save(final, str(output_path))
    reread = nib.load(str(output_path))
    if reread.shape != ct_img.shape or not np.allclose(reread.affine, ct_img.affine, rtol=0, atol=1e-3):
        raise ValueError("Saved reference does not retain original CT grid/affine")
    if not np.array_equal(np.asarray(reread.dataobj), labels):
        raise ValueError("Saved reference labels differ from computed labels")
    return labels


def label_statistics(label_data: np.ndarray, ct_img) -> tuple[list[dict], list[str]]:
    import nibabel as nib

    counts = np.bincount(label_data.ravel(), minlength=13)
    mm3 = float(abs(np.linalg.det(ct_img.affine[:3, :3])))
    out, warnings = [], []
    means = {}
    for label_id in range(1, 13):
        c = int(counts[label_id])
        item = {"label_id": label_id, "name": REGIONS[label_id], "voxel_count": c,
                "volume_mm3": round(c * mm3, 2)}
        if c:
            idx = np.argwhere(label_data == label_id)
            center = nib.affines.apply_affine(ct_img.affine, idx.mean(axis=0))
            means[label_id] = center
            item["centroid_RAS_mm"] = [round(float(x), 2) for x in center]
        else:
            item["centroid_RAS_mm"] = None
            warnings.append(f"MISSING REGION: {label_id} {REGIONS[label_id]}")
        out.append(item)
    for left in range(1, 13, 2):
        right = left + 1
        # Patient-space world RAS X is anatomically directed, but its zero
        # coordinate need not be at the patient's brain midline.
        if left in means and right in means and means[left][0] >= means[right][0]:
            warnings.append(f"Unexpected hemisphere order: labels {left}/{right}; check orientation")
    if np.count_nonzero(counts[1:]) == 0:
        warnings.append("All selected anatomical regions are absent")
    if sum(counts[1:]) / label_data.size < 0.001:
        warnings.append("Very few labeled voxels: atlas may be outside brain FOV")
    return out, warnings


def save_previews(ct_path: Path, adc_ct_path: Path, label_path: Path, output: Path) -> list[str]:
    """Visual QC only, displayed in canonical RAS+ axes to avoid flip confusion."""
    import nibabel as nib
    from nibabel.processing import resample_from_to

    ct_img = nib.as_closest_canonical(nib.load(str(ct_path)))
    labels_img = nib.as_closest_canonical(nib.load(str(label_path)))
    adc_img = nib.as_closest_canonical(nib.load(str(adc_ct_path)))
    # Explicitly ensure all preview arrays refer to the same physical grid.
    labels_img = resample_from_to(labels_img, (ct_img.shape, ct_img.affine), order=0)
    adc_img = resample_from_to(adc_img, (ct_img.shape, ct_img.affine), order=1)
    ct = np.asarray(ct_img.dataobj, dtype=np.float32)
    labels = np.asarray(labels_img.dataobj, dtype=np.uint8)
    adc = np.asarray(adc_img.dataobj, dtype=np.float32)
    ctc = np.clip(ct, 0, 80)
    foreground = adc[(adc > 0) & np.isfinite(adc)]
    lo, hi = np.percentile(foreground, [3, 98]) if foreground.size else (0.0, 1.0)
    if hi <= lo:
        hi = lo + 1
    adc_scaled = np.clip((adc - lo) / (hi - lo), 0, 1)
    adc_scaled[adc <= 0] = 0

    cmap = ListedColormap(["#000000", *COLORS])
    norm = BoundaryNorm(np.arange(-0.5, 13.5), cmap.N)
    mid = tuple(int(s // 2) for s in ct.shape)
    views = [
        ("Axial", (slice(None), slice(None), mid[2])),
        ("Coronal", (slice(None), mid[1], slice(None))),
        ("Sagittal", (mid[0], slice(None), slice(None))),
    ]
    output.mkdir(parents=True, exist_ok=True)
    written = []
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    for row, (name, sl) in enumerate(views):
        bg, ad, la = (vol[sl].T for vol in (ctc, adc_scaled, labels))
        axes[row, 0].imshow(bg, cmap="gray", origin="lower", vmin=0, vmax=80)
        axes[row, 1].imshow(ad, cmap="gray", origin="lower", vmin=0, vmax=1)
        axes[row, 2].imshow(bg, cmap="gray", origin="lower", vmin=0, vmax=80)
        axes[row, 2].imshow(np.ma.masked_equal(la, 0), cmap=cmap, norm=norm,
                             alpha=0.60, origin="lower", interpolation="nearest")
        for j, col in enumerate(("CT", "ADC on CT", "CT + 12-label reference")):
            axes[row, j].set_title(f"{name} | {col}", fontsize=10)
            axes[row, j].axis("off")
    fig.suptitle("Task 5: header alignment is NOT proof; review registration and anatomy")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fname = output / "ct_adc_reference_3planes.png"
    fig.savefig(fname, dpi=140)
    plt.close(fig)
    written.append(str(fname))

    fig, axes = plt.subplots(3, 4, figsize=(15, 11))
    for label_id, ax in zip(range(1, 13), axes.ravel()):
        mask = labels == label_id
        if mask.any():
            z = int(np.argmax(np.count_nonzero(mask, axis=(0, 1))))
            ax.imshow(ctc[:, :, z].T, cmap="gray", origin="lower", vmin=0, vmax=80)
            overlay = np.ma.masked_where(~mask[:, :, z].T, mask[:, :, z].T)
            ax.imshow(overlay, cmap=cmap, norm=norm, alpha=0.75,
                      origin="lower", interpolation="nearest")
        else:
            ax.text(0.5, 0.5, "MISSING", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"{label_id}: {REGIONS[label_id]}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Each anatomy: axial slice with largest labeled area — MANUAL REVIEW REQUIRED")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fname = output / "all_12_regions_axial.png"
    fig.savefig(fname, dpi=140)
    plt.close(fig)
    written.append(str(fname))
    return written


def save_mni_to_adc_preview(adc_path: Path, warped_mni_path: Path,
                            adc_labels_path: Path, output: Path) -> str:
    """QC of the atlas-to-ADC registration, independent of CT alignment."""
    import nibabel as nib
    from nibabel.processing import resample_from_to

    adc_img = nib.as_closest_canonical(nib.load(str(adc_path)))
    warped = nib.as_closest_canonical(nib.load(str(warped_mni_path)))
    label_img = nib.as_closest_canonical(nib.load(str(adc_labels_path)))
    warped = resample_from_to(warped, (adc_img.shape, adc_img.affine), order=1)
    label_img = resample_from_to(label_img, (adc_img.shape, adc_img.affine), order=0)
    a = np.asarray(adc_img.dataobj, dtype=np.float32)
    w = np.asarray(warped.dataobj, dtype=np.float32)
    l = np.asarray(label_img.dataobj, dtype=np.uint8)
    z = int(np.argmax(np.count_nonzero(l > 0, axis=(0, 1))))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, vol, label in zip(axes[:2], (a, w), ("Patient ADC", "MNI template registered to ADC")):
        sl = vol[:, :, z].T
        nz = sl[np.isfinite(sl) & (sl > 0)]
        lo, hi = np.percentile(nz, [2, 98]) if nz.size else (0, 1)
        ax.imshow(sl, cmap="gray", origin="lower", vmin=lo, vmax=max(hi, lo + 1))
        ax.set_title(label)
        ax.axis("off")
    aa = a[:, :, z].T
    nz = aa[aa > 0]
    lo, hi = np.percentile(nz, [2, 98]) if nz.size else (0, 1)
    axes[2].imshow(aa, cmap="gray", origin="lower", vmin=lo, vmax=max(hi, lo + 1))
    cmap = ListedColormap(["#000000", *COLORS])
    norm = BoundaryNorm(np.arange(-0.5, 13.5), cmap.N)
    axes[2].imshow(np.ma.masked_equal(l[:, :, z].T, 0), cmap=cmap, norm=norm,
                   alpha=0.65, origin="lower", interpolation="nearest")
    axes[2].set_title("ADC + warped region labels")
    axes[2].axis("off")
    fig.suptitle("Atlas -> ADC: inspect anatomical registration (not proof of accuracy)")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)
    return str(output)


def run_patient(patient: dict, mni_path: Path, atlas_path: Path,
                output_root: Path, adc_ct_method: str, overwrite: bool,
                threads: int, atlas_transform: str) -> Path:
    import ants
    import nibabel as nib
    from nibabel.processing import resample_from_to

    pid = safe_patient_id(str(patient["patient_id"]))
    ct_path = Path(patient["ncct"]["path"])
    adc_path = Path(patient["adc"]["path"])
    ct_nib, adc_nib = nib.load(str(ct_path)), nib.load(str(adc_path))
    if len(ct_nib.shape) != 3 or len(adc_nib.shape) != 3:
        raise ValueError("CT and ADC must be 3D")
    for img, name in ((ct_nib, "CT"), (adc_nib, "ADC")):
        if not np.isfinite(img.affine).all() or abs(np.linalg.det(img.affine[:3, :3])) < 1e-8:
            raise ValueError(f"{name}: invalid geometry")

    case_dir = output_root / pid
    if case_dir.exists() and any(case_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"{case_dir} already contains files; use --overwrite to rebuild")
    case_dir.mkdir(parents=True, exist_ok=True)
    transforms_dir = case_dir / "transforms"
    transforms_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = case_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    qc = {"patient_id": pid, "created_utc": now_utc(),
          "reference_type": "silver-standard atlas-derived anatomy, NOT expert ground truth",
          "status": "registration_running", "split": patient.get("split"),
          "inputs": {"ct": str(ct_path), "adc": str(adc_path),
                     "mni_template": str(mni_path), "atlas": str(atlas_path)},
          "registration": {}, "warnings": [], "manual_review_complete": False,
          "shared_atlas_caution": "Atlas-derived references share the Task 7 atlas source; evaluation is not independent expert ground truth."}
    report_path = case_dir / "qc_report.json"
    def write_report():
        report_path.write_text(json.dumps(qc, indent=2, allow_nan=False), encoding="utf-8")
    write_report()
    try:
        grid_check = check_ct_adc_grid(ct_nib, adc_nib)
        qc["ct_adc_geometry"] = grid_check
        if adc_ct_method == "auto":
            chosen = "header" if grid_check["header_grid_close"] else "rigid"
        else:
            chosen = adc_ct_method
        if chosen == "header" and not grid_check["header_grid_close"]:
            raise ValueError("CT/ADC headers not on matching grids. Use --adc-ct-method rigid and inspect QC.")
        if chosen == "header":
            qc["warnings"].append("CT/ADC use header alignment only; inspect anatomy for subtle mismatch")
        print(f"  [{pid}] MNI -> ADC registration ({atlas_transform}, Mattes MI) ...", flush=True)
        mni_ants = ants.image_read(str(mni_path)).clone("float")
        atlas_ants = ants.image_read(str(atlas_path)).clone("float")
        adc_ants = ants.image_read(str(adc_path)).clone("float")
        ct_ants = ants.image_read(str(ct_path)).clone("float")
        mni_prepared = prepare_for_registration(mni_ants, "mni")
        adc_prepared = prepare_for_registration(adc_ants, "adc")
        reg = ants.registration(
            fixed=adc_prepared, moving=mni_prepared, type_of_transform=atlas_transform,
            outprefix=str(transforms_dir / "mni_to_adc_"),
            aff_metric="mattes", syn_metric="mattes",
            verbose=False,
        )
        # Retain the moving MNI image after registration for independent QC.
        warped_mni_path = case_dir / "mni_template_registered_to_adc.nii.gz"
        ants.image_write(reg["warpedmovout"], str(warped_mni_path))
        mni_to_adc = [str(p) for p in reg["fwdtransforms"]]
        for t in mni_to_adc:
            if not Path(t).exists():
                raise FileNotFoundError(f"Missing ANTs transform: {t}")
        qc["registration"]["mni_to_adc"] = {
            "type": atlas_transform, "metric": "Mattes mutual information",
            "fwdtransforms_in_ANTs_order": mni_to_adc,
            "note": "Moving MNI -> fixed ADC, not directly MNI -> CT"}
        ref_adc = ants.apply_transforms(
            fixed=adc_ants, moving=atlas_ants,
            transformlist=mni_to_adc, interpolator="genericLabel")
        ref_adc_path = case_dir / "anatomy_reference_on_adc.nii.gz"
        ants.image_write(ref_adc, str(ref_adc_path))
        # Validate via NIfTI, avoiding treating floating label values as continuous.
        adc_label_nib = nib.load(str(ref_adc_path))
        adc_label_data = validated_label_array(adc_label_nib, adc_nib.shape, "ADC-space label map")
        # Background value -1 occurs in APIS ADC volumes; a large fraction of
        # atlas labels landing there is a likely registration failure signal.
        adc_raw = np.asarray(adc_nib.dataobj, dtype=np.float32)
        labeled = adc_label_data > 0
        if labeled.any():
            fraction_off = float(np.mean(adc_raw[labeled] <= 0))
            qc["registration"]["mni_to_adc"]["fraction_labels_on_nonpositive_adc"] = round(fraction_off, 4)
            if fraction_off > 0.20:
                qc["warnings"].append(
                    f"Atlas->ADC QC: {fraction_off:.1%} of region labels lie on nonpositive ADC voxels; check registration"
                )

        print(f"  [{pid}] ADC -> CT strategy: {chosen}", flush=True)
        if chosen == "rigid":
            ct_prepared = prepare_for_registration(ct_ants, "ct")
            reg2 = ants.registration(
                fixed=ct_prepared, moving=adc_prepared, type_of_transform="Rigid",
                outprefix=str(transforms_dir / "adc_to_ct_"), aff_metric="mattes",
                verbose=False,
            )
            adc_to_ct = [str(p) for p in reg2["fwdtransforms"]]
            for t in adc_to_ct:
                if not Path(t).exists():
                    raise FileNotFoundError(f"Missing ADC->CT transform: {t}")
            qc["registration"]["adc_to_ct"] = {
                "type": "Rigid", "fwdtransforms_in_ANTs_order": adc_to_ct,
                "note": "Moving ADC -> fixed CT; requires anatomical QC"}
            # Apply the second stage to the already warped atlas-in-ADC labels.
            # This is equivalent to sequential composition of MNI->ADC->CT,
            # without error-prone assumptions about ANTs transform-list order.
            ct_labels_ants = ants.apply_transforms(
                fixed=ct_ants, moving=ref_adc,
                transformlist=adc_to_ct, interpolator="genericLabel")
            pregrid_path = case_dir / "labels_on_ct_before_exact_gridcheck.nii.gz"
            ants.image_write(ct_labels_ants, str(pregrid_path))
            label_source = nib.load(str(pregrid_path))
            adc_ct_ants = ants.apply_transforms(
                fixed=ct_ants, moving=adc_ants,
                transformlist=adc_to_ct, interpolator="linear")
            adc_ct_path = case_dir / "adc_on_ct_for_qc.nii.gz"
            ants.image_write(adc_ct_ants, str(adc_ct_path))
            qc["warnings"].append("ADC->CT rigid registration was estimated automatically; review its alignment")
        else:
            label_source = adc_label_nib
            adc_ct_path = case_dir / "adc_on_ct_for_qc.nii.gz"
            adc_regridded = resample_from_to(adc_nib, (ct_nib.shape, ct_nib.affine), order=1)
            nib.save(adc_regridded, str(adc_ct_path))
            qc["registration"]["adc_to_ct"] = {
                "type": "header-based physical resampling (NO optimized registration)",
                "transform_files": [], "note": "Only use if visual CT/ADC alignment is acceptable"}

        ref_ct_path = case_dir / "anatomy_reference_on_ct.nii.gz"
        label_data = save_on_original_ct_grid(label_source, ct_nib, ref_ct_path)
        stats, warnings = label_statistics(label_data, ct_nib)
        qc["regions"] = stats
        qc["warnings"].extend(warnings)
        qc["counts"] = {"nonbackground_voxels": int(np.count_nonzero(label_data)),
                        "present_region_ids": sorted(int(x) for x in np.unique(label_data) if x),
                        "missing_region_ids": [x["label_id"] for x in stats if x["voxel_count"] == 0]}
        qc["registration"]["adc_to_ct_method_selected"] = chosen
        qc["output"] = {"label_on_original_ct_grid": str(ref_ct_path),
                        "label_on_adc_grid": str(ref_adc_path)}
        if not qc["counts"]["nonbackground_voxels"]:
            raise RuntimeError("No selected regions within CT grid; reference unusable")
        if len(qc["counts"]["present_region_ids"]) < 6:
            qc["warnings"].append("Less than six anatomical regions are present; likely major registration failure")
        print(f"  [{pid}] Creating anatomical QC previews ...", flush=True)
        qc["previews"] = [save_mni_to_adc_preview(
            adc_path, warped_mni_path, ref_adc_path,
            preview_dir / "mni_to_adc_registration.png",
        )] + save_previews(ct_path, adc_ct_path, ref_ct_path, preview_dir)
        qc["status"] = "requires_manual_anatomical_review"
        qc["finished_utc"] = now_utc()
        write_report()
        return ref_ct_path
    except Exception as exc:
        qc["status"] = "failed"
        qc["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        qc["finished_utc"] = now_utc()
        write_report()
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Task 5: MNI->ADC atlas registration and CT-grid evaluation references")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--atlas-dir", type=Path, default=DEFAULT_ATLAS_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("--patient-id", help="An exact patient ID from the manifest")
    pick.add_argument("--all-development", action="store_true", help="Run all development cases (default: first one only)")
    pick.add_argument("--list-development", action="store_true", help="Print development IDs and exit")
    parser.add_argument("--allow-reserved", action="store_true", help="Permit a reserved case after parameters are frozen")
    parser.add_argument("--adc-ct-method", choices=["auto", "header", "rigid"], default="auto",
                        help="auto: use header if grid is close; otherwise rigid MI registration")
    parser.add_argument("--atlas-transform", choices=["SyN", "Affine"], default="SyN",
                        help="MNI->ADC registration (default: SyN); Affine is a diagnostic alternative")
    parser.add_argument("--threads", type=int, default=4, help="ITK worker threads; defaults to 4")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs for a patient")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be >= 1")
    # Must set BEFORE importing ANTsPy (done lazily in run_patient).
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(args.threads)
    manifest = load_manifest(args.manifest)
    if args.list_development:
        for p in sorted(manifest["patients"], key=lambda x: x["patient_id"]):
            if p.get("split") == "development":
                print(p["patient_id"])
        return 0
    patients = select_patients(manifest, args.patient_id, args.all_development, args.allow_reserved)
    mni_path = args.atlas_dir / "mni_template_1mm.nii.gz"
    atlas_path = args.atlas_dir / "anatomy_12regions_atlas.nii.gz"
    validate_atlas(mni_path, atlas_path)
    # Fail upfront if ANTsPy is absent (pip package name antspyx, import name ants).
    try:
        import ants  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("ANTsPy missing. In .venv run: python -m pip install antspyx") from exc
    print(f"[Task 5] {len(patients)} patient(s) | MNI->ADC={args.atlas_transform} | ADC->CT={args.adc_ct_method}")
    failures = 0
    for patient in patients:
        pid = patient["patient_id"]
        try:
            out = run_patient(patient, mni_path, atlas_path, args.output_root,
                              args.adc_ct_method, args.overwrite,
                              args.threads, args.atlas_transform)
            print(f"[REVIEW REQUIRED] {pid}: {out}")
        except Exception as exc:
            failures += 1
            print(f"[FAILED] {pid}: {type(exc).__name__}: {exc}", file=sys.stderr)
            traceback.print_exc(limit=3)
    if failures:
        print(f"[INCOMPLETE] {failures}/{len(patients)} patient(s) failed. Inspect qc_report.json.")
        return 1
    print("[DONE] Reference volumes created; human registration/anatomical review remains mandatory.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as e:
        print(f"[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
