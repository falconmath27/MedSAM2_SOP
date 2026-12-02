# Brain CT segmentation and ASPECTS scoring

This study project uses 3D non-contrast brain CT scans from the APIS dataset. The current workflow maps the ten ASPECTS territories in each hemisphere onto a patient's CT, then estimates an ASPECTS score from an aligned infarct mask. The main code is in [`Medsam2_brain/`](Medsam2_brain/README.md).

## How the project evolved

1. **Organized the APIS scans.** Built a manifest for 60 cases with CT and ADC-MRI paths, scan geometry checks, and patient-level development and evaluation splits.
2. **Built a 12-region anatomy experiment.** Combined MNI152 and Harvard–Oxford atlas data, generated MRI-derived reference masks, encoded CT slices with multiple intensity windows, and used CT atlas registration to generate box prompts for 3D MedSAM2.
3. **Mapped the actual ASPECTS territories.** Reused the registration code with the Johns Hopkins ADS atlas and its matching template. The file-based runner aligns the template to the CT, optionally refines the alignment with a nonlinear registration, and transfers the region labels back onto the original CT grid. It produces overlays, region statistics, and quality checks. This workflow uses atlas registration directly.
4. **Added tensor input and overlap scoring.** `segment_aspects()` accepts a CT tensor and its spatial affine, then returns a same-shaped label tensor. The scoring code measures how much of each region overlaps a supplied binary infarct mask and estimates a score out of 10 for each hemisphere.

## Run the ASPECTS workflow

### Set up the inputs

Use the Python environment in `Medsam2_brain/.venv`. For a fresh setup on Windows, the [environment script](Medsam2_brain/scripts/setup_environment.ps1) uses `uv` and installs the imaging dependencies and CUDA PyTorch for the broader MedSAM2 project. ASPECTS registration itself runs on the CPU. See the [environment notes](Medsam2_brain/README.md#start) for setup details.

The APIS scans are supplied separately. Put them in `Medsam2_brain/APIS_Dataset/` or pass `--data-root` when building the manifest. The [registration config](Medsam2_brain/configs/aspects_registration.json) lists the required JHU template, label atlas, and lookup CSV. By default they go under `Medsam2_brain/data/ADSv1.3/data/template/`. See the [atlas notes](Medsam2_brain/ASPECTS_REGISTRATION.md#verified-source-files) for the exact filenames.

### Register one CT

From the repository root in PowerShell, run:

```powershell
cd Medsam2_brain
.venv\Scripts\python.exe scripts/1_patient_manifests.py
.venv\Scripts\python.exe scripts/run_aspects_single_case.py --patient train_040
```

Use `--all --dry-run` in place of `--patient train_040` to check every manifest input path, or `--all` to run registration for every case. Each run writes to `outputs/aspects_registration/<patient>/<timestamp>/` inside `Medsam2_brain`. Look in `affine/` or `nonlinear/` for `aspects_on_ct.nii.gz`, `overview.png`, and `validation.json`. The batch summary is at `outputs/aspects_registration/batch_<timestamp>.json`.

### Score an infarct mask

From `Medsam2_brain`, substitute the two paths below. The infarct mask must contain values `0` and `1` and share the registered atlas's CT grid, including its shape and affine.

```powershell
.venv\Scripts\python.exe scripts/score_aspects.py --atlas "path\to\aspects_on_ct.nii.gz" --infarct "path\to\infarct_mask.nii.gz" --threshold-percent 0
```

The script prints a JSON report with overlap counts, overlap percentages, and the estimated score for each hemisphere. A `0` threshold counts any overlap and is used as a testing baseline. Scoring thresholds and anatomical accuracy still need validation against expert annotations.

### Use PyTorch tensors directly

From Python at the repository root, use an existing 3D `ct_tensor` in `(X, Y, Z)` order with Hounsfield-unit values and its 4×4 voxel-to-RAS affine in millimetres:

```python
from Medsam2_brain.src.aspects_segmentation import segment_aspects
from Medsam2_brain.scripts.score_aspects import score_tensors

atlas_mask = segment_aspects(ct_tensor, ct_affine)
result = score_tensors(atlas_mask, infarct_tensor, threshold_percent=0)
```

`atlas_mask` keeps the CT shape and uses `0` for background and labels `1–20` across both sides. `infarct_tensor` is a boolean mask aligned to the same CT grid and on the same device. For a standalone mask with ten labels, call `segment_aspects(ct_tensor, ct_affine, hemisphere="left")` or use `"right"`. These options remap the selected side to `1–10`. Pass the default bilateral mask to `score_tensors()` so it can interpret the original labels.

## Find the code

| File or folder | What it contains |
| --- | --- |
| [`scripts/1_patient_manifests.py`](Medsam2_brain/scripts/1_patient_manifests.py) | Scans the APIS folders and writes `data/manifests/patients.json`. |
| [`scripts/run_aspects_single_case.py`](Medsam2_brain/scripts/run_aspects_single_case.py) | Runs JHU atlas registration for a single case or a batch. |
| [`src/aspects_segmentation.py`](Medsam2_brain/src/aspects_segmentation.py) | Exposes `segment_aspects()` for CT tensors. |
| [`scripts/score_aspects.py`](Medsam2_brain/scripts/score_aspects.py) | Computes regional overlap and scores from NIfTI files or tensors. |
| [`src/task4` through `task8`](Medsam2_brain/src/) | Builds the earlier anatomy atlas, generates MRI-derived references, prepares CT windows and prompts, and runs MedSAM2. |
| [`pipeline_medsam2/`](pipeline_medsam2/README.md) and [`pipeline_medsam2_3d/`](pipeline_medsam2_3d/Guide.md) | Earlier knee CT pipelines for slice-by-slice and multi-view 3D bone segmentation, with their own run instructions. The first folder also contains the MedSAM2 source used by the brain anatomy experiment. |

## Run the earlier 12-region experiment

With the APIS manifest, the atlas sources in `data/atlas_sources_3d/`, and the MedSAM2 checkpoint in place, run these from `Medsam2_brain`:

```powershell
.venv\Scripts\python.exe src/task4_build_12region_atlas.py
.venv\Scripts\python.exe src/task5_generate_mri_references.py --patient-id train_040
.venv\Scripts\python.exe src/task6_multiwindow_ct_encoder.py --patient train_040
.venv\Scripts\python.exe src/task7_prompt_generators.py --patient train_040
.venv\Scripts\python.exe src/task8_medsam2_3d_inference.py --patient train_040
```

Task 5 produces MRI-derived references for evaluation. Tasks 6–8 form the CT-only inference path, with predictions in `outputs/predictions_modeA_atlas_medsam2/`. See the [implementation notes](Medsam2_brain/IMPLEMENTATION.md) and [atlas source specification](Medsam2_brain/Refer.md) for more detail.
