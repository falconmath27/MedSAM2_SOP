# JHU ASPECTS registration

## CT tensor input

From the repository root, call `segment_aspects` with a 3D PyTorch tensor of
CT Hounsfield units in `(X, Y, Z)` voxel order and its 4×4 voxel-to-RAS affine
in millimetres. For a CT already loaded with NiBabel:

```python
import numpy as np
import torch
from Medsam2_brain.src.aspects_segmentation import segment_aspects

ct_tensor = torch.from_numpy(ct_image.get_fdata(dtype=np.float32))
mask = segment_aspects(ct_tensor, ct_image.affine)
```

The function uses the configured JHU atlas and affine registration and returns a
`torch.int64` mask with the shape, axis order, and device of `ct_tensor`. A
`(512, 512, 40)` CT returns a `(512, 512, 40)` mask. The default keeps JHU IDs
`1–20` across both hemispheres, suitable for `score_tensors` with an aligned
binary infarct tensor. Use `hemisphere="left"` or `hemisphere="right"` for a
single-side mask with IDs `1–10` in the table order below (`C, L, IC, I, M1,
M2, M3, M6, M5, M4`). Background is `0` in each mode.

## Run

From `Medsam2_brain`:

```powershell
.venv\Scripts\python.exe scripts/run_aspects_single_case.py
```

To process all 60 manifest patients, including reserved splits:

```powershell
.venv\Scripts\python.exe scripts/run_aspects_single_case.py --all
```

To check atlas consistency and all selected CT paths without registration:

```powershell
.venv\Scripts\python.exe scripts/run_aspects_single_case.py --all --dry-run
```

To run or retry a particular patient:

```powershell
.venv\Scripts\python.exe scripts/run_aspects_single_case.py --patient train_012
```

The batch runs sequentially and saves each patient's results under
`outputs/aspects_registration/<patient>/<timestamp>/`. The shared timestamp links
all cases to `outputs/aspects_registration/batch_<timestamp>.json`. This summary
is updated after each case and records outputs, completed methods, QC flags,
nonlinear skips and errors. A failed patient does not stop subsequent cases;
any failures produce exit code 1. Ctrl+C stops the batch; completed cases remain
saved. Rerunning creates new results rather than resuming or overwriting.

`--all` and explicit `--patient` selection permit reserved splits; split assignments
remain unchanged. These are atlas-transfer outputs, not independent evaluation
labels. The 60-path dry run passed; it does not prove image integrity or successful
registration for every patient. Only the earlier single-case result below has
been registered and visually reviewed in this task history.

Paths, patient, iteration schedules, random seed, threads and nonlinear option are
in `configs/aspects_registration.json`. Every run creates a timestamped output
directory; previous experiments and original inputs remain untouched. Without
selection arguments, the configured development patient is processed. The existing environment is
used without new dependencies. No neural network is loaded.

## Reused code and necessary changes

Task 7 already implemented CT preprocessing, template intensity normalization,
ANTs registration and original-grid checks. Its registration call was extracted
into `register_template()` so both the old Harvard pipeline and this experiment
use the same function. The ASPECTS runner imports those helpers plus the manifest,
CT-loading and checksum functions. Its specific additions are JHU source/lookup
verification, 20-region reporting, affine/SyN comparison, and visualizations.
Task 7's original 12-region prompt generation is not used here.

Old Harvard transforms are not reused: they map a different reference template.
Matching dimensions or an MNI-related name alone does not establish an identical
anatomical coordinate system. The correct JHU template is registered afresh.

## Verified source files

Under `data/ADSv1.3/data/template/`:

- `AspectsAtlas_padding.nii.gz`: categorical labels 0..21.
- `JHU_SS_b0_ss_padding.nii.gz`: corresponding skull-stripped JHU b0 reference.
- `JHU_SS_b0_padding.nii.gz`: matching full-head reference, inspected but not used.
- `Aspects_Lookup_Volume_df.csv`: source names and volumes.

All three inspected NIfTI files have shape **192 × 224 × 192**, spacing **1 mm
isotropic**, LAS voxel orientation, and the same voxel-to-RAS affine:

```text
-1  0  0   96
 0  1  0 -112
 0  0  1  -96
 0  0  0    1
```

ADS `codes/ADS_bin.py` loads the skull-stripped b0 reference for its MNI mapping.
`ADS_frontEndIO.py` loads this ASPECTS atlas and lookup. In
`ADS_RadiologicalReport_bin.py`, `get_category_features` associates vector position
i with atlas ID i+1; ASPECTS features use the lookup in that order. Each of the
21 measured voxel counts exactly matches the corresponding CSV volume at 1 mm³.
Paired hemisphere centroids agree with anatomical left/right in RAS space.
No supplied ADS neural-network code or pickle models are executed.

| Left ID | Right ID | Territory |
|---|---|---|
| 1 | 2 | Caudate (C) |
| 3 | 4 | Lentiform (L) |
| 5 | 6 | Internal capsule (IC) |
| 7 | 8 | Insula (I) |
| 9 | 10 | M1 |
| 11 | 12 | M2 |
| 13 | 14 | M3 |
| 15 | 16 | M6 |
| 17 | 18 | M5 |
| 19 | 20 | M4 |

ID 21 is called `brain` by the supplied lookup. It is a separate categorical
background brain compartment, not an eleventh ASPECTS territory or an overlapping
whole-brain mask. The full transformed atlas preserves it. In the ASPECTS-only
output it becomes 0, meaning outside the 20 target territories. Other region IDs
are unchanged. The original source atlas is never rewritten.

## Patient and processing

`train_040` is a development patient previously used in the project. Its CT is
read from the existing manifest, resolving to the external APIS dataset. It has
256 × 256 × 24 voxels, approximately 0.9375 × 0.9375 × 6 mm spacing, and oblique
LAS orientation. Values span approximately -554 to 1541, consistent with CT HU;
background has been clipped near -100. These values are plausible, not proof
of original scanner calibration. The report records exact geometry, intensity
percentiles and SHA256. No DICOM slice continuity can be proven from NIfTI alone.

The reused CT preprocessing clips 0..80 HU and divides by 80, then suppresses
values below -5 or above 110. This emphasizes soft tissue and suppresses much of
the air/bone contribution to the multimodal registration objective. It is **not
a validated skull-stripping mask**. The b0 template is scaled between its positive
1st and 99th percentiles. Neither operation changes voxel geometry.

The fixed image is preprocessed CT; the moving image is the JHU b0 reference.
Affine registration uses Mattes mutual information (32 bins; 30% affine sampling),
with iterations 1000/500/250/100. If basic affine output checks pass, SyNOnly is
initialized with the affine transform and runs 60/40/20 iterations using Mattes
mutual information. ANTs handles NIfTI RAS-to-ITK LPS conversion; there are no
manual spatial flips. Forward transforms are applied to original categorical
labels with `genericLabel` interpolation on the original CT grid.

## Outputs and interpretation

Each timestamped run under `outputs/aspects_registration/train_040/` contains:

- `registration_report.json`: source metadata/checksums, label mapping, parameters,
  versions, per-region voxel/volume statistics, centroids and QC findings.
- `affine/` and, when generated, `nonlinear/`: transforms, normalized warped b0,
  `full_atlas_on_ct.nii.gz`, `aspects_on_ct.nii.gz`, `validation.json`,
  `overview.png`, `individual_regions.png`.
- `nonlinear/jacobian.nii.gz`: deformation Jacobian for checking folding/extremes.
- `affine_vs_nonlinear.png`: identical patient slices for comparison.

NIfTI labels retain original CT shape and affine, use unsigned integer values,
and are checked after saving. Plots reorder both CT and labels together to
canonical axes; they use neurological display, physical aspect ratios and
direction labels. Oblique acquired planes are not resampled into true orthogonal
world planes. The visibly coarse coronal/sagittal sampling reflects the CT's
6 mm slice spacing.

Registration metric values, label presence, hemisphere ordering, Jacobians and
visual inspection are quality checks, **not segmentation accuracy measurements**.
No independent reference segmentation is available, so no Dice/IoU/Hausdorff
accuracy is claimed. Nonlinear registration is an experiment, not automatically
the preferred segmentation. Region volume plausibility has no validated
population threshold in this implementation; counts are reported for review.

References: [JHU ADS paper](https://www.nature.com/articles/s41598-023-30242-6),
[ANTsPy registration documentation](https://antspy.readthedocs.io/en/latest/api/ants.registration.html).
Retain the ADS package's JHU Academic Software License with its atlas assets.

## Executed result — 2026-11-13

Run directory: `outputs/aspects_registration/train_040/20261113T054512544088Z/`.
Both registration methods completed and saved all 20 target labels with the
original CT grid. No empty regions, reversed paired centroids or image-boundary
contacts were detected. Original CT checksum was unchanged.

| Measurement | Affine | Nonlinear |
|---|---:|---:|
| Present target regions | 20/20 | 20/20 |
| Negative mutual information | -0.361408 | -0.379315 |
| Individual region volume range (mL) | 2.742–27.380 | 2.658–28.382 |

The nonlinear objective improved modestly. Its deformation-only Jacobian in the
transferred atlas support ranges from 0.501 to 1.721; no nonpositive values were
found there. This excludes the global affine scaling and does not establish
anatomical correctness or rule out every deformation artifact.

Visual review covered the affine overview, the matched affine/nonlinear comparison,
and all 20 nonlinear region key slices. The maps show bilateral deep structures
and cortical territories in broadly appropriate locations without gross mirroring.
Some peripheral labels reach or slightly overlap the bright skull boundary; local
cortical fit is not fully resolved. Small caudate components and the precise
internal-capsule/insula boundaries need expert review. Coronal and sagittal views
are coarse because of the acquired 6 mm slices. Nonlinear changes are modest;
the images do not establish that it is anatomically more accurate than affine.

**Conclusion:** the single-case transfer and technical checks succeeded, but the
outputs remain research parcellations requiring anatomical review. Neither output
is designated a clinically validated or demonstrably superior segmentation.
