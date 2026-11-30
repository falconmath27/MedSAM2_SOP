# Task 2: Anatomical Brain Segmentation — Codebase Assessment and Implementation Plan

**Date:** 2026-10-13. **Status:** Proposal awaiting review; implementation has not started.

This investigation only read repository files, inspected the local environment and image data, and consulted external documentation. This plan is the only file created or modified during this investigation. No dependencies, atlases, or models were installed/downloaded; no inference, training, or registration jobs were launched.

Evidence terminology: **Verified locally** means observed in this checkout or its active environment. **External evidence** means documented by a linked maintainer or publication, not tested here. **Recommendation** means proposed work, not existing capability.

## 1. Current Codebase Assessment

### 1.1 Architecture and project scope

**Verified locally:** This is a Python research-script repository with Jupyter notebooks, a vendored MedSAM2 package, medical image data, and generated knee-segmentation outputs. It is not an existing ASPECTS application. No project-owned anatomical brain pipeline, brain-region label schema, atlas, or ASPECTS scorer was found.

| Existing path | Observed responsibility | Consequence for Task 2 |
|---|---|---|
| [APIS_Dataset/](APIS_Dataset/) | 60 patient folders, `train_000`–`train_059`, containing NCCT, ADC, and reader-1 lesion masks | Suitable NCCT inputs, but no anatomical training/evaluation labels were found |
| [pipeline_medsam2/README.md](pipeline_medsam2/README.md) and its inference scripts | YOLO-prompted MedSAM2 knee-bone segmentation, including slice-wise and batched variants | Reusable implementation patterns, not a pretrained brain parcellator |
| [pipeline_medsam2_3d/Guide.md](pipeline_medsam2_3d/Guide.md) | Knee DICOM ingestion, slice extraction, tracking, 3D reconstruction, overlays, and binary overlap evaluation | Closest existing workflow convention for a new sibling pipeline |
| [pipeline_medsam2/MedSAM2/](pipeline_medsam2/MedSAM2/) | SAM 2/Hiera model, image/video predictors, generic medical inference examples, and training machinery | Promptable segmentation infrastructure; no ASPECTS semantic label head/configuration found |
| [SOP_GUIDE.md](SOP_GUIDE.md), sections 1.2 and 3–7 | Proposed skull stripping plus infarct segmentation, ADC/YOLO/oracle prompts, and a future `pipeline_medsam2_brain/` | Its lesion-segmentation scope overlaps Task 1. It does not implement the anatomical Task 2 requested here |
| [ResultSummary.pdf](ResultSummary.pdf), pages 9–10 and 22 | Original two-task diagram and historical APIS infarct experiments | Confirms the intended separation of infarct identification and brain anatomy |
| [readNPY_DICOM_Example.ipynb](readNPY_DICOM_Example.ipynb) | Example NumPy/DICOM slice loading and Matplotlib display; references `SampleData_CPAISD_train001/` | Educational example; the referenced sample directory was not found |

The historical PDF reports a paired NCCT/ADC 2D U-Net/nnU-Net experiment and cloud experiments with 24 GB GPU RAM. Those are documentary claims, not a verified runnable Task 1 pipeline or available cloud allocation. No matching APIS training code/checkpoint was found in the project-owned Python files/notebooks. Searches for APIS, infarct, ASPECTS, and U-Net implementations outside the vendor package did not locate them. Other datasets mentioned in the PDF are not thereby present locally.

**Scope correction:** This plan defines Task 2 independently of the earlier guide. The existing guide is intentionally not edited in this turn. Its statement that all paired masks are aligned also needs qualification in light of the data finding below.

### 1.2 Data representation, preprocessing, and visualization

- [extract_pngs.py](pipeline_medsam2_3d/extract_pngs.py), `load_dicom_hu()` at line 55, applies DICOM slope/intercept. `apply_window()` at line 64 converts CT intensities to 8-bit display values. Defaults are a **bone** window: center 400, width 1500.
- The same script assembles a volume and exports axial/coronal/sagittal PNGs. Its `orient_slice()` and `reorient_*()` functions apply explicit rotations/flips. These are knee workflow conventions, not general physical-coordinate transformations.
- [dicom_metadata.py](pipeline_medsam2_3d/dicom_metadata.py), `scan_dicom_dir()` at line 33, reads spacing/orientation/position but orders by the Z component of `ImagePositionPatient`. This is insufficient as a general oblique-series sorter; future DICOM support should order by projection onto the slice normal and check series consistency.
- [inference_medsam2_3d.py](pipeline_medsam2_3d/inference_medsam2_3d.py) uses `BoneTrack`, YOLO detections, 512 × 512 inputs, overlapping chunks, and bidirectional memory propagation. It works on slices representing a volume, not an anatomical multiclass 3D model.
- [2d_to_nifti.py](pipeline_medsam2_3d/2d_to_nifti.py), `orient_slice()` and `build_affine_from_dicom()`, rebuilds volumes. It contains manual flip settings, uses Z differences for spacing, and constructs an affine directly from DICOM LPS coordinates without an explicit LPS-to-RAS conversion in that function. **Do not reuse it unchanged for brain geometry.**
- [preview_masks.py](pipeline_medsam2_3d/preview_masks.py), `overlay_mask_on_image()` at line 71, and `preview_bbox.py` provide 2D overlays. ITK-SNAP viewing is described in the guides; a locally installed viewer was not verified.
- The vendor [medsam2_infer_3D_CT.py](pipeline_medsam2/MedSAM2/medsam2_infer_3D_CT.py) reads NIfTI with SimpleITK, processes arrays, and uses `CopyInformation()` when saving same-grid masks. It is a CT lesion example with CUDA assumptions, not an APIS anatomy implementation.
- PNG/JPEG display exports lose HU precision and spatial headers. Task 2 should use floating-point 3D NIfTI throughout computation and generate display images only for review.

### 1.3 Models, training, and evaluation already present

**Verified locally:** `pipeline_medsam2/MedSAM2/checkpoints/MedSAM2_latest.pt` exists (156,040,129 bytes). YOLO checkpoints exist under `pipeline_medsam2_3d/models/`, `weights/`, and `runs_yolo12/`, alongside `yolo12n.pt` and `yolo26n.pt`. Presence is not proof of successful loading or brain suitability; no checkpoint was deserialized during this audit.

The knee training notebooks select knee patients, create detection labels, and train Ultralytics models. The saved `yolo12_selected_patients_dataset/sagittal/data.yaml` names a single `class_0`; `runs_yolo12/exp_axial/args.yaml` records detection training. These are not caudate/internal-capsule/ASPECTS weights.

`train_yolov12n_selected_patients_v1.ipynb`, cell 15, `split_dataset()`, shuffles **augmented image files** before splitting. Do not copy this splitting strategy into anatomical training: split by patient before augmentation to avoid leakage.

[compute_nifti_iou.py](pipeline_medsam2_3d/compute_nifti_iou.py) has `maybe_align_images()`, `to_bool_array()`, `iou()`, and `side_view()`. It canonicalizes/resamples masks and evaluates binary foreground, discarding class identity via `arr > 0`. Its hemisphere split is the array midpoint. It provides neither region-specific anatomical evaluation nor validated hemisphere assignment. Saved knee IoU JSON files do not measure brain performance. No project-owned automated anatomy test suite was found.

### 1.4 Dependencies and actual hardware

Declared vendor dependencies in [setup.py](pipeline_medsam2/MedSAM2/setup.py), `REQUIRED_PACKAGES`: PyTorch ≥2.5.1, torchvision ≥0.20.1, NumPy ≥2.0.1, tqdm, hydra-core, iopath, Pillow, and SimpleITK ≥2.4.0; Python ≥3.10. Other scripts import nibabel, pydicom, SciPy, scikit-image, Ultralytics, natsort, OpenCV, and Matplotlib. Notebook training also uses Albumentations/pandas. There is no root-level locked environment covering the entire project.

| Runtime item | Verified result on this machine |
|---|---|
| OS/shell | Windows / PowerShell |
| Active Python | 3.14.3, system Python |
| Active PyTorch | `2.10.0+cpu`; `torch.version.cuda is None`; `torch.cuda.is_available()` is false |
| GPU hardware | NVIDIA GeForce RTX 3050 A Laptop GPU, 4,094 MiB VRAM; driver 572.40 |
| Host memory | Approximately 15.64 GiB total; approximately 3.7 GiB available at the sampling time |
| CPU capacity | 12 logical CPUs; processor model/physical-core count not established |
| Installed packages checked | NumPy 2.4.2, SciPy 1.18.0, torchvision 0.25.0, Matplotlib 3.11.1, Pillow 12.1.1, pypdf, psutil |
| Missing in active Python | nibabel, SimpleITK, scikit-image, pydicom, Ultralytics, hydra-core, natsort, antspyx, TotalSegmentator |
| Existing `.venv311` | Its `pyvenv.cfg` references `/usr/bin/python3.11` and the previous Linux checkout; no Windows `Scripts/python.exe` exists |
| Other runtimes | `wsl.exe` exists, but a functioning Linux distribution was not verified. Docker/Conda were not found on PATH |

These findings supersede assumptions that installed PyTorch implies working CUDA. Existing knee defaults (`medsam2_device="cuda"`, YOLO batch 128, chunk size 100) are not suitable defaults for this environment. Windows CIM hardware queries were denied; total RAM and logical CPU count were obtained with existing Python/psutil instead.

**Recommendation:** After approval, create an isolated Python 3.12 environment and pin a tested dependency set. Start on CPU, one patient at a time. GPU enablement and cloud execution are optional later tasks, not prerequisites or assumed resources.

## 2. Existing Components We Can Reuse

| Component | Reuse decision | Required adaptation |
|---|---|---|
| APIS path resolver example in `SOP_GUIDE.md` §2.2 | Turn the idea into a tested utility | Handle nested `train_000/001` paths, file/directory distinction, and `.nii`/`.nii.gz` duplicates |
| `extract_pngs.apply_window()` | Reuse its formula for previews | Brain display settings; reject zero width; preserve raw HU separately |
| SimpleITK NIfTI I/O and same-grid `CopyInformation()` in vendor CT example | Reuse the pattern | Verify physical grid; copying a header is not a substitute for spatial resampling |
| `preview_masks.overlay_mask_on_image()` | Adapt contour/color rendering | Multiclass colors, physical aspect ratio, orientation labels, all three planes |
| `compute_nifti_iou.iou()` | Reuse the overlap arithmetic | Per-label Dice/IoU, explicit empty cases, reference-grid validation, physical boundary distances |
| CLI/JSON output conventions in `run_batch_inference_and_nifti.py` | Follow the pattern | `pathlib`, relative/configurable paths, no import-time work, serial execution and per-case failures |
| MedSAM2 tensor predictor `sam2_video_predictor_npz.py` | Optional future annotation/refinement backend | Requires anatomical prompts and validation; no requirement to serialize medical volumes to JPEG |

Do not directly import the monolithic knee inference/postprocessing scripts into Task 2: several create output directories and load models at module scope. Do not reuse knee HU thresholds, bone tracks, left/right knee logic, unconditional morphology, or multiview intersection rules as anatomical region definitions.

Keep Task 2 independent of ADC availability, infarct masks, lesion detectors, and Task 1 checkpoints. Initially share file/interface conventions, not a broad repository refactor. Small tested helpers can be extracted into a common module later if both tasks actually consume them.

## 3. Precise Definition of Task 2

### 3.1 Recommended target: combined outputs, implemented incrementally

| Target | Meaning | Suitability and difficulty |
|---|---|---|
| Whole-brain extraction | A 3D mask separating the brain envelope from skull/scalp/background | Smallest useful baseline; helps registration and QC, but provides no ASPECTS territories |
| ASPECTS region mapping | Left/right C, L, IC, I, and M1–M6 | Directly relevant to integration; requires an explicit assessment protocol and region boundaries |
| Combined | A whole-brain mask plus separately identified ASPECTS regions | Recommended end state; allows each output to be tested independently |

Whole-brain parenchyma and intracranial cavity are not interchangeable. For the first milestone, define `brain_mask` as a **brain-extraction envelope**, excluding skull/scalp and retaining intracerebral pathological tissue rather than removing it by intensity. Record whether ventricular/sulcal CSF is included. Do not describe this envelope as a validated GM/WM-only or precise intracranial-cavity segmentation. Reference annotations must use the same convention.

For ASPECTS, produce **10 region identities per hemisphere**, with explicit laterality. They do not partition the entire brain: posterior circulation structures and other non-target tissue remain outside the ASPECTS map. M1–M6 are assessment territories with level-dependent boundaries, not generic frontal/parietal/temporal lobe names. Whole-lobe masks must not be renamed M1–M6. The standard region scheme and boundary ambiguity are documented in the [ASPECTS-281 study](https://www.nature.com/articles/s41597-024-03973-y).

### 3.2 Two-level mapping versus full-volume parcellation

**External evidence:** ASPECTS-281 supplies separate **2D** basal-ganglia-level (BGL) and supraganglionic-level (SGL) NCCT atlases, with NIfTI images/labels for four age bands. It is not a complete 3D ASPECTS atlas. The authors describe a localization network, but its weights and compatibility were not verified locally. [Study and usage notes](https://www.nature.com/articles/s41597-024-03973-y)

**Recommendation:** Offer a clearly named `aspects_2level` research baseline after whole-brain extraction. Initially require expert-selected BGL/SGL planes. Export a coverage mask and plane geometry so unlabeled slices cannot be mistaken for negative findings. Do not extrapolate/extrude two annotated slices through a volume and call that validated 3D anatomy.

If full-volume lesion-to-region intersection is required, add `aspects_3d` only after obtaining a genuine 3D ASPECTS label atlas or expert-defined 3D regions. An ordinary anatomical atlas can supply a starting point, but cortical territory construction remains additional work. This distinction is a scope decision for review, not a reason to block the independent whole-brain baseline.

### 3.3 Reliability on the actual NCCT scans

The local data have thick, oblique slices (details below). Small IC boundaries and adjacent deep structures are particularly vulnerable to partial volume; upsampling cannot recover missing anatomical detail. Sulcal variation, atrophy, positioning, motion, and lesion-related deformation can make both models and atlas alignment unreliable. These are reasons to measure per-region errors and expose failed/uncertain cases, not to claim anatomy cannot be estimated at all.

The ASPECTS-281 authors report observer variability in insular/M1–M6 boundaries; the stroke CT-MRI atlas study also describes difficulty validating fine anatomy on standard-resolution CT. Their results are evidence that the problem is feasible to investigate, not accuracy estimates for this APIS cohort. [ASPECTS study](https://www.nature.com/articles/s41597-024-03973-y), [CT-MRI atlas study](https://link.springer.com/article/10.1007/s00234-021-02875-9)

## 4. Comparison of Candidate Approaches

### 4.1 Approach A: pretrained segmentation models

All candidates below still require local anatomical references for meaningful accuracy evaluation. None was run in this investigation.

| Candidate | Verified external modality/output | Prerequisites and cost | Decision for this repository |
|---|---|---|---|
| **TotalSegmentator `total`, brain ROI** | CT task includes `brain`; Windows and CPU execution are documented | Separate Python environment, nnU-Net/PyTorch dependencies and downloaded weights. `--fast` trades detail for lower cost | **First automated whole-brain baseline**, because it supports this host and needs no Task 1 inputs or new training |
| **SynthStrip** | Brain extraction with CT included in its documented evaluation; binary mask, not regions | Public approximately 29 MB weights, PyTorch and `surfa`, or supported FreeSurfer/container runtime; CPU-capable | Useful alternative if the first backend performs poorly or a compatible runtime is available. Native Windows dependency compatibility remains untested |
| **TotalSegmentator `brain_structures`** | CT anatomical labels including caudate, lentiform, insula, IC; no M1–M6 and no separate hemisphere IDs in its class map | License-controlled weights; free non-commercial license request documented. High-resolution task; CPU runtime/RAM and 4 GB GPU fit unverified | Best directly relevant AI comparator for selected structures, not a complete ASPECTS solution |
| **SynthSeg with `--ct`** | Explicit CT preprocessing mode; FreeSurfer anatomical labels and optional cortical parcellation | Separate TensorFlow/FreeSurfer-compatible environment; publicly distributed models; CPU possible; outputs 1 mm isotropic geometry | Plausible anatomical comparator. Do not dismiss it as MRI-only, but do not equate its label set with ASPECTS |
| **Existing MedSAM2** | Local prompt-driven medical segmentation model; object IDs depend on supplied prompts | Existing weights; dependencies/runtime repair, prompts for each target and memory management | Reserve for assisted annotation/refinement. No verified automatic naming of ASPECTS regions or independent region prompts |

Sources for supported platforms, access, and outputs: [TotalSegmentator documentation](https://github.com/wasserth/TotalSegmentator), [class map](https://raw.githubusercontent.com/wasserth/TotalSegmentator/master/totalsegmentator/map_to_binary.py), [SynthStrip official page](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/), [SynthStrip runtime source](https://raw.githubusercontent.com/freesurfer/freesurfer/dev/mri_synthstrip/mri_synthstrip), [SynthSeg documentation](https://www.freesurfer.net/fswiki/SynthSeg), [SynthSeg models/code](https://github.com/BBillot/SynthSeg).

The upstream `brain_structures` configuration specifies 0.5 × 0.5 × 1.0 mm resampling and disallows `--fast`. Generic low-memory flags must not be assumed valid for this task. Its native labels 6/7/8/9 are caudate/lentiform/insula/IC; they would require explicit laterality assignment and restriction to the chosen ASPECTS protocol. [Task configuration](https://raw.githubusercontent.com/wasserth/TotalSegmentator/master/totalsegmentator/map_tasks_config.py), [label map](https://raw.githubusercontent.com/wasserth/TotalSegmentator/master/totalsegmentator/map_to_binary.py)

A union of arbitrary `brain_structures` outputs is not automatically a valid brain mask; that task includes non-parenchymal structures. SynthSeg also requires its label dictionary to be checked before mapping any structure. Its CT mode clips HU values and its output grid differs from most local scans. [SynthSeg usage](https://www.freesurfer.net/fswiki/SynthSeg)

**Fine-tuning:** Not presently justified. APIS lesion masks cannot supervise anatomy. Meaningful supervised adaptation needs NCCT with expert anatomical masks under a fixed label protocol and a held-out patient set. Later, small 2D/2.5D models or limited-layer adaptation could be investigated after profiling, but no 3D training feasibility claim is made for 4 GB VRAM. TotalSegmentator weight access does not itself settle permission/support for fine-tuning a licensed subtask. MedSAM2 fine-tuning still would not solve semantic region identification without a region-label/prompt mechanism.

### 4.2 Approach B: atlas registration

| Resource/method | Output and modality match | Dependencies and availability | Limits and validation |
|---|---|---|---|
| **ASPECTS-281** | Exact ASPECTS vocabulary at two NCCT levels; same-modality registration | Published Figshare resource and MIT-licensed research code. Atlas files were not downloaded; the Figshare page/API could not be retrieved in this session | Preferred first region-mapping experiment if assets are acquired. Requires BGL/SGL selection, age-band policy, label/laterality inspection, and expert 2D masks. Not full 3D coverage |
| **Stroke population-specific CT-MRI atlas (Kaffenberger et al.)** | 52 anatomical regions and a CT template; MRI-derived labels already transferred to CT template space | Research download through the authors' access form; acquisition/license contents not verified | Candidate for full 3D anatomy. Complete M1–M6 correspondence is not established; do not promise a 20-label ASPECTS atlas |
| Generic MRI atlas registered directly to NCCT | Anatomical labels, generally not ASPECTS territories | Matched template/label pair, cross-modality registration such as mutual information, plus mapping rules | More modality mismatch and label-conversion work. Not the first choice when NCCT templates exist |

Primary resources: [ASPECTS atlas/code](https://github.com/BravoSun/NCCT-atlas-for-ASPECTS-scoring), [published atlas record](https://doi.org/10.6084/m9.figshare.26819290), [CT-MRI atlas paper and access link](https://link.springer.com/article/10.1007/s00234-021-02875-9).

**Proposed registration sequence:** Preserve the original CT; work on derived, physically referenced images. Use patient CT/selected plane as fixed and the compatible CT atlas as moving. Initialize physically, then rigid and affine alignment; establish that baseline before adding a regularized deformable stage. Use mutual information for intensity differences initially, compare with same-modality correlation on development data, and save every transform. Resample atlas labels to the patient grid with nearest-neighbor/label-aware interpolation; use linear interpolation for intensities. A higher image-similarity score is a registration diagnostic, not anatomical ground truth.

SimpleITK provides registration building blocks. ANTsPy is a reasonable optional deformable backend; its current PyPI release lists Windows Python 3.12 wheels, whereas a Python 3.14 wheel was not listed. Choose a supported environment rather than assuming the current interpreter works. [SimpleITK registration overview](https://simpleitk.readthedocs.io/en/master/registrationOverview.html), [ANTsPy package files](https://pypi.org/project/antspyx/)

The ASPECTS repository's `register.wrapper()` illustrates ANTs registration and label-aware warping. Its larger mapping script contains CUDA calls, a `B0050.pth` dependency, blank dataset paths, and bare `cortical`/`subcortical` expressions at top level. Treat it as research reference material, not a runnable drop-in pipeline. [Registration wrapper](https://raw.githubusercontent.com/BravoSun/NCCT-atlas-for-ASPECTS-scoring/main/ASPECTS_region_mapping/register.py), [mapping script](https://raw.githubusercontent.com/BravoSun/NCCT-atlas-for-ASPECTS-scoring/main/ASPECTS_region_mapping/ASPECTS_region_mapping.py)

**Cost expectation:** Rigid/affine 2D registration is the least demanding regional baseline; deformable 3D registration is CPU/RAM intensive and must be profiled on one case. No per-patient time or memory figure has been measured here. Severe anatomical deformation can cause a plausible-looking but incorrect warp; failed registration must yield an explicit failure/review status.

### 4.3 Approach C: practical alternatives

- **Threshold/morphology:** Useful as a debugging baseline or rough registration ROI. The guide's `[0,80]` HU plus largest-component example is not a verified skull stripper: extracranial soft tissue overlaps those intensities, lesions/CSF may be removed, and fixed 3D kernels have disproportionate effects across thick slices. It cannot separate C/L/IC/I/M1–M6.
- **CTseg:** A CT-specific statistical tissue segmentation/normalization alternative producing GM/WM/CSF and other tissue classes. It uses MATLAB/SPM12 or Docker, neither established as usable here, and does not directly output ASPECTS regions. Its added runtime/dependency burden makes it a fallback research comparison. [Maintainer documentation](https://github.com/WCHN/CTseg)
- **Expert-assisted labels:** Manual BGL/SGL selection and independent anatomical delineation offer immediate value for a small validation set. Model/atlas proposals can speed later annotation, but evaluation references need independent review to avoid circular validation.

**Recommendation:** Use a combined, CPU-first pipeline: an open whole-brain model for the first engineering milestone, then a separate NCCT atlas backend for ASPECTS mapping. Add the licensed anatomical model only as a comparator/refinement experiment. Keep MedSAM2 optional. This addresses the actual missing label definitions and annotations instead of starting expensive training.

## 5. Data and Annotation Gaps

### 5.1 What is actually available

Because nibabel/SimpleITK are missing, read-only inspection used Python's `struct`/`gzip` and existing NumPy to parse NIfTI-1 headers and read payloads. No files were changed. All 180 uncompressed NCCT/ADC/mask volumes were inspected; header comparisons also covered their available compressed counterparts. This is an audit, not the proposed production loader.

| Property | Observed result |
|---|---|
| Patient coverage | 60 NCCT, 60 ADC, 60 reader-1 masks |
| Files | 180 `.nii` plus 176 `.nii.gz`; these are candidate alternate copies, not 356 independent scans |
| Nested paths | NCCT/ADC for `train_000` and `train_001` are files inside directories ending `.nii` |
| Dimensions | 20–26 slices; in-plane shapes include 256 × 256, 288 × 256, 288 × 288, 300 × 288, and 568 × 455 |
| Slice count | 1,481 across the 60 NCCT volumes; differs from the PDF's reported 1,480 |
| Spacing | Approximately 0.5275–0.9375 mm in-plane; 5.5–7.2 mm through-plane |
| Coordinate metadata | qform and sform codes present for all scans; spatial units encode mm; oblique sform matrices with dominant LAS axis directions |
| NCCT storage | Float32, slope 1/intercept 0 in inspected headers; finite intensities, global range approximately −1182.8 to 2048.5 |
| Lesion-mask values | 54 masks have `{0,1}`; six contain only zero |
| Empty-mask cases | `train_027`, `train_038`, `train_048`, `train_051`, `train_058`, `train_059` |
| Annotations found | Binary voxel masks named `*_r1_mask.nii`; no anatomical multiclass masks, anatomical boxes/polygons, ASPECTS scores, or patient-level APIS split manifest found |

Header slice spacing is available; **original acquisition slice thickness is not independently established** from these NIfTI files. Do not equate it automatically with reconstructed slice separation. Likewise, HU-like values support using CT intensity checks but do not document every earlier resampling step.

Read-only display of two native slices each from `train_000`, `train_001`, and `train_019` showed retained skull. Do not assume this local NCCT copy is already skull stripped based on a dataset description. The display was an in-memory preview, not an anatomical annotation or diagnostic assessment.

### 5.2 Alignment defect requiring explicit handling

The three modality/mask arrays have matching shapes within every patient. That does **not** establish matching physical space.

For `train_019`, the NCCT sform origin is approximately `(111.274, -27.220, -132.826)` mm, while the reader-1 mask origin is `(103.972, -81.230, -99.747)` mm; direction terms differ too. Applying the two sforms to identical grid corners gives a maximum separation of approximately **69.616 mm**. Both `.nii` and `.nii.gz` headers share the issue. This is a verified header inconsistency, not proof of its cause or permission to repair it.

Most other cross-image discrepancies are small floating-point differences; tolerance must be measured in physical coordinates rather than using exact header equality. For example, `train_010` has approximately 0.0124 mm maximum CT-to-mask corner discrepancy. The production audit should also reconcile qform/sform disagreement using trusted image libraries.

**Required behavior:** Flag/quarantine `train_019` for any Task 1 mask comparison or region-overlap integration. Do not overwrite its mask header, silently copy CT geometry, or assume resampling alone fixes a wrong header. Investigate original provenance and inspect overlays first. Its NCCT can still be considered for Task 2 alone if the CT's own geometry passes checks.

Available compressed/uncompressed headers matched, but payload checksum equivalence was not established. The future resolver must verify alternate-copy equivalence or require an explicit selection.

### 5.3 What must be acquired or annotated

1. **Brain reference masks** using an agreed envelope/CSF convention. A small expert-reviewed set enables initial Dice/boundary validation; model outputs are not independent truth.
2. **ASPECTS anatomical references:** Bilateral region labels on agreed BGL/SGL planes for `aspects_2level`, or voxel-level labels across the intended territory volume for `aspects_3d`. Infarct contours do not supply either.
3. **External resources:** Versioned/checksummed brain-model weights, and atlas intensity image, label image, dictionary, coordinate information, coverage, and license. Actual download/load success remains untested.
4. **Assessment policy:** Two levels versus volumetric regions, laterality convention, ventricular/sulcal exclusion, deep-structure extent, handling of tissue deformation, and unavailable levels.
5. **Subject metadata/splits:** Age if using age-specific atlases, scan/preprocessing provenance, and fixed development/validation/test membership. Age was not found as a local manifest and must not be inferred from anatomy.
6. **Future scoring references:** Expert NCCT ASPECTS region involvement/score labels. ADC-derived infarct masks do not automatically equal NCCT-visible early ischemic change.

After approval, the loader, contracts, geometry tests, preview generator, and baseline model adapter can be implemented without anatomical ground truth. Quantitative accuracy claims, anatomy fine-tuning, and complete ASPECTS validation must wait for suitable references. Full 3D ASPECTS coverage also waits for suitable territory labels.

## 6. Recommended Architecture

### 6.1 Repository placement

Use one new sibling directory, following the existing `pipeline_*` convention. Name it `pipeline_brain_anatomy/` to distinguish it from the guide's proposed lesion-oriented `pipeline_medsam2_brain/`. Do not relocate or rewrite existing pipelines.

```text
pipeline_brain_anatomy/
  README.md
  requirements.txt                 # tested/pinned after environment verification
  configs/anatomy.yaml             # paths, backend, target, spacing, QC settings
  configs/labels.json              # versioned internal IDs and source mappings
  resources/README.md              # resource sources, licenses, versions/checksums
  audit_dataset.py
  run_anatomy.py
  evaluate_anatomy.py
  src/
    __init__.py
    dataset_resolver.py
    image_io.py                    # physical geometry and native-grid output
    preprocessing.py
    brain_extraction.py            # first model adapter; other backends later
    atlas_registration.py          # added for regional phase
    label_mapping.py
    quality_checks.py
    visualization.py
    metrics.py
    contracts.py
  tests/
    test_dataset_resolver.py
    test_geometry.py
    test_labels.py
    test_metrics.py
    test_independence.py
  results/                         # generated, excluded from version control
```

Create modules incrementally; the first milestone needs no atlas/training infrastructure. Later approved documentation work should update the root guide's task separation and `.gitignore` for caches/results. No frontend, API server, or new application framework is needed.

### 6.2 Input and output contract

**Task 2 inputs:** One NCCT NIfTI file or an APIS patient directory, case ID, configuration, and chosen target (`brain`, `aspects_2level`, later `aspects_3d`). Optional region-backend inputs are a verified atlas bundle, age-band selection, and physical BGL/SGL plane definitions. ADC, lesion masks, and Task 1 model outputs are not required or read by the inference contract.

**Proposed output bundle:**

| File | Meaning |
|---|---|
| `brain_mask.nii.gz` | Binary brain envelope on the exact source NCCT grid |
| `anatomy_labels.nii.gz` | Integer regional labels on the source grid, only when that target is produced |
| `coverage_mask.nii.gz` | Voxels where region assignment was actually assessed; essential for partial/two-level results |
| `labels.json` | IDs, names, hemisphere, target protocol, source-to-internal mapping, and schema version |
| `manifest.json` | CT checksum/geometry, method/resource versions, configuration, transforms, runtime, coverage mode, and review status |
| `qc.json` | Structural checks, warnings/failures, and reasons; not a calibrated model-confidence score |
| `transforms/` and `planes.json` | Spatial mappings; physical plane definitions for two-level mapping |
| `overlays/` | Color/contour previews on original CT with legend, physical aspect ratio, and orientation labels |

For `target=brain`, the regional output is absent and the manifest explicitly says regions were not produced. Never generate empty placeholder region masks that could be read as a successful negative result.

**Proposed internal ASPECTS IDs:** `0 = unassigned/background`; left C/L/IC/I/M1/M2/M3/M4/M5/M6 = `1..10`; right equivalents = `11..20`. `coverage_mask` distinguishes unassessed space from assessed non-target space. These are proposed project IDs, not assumed source-atlas IDs. Inspect actual atlas values and document the conversion before inference. General anatomical-model labels must be stored separately until a reviewed ASPECTS mapping exists.

### 6.3 Spatial preservation and preprocessing

1. Resolve exactly one input per case; check readability, dimensionality, finite values, spatial units, voxel sizes, invertible affine, and qform/sform consistency. Save the source identity and geometry.
2. Use NIfTI-aware loading with slope/intercept applied once. Preserve the original HU volume. Nibabel arrays use voxel-axis order; SimpleITK NumPy arrays use Z/Y/X. Convert explicitly, never by guessed rotations.
3. Distinguish array reorientation from anatomical alignment. Canonicalization may reorder/flip axes but does not remove obliquity or establish BGL/SGL planes. Maintain a tested transform chain for any resampling, cropping, padding, or plane extraction.
4. Let the pretrained backend use its documented preprocessing. Do not feed brain-windowed JPEGs into a backend expecting CT HU. Use a separate brain-window display copy, initially center 40/width 80.
5. For registration, use a derived physical grid appropriate to the atlas and available memory. Brain masking can focus the registration metric, but do not erase suspected infarcts from anatomy inputs. Avoid unconditional 1 mm full-volume resampling merely for appearance.
6. Store transform direction explicitly. Image resampling often uses a mapping from output coordinates to source coordinates; do not infer direction from filenames. Test transform composition/inversion with known landmarks.
7. Use label-aware/nearest-neighbor resampling for discrete masks, background fill outside coverage, and linear interpolation for CT intensities. Resample back using the original CT as the reference. Save integer masks with correct affine/qform/sform and no CT intensity scaling inherited into labels.
8. Verify shape, voxel-to-world agreement, left/right identity, and overlay alignment after writing and reopening every output. A copied header alone cannot correct a spatially transformed array.

For a two-level result, prefer original-plane indices when clinically adequate; if reformatting to a new anatomical plane is needed, store its origin, axes, sampling spacing, and native-voxel coverage. Do not treat all native slices touched by interpolation as full 3D anatomical annotation.

### 6.4 Postprocessing, QC, and integration boundary

Use region-specific rules. Flag empty/truncated masks, extracranial leakage, implausible component counts, excessive deformation, unavailable levels, hemisphere inversion, and label overlap. Measure component sizes in physical units. Do not automatically discard all but the largest component of bilateral or multiclass masks, smooth away the IC, or force symmetry in distorted anatomy. Retain raw and postprocessed predictions for comparison.

For atlas runs, save pre/post alignment overlays, sampled landmark errors where references exist, metric history, and deformation diagnostics. A good-looking outline does not ensure correct deep-region boundaries. If a region exceeds the brain envelope, flag it before clipping; a bad envelope must not silently erase a valid region.

The future ASPECTS module consumes the versioned anatomy bundle and a separate Task 1 result that references the same CT checksum/geometry. It may compute region-level lesion probability summaries or overlap features. Task 2 neither detects infarcts nor deducts score points. Tiny nonzero overlap is not an established scoring rule. The scorer must reject unknown laterality, failed QC, mismatched geometry, or inadequate coverage and use separately validated region-involvement rules.

## 7. Phased Implementation Plan

All work below is proposed and starts only after review/approval. Phase 3 is the first segmentation milestone; Phase 4 introduces actual ASPECTS region mapping.

### Phase 1 — Codebase audit and requirements confirmation

- **Files:** This `PLAN.md` completes the current investigation. After approval, create `pipeline_brain_anatomy/README.md`, `configs/anatomy.yaml`, and a minimal `contracts.py`; later clarify task separation in `SOP_GUIDE.md`.
- **Dependencies/resources:** Confirm two-level versus full 3D regional scope and the brain-envelope convention. No model/training dependency for this phase.
- **Input/output:** Current findings and task definition → reviewed target schema and first-milestone acceptance criteria.
- **Completion checks:** Explicit distinction between anatomy, lesion identification, and scoring; no ADC/lesion dependency in Task 2 inputs; resource choices/access requirements recorded.
- **Risks/dependencies:** Full 3D ASPECTS is not supplied by the identified two-level atlas. Do not hide that gap inside implementation.

### Phase 2 — Data, annotation, and environment verification

- **Files:** `audit_dataset.py`, `src/dataset_resolver.py`, `src/image_io.py`, resolver/geometry tests, `requirements.txt`, and resource provenance notes.
- **Dependencies/resources:** Approved isolated Python 3.12 environment, nibabel, SimpleITK, NumPy, SciPy, Pillow/Matplotlib, pytest, and configuration support. Verify backend package compatibility before pinning. No training.
- **Input/output:** APIS files → reproducible JSON/CSV inventory, alternate-copy checks, geometry warnings, and case-selection manifest. Request expert brain/region annotations under the agreed protocol.
- **Completion checks:** Detect all 60 patients and nested paths; identify the six empty lesion masks without interpreting them as anatomical absence; detect `train_019` CT/mask inconsistency; reject corrupt/ambiguous input; verify source files remain untouched.
- **Risks/dependencies:** Missing anatomy references, possible preprocessing provenance gaps, current Python incompatibilities, and limited available RAM. Binary duplicate equivalence and trusted-library geometry checks remain to be done.

### Phase 3 — Minimal independently testable whole-brain proof of concept

- **Files:** `run_anatomy.py`, `src/brain_extraction.py`, `src/preprocessing.py`, basic `quality_checks.py`, `visualization.py`, and `test_independence.py`.
- **Dependencies/resources:** Open TotalSegmentator `total` brain backend and its weights, acquired only after approval; CPU execution. Pin the release, record weight checksum, and route resource cache explicitly. No licensed `brain_structures` dependency.
- **Input/output:** Start with `train_002`, then `train_000` and `train_001` to cover direct/nested paths and different geometry → native-grid `brain_mask.nii.gz`, manifest, QC, and three-plane previews.
- **Initial backend setting:** CPU, `total` task, `brain` ROI, `fast=True` for the coarse engineering baseline. This setting is not proposed for thin anatomical region delineation. Measure runtime and peak RAM before any batch expansion. If coarse boundaries fail review, compare normal resolution or the alternative extraction backend rather than declaring completion.
- **Completion checks:** Successful output reload; exact source shape and matching physical grid within a documented numerical tolerance; mask values `{0,1}`; no Task 1/ADC files opened; visual retention of cerebrum/cerebellum and intended brainstem extent without skull/scalp leakage; three cases complete serially. Record failures and runtime. Geometry checks alone do not establish accuracy.
- **Risks/dependencies:** Package/weight download access, model behavior on thick oblique APIS scans, ROI cropping failures, and RAM. If inference cannot fit, report the resource failure; a morphology smoke test does not count as a successful model baseline.

### Phase 4 — Regional mapping and preprocessing integration

- **Files:** `src/atlas_registration.py`, `src/label_mapping.py`, `configs/labels.json`, regional contract fields, atlas/label tests. Connect these to the new Task 2 I/O/preprocessing; do not invoke the knee reconstruction pipeline.
- **Dependencies/resources:** Verified ASPECTS-281 image/label pairs, labels/license checks, expert BGL/SGL selections, fixed age-band policy, SimpleITK; optional ANTsPy after rigid/affine verification. Missing age remains an explicit configuration decision, not an inferred patient attribute.
- **Input/output:** NCCT + extraction mask + selected planes + atlas → bilateral region maps, coverage, transforms, and overlays. Initially use one development case, then a small preselected pilot.
- **Completion checks:** Known-transform phantoms verify atlas-to-patient direction; source labels map to correct region/laterality IDs; no fractional labels; all relevant regions at each selected level have reviewed status; uncovered slices remain explicitly unassessed; removing ADC/infarct files does not change output.
- **Risks/dependencies:** Atlas access was not verified by download; plane-selection agreement and region labels are needed. If full 3D is required, substitute an acquired/annotated full 3D ASPECTS resource and delay full-coverage claims. The 52-region atlas requires a separate mapping/annotation study.

### Phase 5 — Visualization and quantitative evaluation

- **Files:** `evaluate_anatomy.py`, `src/metrics.py`, expanded QC/visualization, `tests/test_metrics.py`, and evaluation README/protocol.
- **Dependencies/resources:** Independently reviewed brain masks and target-matched ASPECTS annotations; saved patient split and annotation provenance. Existing NumPy/SciPy can support overlap and distance metrics.
- **Input/output:** Predictions + anatomical references → per-patient/per-region CSV/JSON, aggregate distributions, failures, and review mosaics.
- **Completion checks:** Synthetic perfect/disjoint/translated/empty cases behave correctly; distances are in mm; 2D results use 2D references and coverage; quantitative comparison never substitutes infarct masks for anatomical truth; reference geometry mismatch fails explicitly.
- **Risks/dependencies:** Small sample size and reviewer disagreement. Pilot engineering success must not be described as validated segmentation accuracy.

### Phase 6 — Optional improvements or fine-tuning

- **Files:** Add only the selected adapter/config or a separate `train_anatomy.py` after evidence identifies a specific failure mode.
- **Dependencies/resources:** Options include a licensed deep-structure comparator, SynthStrip/SynthSeg runtime, regularized deformable registration, multiple appropriate atlases, or new expert training labels. Training requires a profiled resource budget and patient-level split before augmentation.
- **Input/output:** Frozen baseline, development annotations, and measured failures → a versioned candidate with an ablation comparison.
- **Completion checks:** Compare the same target, cases, and metrics; report extra runtime/memory/manual effort; retain a held-out evaluation set; never train and validate against identical unreviewed atlas pseudo-labels.
- **Risks/dependencies:** No justified anatomy training dataset exists now. Neither cloud GPU availability nor 4 GB fine-tuning feasibility is assumed. Avoid adding multiple backends before the initial one is measured.

### Phase 7 — Prepare the future ASPECTS interface

- **Files:** Extend `src/contracts.py`, publish a schema/example manifest and integration tests; implement the actual scorer separately when Task 1 and scoring references are ready.
- **Dependencies/resources:** Agreed Task 1 output contract, CT identity/geometry, target coverage, laterality, region-involvement definition, and expert scoring references.
- **Input/output:** Independent anatomy bundle + a mock aligned lesion-probability volume → verified feature-extraction interface, without claiming a clinical score.
- **Completion checks:** Reject a mismatched CT, left/right swap, failed geometry, missing region, and two-level data offered to a full-volume scorer. Synthetic lesions intersect only expected regions. Re-running anatomy without Task 1 produces identical anatomy results.
- **Risks/dependencies:** Two-level coverage cannot support unrestricted whole-volume overlap. `train_019` lesion geometry and any similar defects must be resolved before that patient's integration evaluation.

## 8. Evaluation and Testing Strategy

### 8.1 Accuracy requires target-matched references

| Measure | Reference needed | Interpretation |
|---|---|---|
| Brain Dice and IoU | Expert brain envelope using the same CSF/brainstem convention | Whole-brain extraction overlap only |
| Per-region/per-hemisphere Dice and IoU | Expert C/L/IC/I/M1–M6 masks at the selected levels or across the agreed 3D extent | Region localization and boundary agreement; report each label, not only pooled foreground |
| HD95 and average symmetric surface distance | Matching anatomical boundaries, spacing, and valid coverage | Boundary error in physical mm; report small-structure and through-plane limitations |
| Surface Dice | Same references plus a preregistered distance tolerance in mm | Optional boundary-tolerance measure; do not choose tolerance after seeing test results |
| Region volume error | Full 3D anatomical references with matching definitions | Not meaningful as a full-region metric from two isolated slices |
| Landmark/plane localization error | Independently marked landmarks/BGL/SGL planes | Registration/localization quality; not a substitute for per-region segmentation accuracy |

Use `Dice = 2TP / (2TP + FP + FN)` and `IoU = TP / (TP + FP + FN)`, excluding background from anatomical macro averages. Compute on a declared reference grid without optimizing prediction-to-reference registration to improve the score. Any necessary known coordinate conversion must be documented.

**Empty cases:** If the reference is present and prediction absent, overlap is zero and boundary distance is undefined/failure, not zero. If both are absent, record `not_applicable` and exclude from the primary region mean; missing/unassessed coverage is different again. Use JSON `null` plus a status for undefined distances, and report counts so failures cannot disappear from averages.

Physical distances must respect anisotropic spacing; for oblique/sheared geometry, operate on physical surface coordinates or a documented orthogonal grid. Do not compute Hausdorff distance in pixel units. For two-level masks, assess within the actual planes/coverage rather than artificially treating them as complete 3D volumes.

### 8.2 Registration quality is a separate report

Record image similarity, brain-envelope alignment, physical landmark errors, warp smoothness/Jacobian checks, and visual anatomical correspondence. Improved mutual information, low optimizer loss, or a non-folding deformation does not prove region accuracy. Only independent region annotations establish that.

### 8.3 Dataset protocol and test cases

- Start with three engineering cases, then a proposed 5–10-case annotated pilot selected for different shapes, obliquity, coverage, and anatomical/pathological appearances after expert review. This is a feasibility cohort, not a powered validation study.
- Obtain a second independent rater on a subset and adjudicate disagreement. Record uncertain boundaries. When practical, avoid showing predictions to the reference annotator before independent delineation.
- Freeze a patient-level development/test split before tuning. All representations, modalities, and augmentations from a patient remain in the same split. The old PDF's 48/6/6 counts do not identify actual membership.
- Report per-patient distributions and per-region scores, failure rate, manual correction burden, runtime, and memory. Do not pool voxels across subjects or average empty slices to obscure failures.
- Unit tests: nested paths, duplicate mismatch, non-square volumes, invalid affine/units, and missing/corrupt files.
- Geometry tests: identity/reorientation round-trip, known physical translations, anisotropic/oblique data, correct RAS/LPS and array-axis conversion, left/right markers, crop restoration, nearest-neighbor label preservation, and explicit out-of-field background.
- Regression checks: the `train_019` header discrepancy must be detected; empty lesion masks must not prevent Task 2 inference; model/atlas output must reopen on the declared CT grid.
- Independence test: region inference receives an NCCT-only fixture; adding/removing ADC and lesion labels must not change its result. Evaluation alone reads anatomy reference labels.

## 9. Risks, Assumptions, and Unresolved Questions

| Issue | What is established | Decision or check still needed |
|---|---|---|
| Scope ambiguity | Whole brain is insufficient for ASPECTS; the verified public ASPECTS resource is two-level | Confirm whether a two-level research milestone is acceptable or full 3D regions are required initially |
| Anatomical reference gap | APIS masks are binary infarct masks, including six empty cases | Identify a qualified reviewer and annotation budget/protocol |
| Region definition | Deep structures and M1–M6 have different boundary semantics | Approve extent, CSF exclusions, laterality, and coverage policy before mapping labels |
| Atlas accessibility | Published links/code exist; Figshare retrieval failed in this session | Verify download, license, complete file inventory, label values, and checksums after approval |
| Model compatibility | No candidate brain backend was run; active Python lacks key packages | Establish isolated compatible runtime and test one case before promising batch processing |
| Compute | 4 GB GPU hardware but CPU-only PyTorch; approximately 16 GB total RAM | Profile serial CPU execution; determine acceptable latency and memory headroom |
| Data geometry | Oblique scans; serious `train_019` CT/mask header discrepancy | Check provenance and expert overlay; do not silently repair |
| Input processing history | Skull retained in sampled local NCCT previews; HU-like values and headers exist | Establish original preprocessing, acquisition thickness, and CT/MRI/mask registration history |
| Population/age mismatch | Age-specific atlas exists; no local age manifest found | Obtain age or preregister an explicitly non-age-matched pilot choice; do not infer demographics |
| Pathology | Task 2 must label anatomy even where tissue appearance changes | Define failure/review behavior for deformation, atrophy, artifacts, and missing coverage |
| Task 1 location | Historical results exist; its brain code/weights were not located here | Obtain its actual interface/code location before integration; do not rewrite it |
| Scoring validity | No verified scorer or scoring reference set is present | Separate later validation of region involvement and score computation from segmentation quality |

No model performance, registration accuracy, pretrained-weight compatibility, or clinical suitability is claimed by this plan. Published results are not local results. The PDF skill was used for text extraction of historical project evidence; it helped separate documented prior work from verified executable components.

## 10. Immediate Next Steps

1. Review this plan, particularly the combined target and the two-level versus full 3D ASPECTS distinction.
2. After approval, establish the isolated environment and reproduce the dataset/geometry audit with trusted imaging libraries, recording results rather than modifying inputs.
3. Implement the **first concrete milestone: an NCCT-only whole-brain extraction CLI** that produces native-grid masks, QC, provenance, and three-plane overlays for `train_002`, `train_000`, and `train_001`, with geometry and independence tests passing.
4. Arrange a small expert anatomical reference set and acquire/verify the regional atlas resources. Then implement the first ASPECTS mapping experiment with explicit plane selection and coverage.

The first milestone is complete only when the three output bundles are readable, spatially aligned, visually reviewed, and reproducible, with runtime/memory recorded. It is a whole-brain engineering baseline—not completion of ASPECTS-region segmentation. The regional milestone and full 3D extension have their own resource and annotation gates above.

**Approval boundary:** This document is the deliverable for the current task. Implementation, environment changes, resource downloads, training, and edits to existing pipelines remain pending your review.
