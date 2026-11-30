# SOP Project — Conversation Summary

**Updated:** 2026-10-23  
**Purpose:** Summarize our discussions, findings, recommendations, and pending decisions. This is a condensed record, not a verbatim transcript. Repository and hardware findings refer to the earlier audit; they have not all been rechecked for this summary.

## 1. Understanding the Study Project

You first asked me to read and understand [SOP_GUIDE.md](SOP_GUIDE.md), with permission to improve it if needed.

The project concerns non-contrast CT (NCCT) brain scans and research toward automated ASPECTS (Alberta Stroke Program Early CT Score) assessment. SOP means **Study Project**.

The two responsibilities are:

- **Task 1 — Infarct and abnormality identification:** Detect or segment ischemic changes and other relevant abnormalities.
- **Task 2 — Anatomical brain segmentation:** Identify anatomical structures and regions independently of whether they contain an infarct.

The earlier guide was clarified to distinguish proposed work from implemented functionality and research hypotheses from demonstrated results. Its proposed MedSAM2 infarct pipeline mainly concerns Task 1, with brain extraction as supporting preprocessing. It is not an implemented anatomical ASPECTS segmentation pipeline.

## 2. Your Task 2 Planning Request

You requested a codebase-specific investigation before implementation, covering:

- Existing code, models, dependencies, data, preprocessing, visualization, evaluation, and hardware.
- Whole-brain segmentation, ASPECTS-region segmentation, and a combined approach.
- Pretrained models, atlas registration, and practical alternatives.
- Missing anatomical annotations and spatial-alignment requirements.
- An independently testable architecture, evaluation strategy, and phased roadmap.

You explicitly prohibited installation, large downloads, training, refactoring, or implementation during the investigation, but requested a **PLAN.md** deliverable.

**Result:** [PLAN.md](PLAN.md) was created with the ten requested sections. No segmentation implementation was started, and no inference, registration, or training results were claimed. Implementation remains subject to your review and approval.

## 3. Main Codebase Findings

The repository is primarily a Python research-script and notebook project, with existing **knee-segmentation** workflows rather than a working brain-anatomy application.

| Existing component | Finding |
|---|---|
| `pipeline_medsam2/` | YOLO-prompted MedSAM2 knee-bone workflows |
| `pipeline_medsam2_3d/` | DICOM loading, slice extraction, tracking, reconstruction, overlays, and binary evaluation |
| `pipeline_medsam2/MedSAM2/` | Vendored model framework and generic medical inference/training examples |
| `MedSAM2_latest.pt` | Local checkpoint exists; this does not establish ASPECTS-specific semantic segmentation capability |
| Existing YOLO weights | Knee-oriented; not verified brain-region detectors |
| `ResultSummary.pdf` | Describes the two tasks and historical infarct experiments; does not establish a locally runnable brain pipeline |

No project-owned anatomical brain pipeline, ASPECTS region label schema, atlas, or scoring implementation was found during the audit. Historical Task 1 experiments were documented, but matching runnable APIS training code/checkpoints were not located.

### What can be reused

Useful patterns include model invocation, overlays, volume handling, and evaluation infrastructure. However:

- Existing CT windowing defaults are for bone, not brain.
- Knee-specific rotations, flips, and volume reconstruction cannot be copied without geometry validation.
- Existing binary overlap evaluation is not sufficient for multiclass anatomy.
- Task 2 should not depend on Task 1 lesion predictions or ADC prompts.

## 4. Local APIS Dataset Findings

The earlier audit found **60 patient folders**, `train_000` through `train_059`, containing NCCT, ADC, and reader-1 infarct masks.

- Data are 3D NIfTI volumes, with compressed and uncompressed candidates; some early cases have nested paths requiring careful discovery.
- NCCT volumes contain approximately 20–26 slices.
- Header in-plane spacing is approximately 0.5275–0.9375 mm; through-plane spacing is approximately 5.5–7.2 mm. Header spacing is not independently verified acquisition slice thickness.
- Reader masks are binary lesion masks; six are entirely zero.
- No whole-brain, anatomical multiclass, or ASPECTS-region reference masks were found.
- No expert ASPECTS score labels or patient-level split manifest were located.
- Spatial metadata exist, but matching array shapes do not guarantee physical alignment.

**Important issue:** `train_019` has a substantial CT–lesion-mask affine mismatch. It must be reviewed before voxelwise lesion comparison or Task 1 integration. The cause was not established; automatically replacing its header would not be a justified repair.

## 5. Is APIS the Right Dataset?

You asked whether the supplied APIS dataset is suitable.

**Answer: Yes for starting the project and testing segmentation on real NCCT inputs; no as a complete standalone anatomical training/evaluation dataset.**

APIS was designed for ischemic lesion segmentation using paired NCCT and ADC, not anatomical ASPECTS-region annotation. See the [APIS dataset paper](https://www.nature.com/articles/s41598-024-71273-x).

| Intended use | Assessment |
|---|---|
| Task 1 infarct segmentation research | Appropriate to the dataset's intended purpose |
| Running a pretrained brain-extraction model | Suitable input cohort |
| Prototyping atlas-based anatomical mapping | Suitable, with registration and anatomical review |
| Supervised anatomical segmentation training | Existing infarct masks are not suitable target labels |
| Quantitative anatomical segmentation evaluation | Requires independent anatomical reference annotations |
| Automated ASPECTS validation | Requires appropriate expert reference scores/labels |

An infarct mask describes lesion location, not the anatomical boundaries of the caudate, internal capsule, insula, or cortical ASPECTS regions. Empty lesion masks do not imply absent anatomy.

**Recommendation:** Keep APIS. Add expert-reviewed anatomical annotations on a subset, or acquire a compatible anatomically annotated dataset. Atlas/model-generated masks may be provisional labels, but must not be treated as independent ground truth. Coarse through-plane sampling and pathological changes make small-region delineation particularly difficult; resampling cannot restore missing detail.

## 6. Agreed Problem Definition Versus Proposed Solution

Your requested scope is anatomical segmentation, not infarct prediction. The recommended scope is **combined segmentation**, implemented incrementally:

1. A whole-brain extraction mask for localization and quality control.
2. Left/right anatomical ASPECTS-region masks for caudate, lentiform nucleus, internal capsule, insula, and M1–M6.

These are 20 lateralized region identities, not a complete partition of every brain structure. Whole-brain segmentation alone is insufficient for ASPECTS. Anatomical masks alone also do not determine an ASPECTS score; a future integration step must assess ischemic involvement separately.

The combined solution is a **recommendation awaiting approval**, not an already implemented or validated capability.

## 7. Candidate Methods Discussed

| Candidate | Potential role | Main limitation |
|---|---|---|
| TotalSegmentator open `total` task, `brain` ROI | Initial CT whole-brain baseline | Does not provide the complete ASPECTS region set |
| TotalSegmentator `brain_structures` | Several relevant deep structures and insula | License/access requirements; no complete lateralized M1–M6 mapping; local resource fit untested |
| SynthStrip | Alternative brain extraction with documented CT evaluation | Local installation and Windows compatibility not tested |
| SynthSeg | Alternative anatomical segmentation with a documented CT mode | Labels are not directly equivalent to ASPECTS; environment compatibility untested |
| ASPECTS-specific atlas registration | Anatomical mapping prototype | Requires resource access, careful registration, and independent expert validation |
| MedSAM2 | Optional prompted refinement experiments | Promptable masks do not automatically identify anatomical region names |

The ASPECTS281 resource discussed in the plan uses basal-ganglia and supraganglionic **2D levels**, not a verified full-volume 3D ASPECTS atlas. Two planes should not simply be extruded into supposedly valid 3D ground truth.

Atlas registration completing successfully does not establish anatomical accuracy. Acute changes, anatomical variability, obliquity, and coarse sampling can all affect results.

External documentation and resource links are recorded in [PLAN.md](PLAN.md). None of these candidate pipelines was locally benchmarked during the investigation.

## 8. Hardware and Environment Constraints

At audit time:

- Physical GPU: NVIDIA RTX 3050 A Laptop GPU, approximately 4 GB VRAM.
- System RAM: approximately 16 GB.
- Active Python: 3.14.3.
- Active PyTorch: CPU-only; CUDA unavailable to that installation.
- Several medical-imaging and registration dependencies were absent.

Hardware presence is not the same as a usable CUDA environment. The recommendation was a separate compatible Python environment and a CPU-first baseline, not expensive training or an assumption that existing GPU-heavy scripts will run unchanged.

## 9. Proposed Architecture and Spatial Safety

A sibling `pipeline_brain_anatomy/` was proposed to match the repository's script-oriented organization without rewriting Task 1.

**Input:** NCCT NIfTI with geometry metadata. ADC and infarct masks are not required for anatomical inference.

**Proposed outputs:**

- `brain_mask.nii.gz`
- Optional `anatomy_labels.nii.gz` once region mapping is implemented
- Coverage information distinguishing unassessed regions from background
- Label definitions, provenance, QC reports, and recorded transforms
- Overlays on the original CT for review

Masks must be returned to the original CT grid with correct affine, orientation, and spacing. Coordinate conventions and array ordering must be explicit. Categorical labels require nearest-neighbor resampling. Header copying alone is not a substitute for a valid spatial transformation.

Future ASPECTS integration should consume the anatomical output through a documented interface, without coupling anatomical segmentation to lesion detection.

## 10. Phased Roadmap and First Milestone

The plan proposes:

1. Confirm audit findings, target definitions, and requirements.
2. Verify data discovery, geometry, annotations, and resource access.
3. Build a minimal whole-brain proof of concept.
4. Integrate compatible preprocessing and add an anatomical mapping prototype.
5. Add overlays, expert review, and quantitative evaluation where references exist.
6. Consider refinement or fine-tuning only when justified by labels and resources.
7. Prepare the independent anatomical interface for future ASPECTS integration.

**First concrete implementation milestone, after approval:** Run a CPU-first whole-brain baseline on a small APIS subset, initially proposed as `train_002`, `train_000`, and `train_001`. Produce native-grid masks, three-plane overlays, provenance, and QC, and verify independence from ADC/lesion inputs.

This milestone proves pipeline operation and spatial handling—not anatomical accuracy, complete ASPECTS segmentation, or clinical validity.

## 11. Evaluation Requirements

- Use independent anatomical reference masks for Dice, IoU, and boundary-distance measurements such as HD95 or average symmetric surface distance.
- Report individual regions and hemispheres rather than only a pooled score.
- Measure distances in physical millimeters and define handling of empty or missing regions.
- Include visual anatomical review, laterality checks, coverage checks, and alignment tests.
- Keep registration-quality diagnostics separate from segmentation accuracy.
- Split by patient before augmentation or slice extraction to avoid leakage.

No anatomical accuracy, ASPECTS performance, or clinical diagnostic validity has been established by the work so far.

## 12. Current Status and Pending Decisions

### Completed

- Initial SOP guide review and clarification.
- Task 2 codebase, data, and environment investigation.
- Candidate-method research and a detailed [PLAN.md](PLAN.md).
- APIS suitability assessment.
- This conversation summary.

### Not yet performed

- Dependency installation or new model/atlas downloads.
- Implementation of the proposed anatomical pipeline.
- New brain inference, atlas registration, training, or fine-tuning.
- Expert anatomical annotation or quantitative segmentation validation.

### Decisions still needed

- Approval of the implementation plan and first milestone.
- Expert annotation/review availability and precise region definitions.
- Choice and permitted use of external models/atlases.
- Whether the initial ASPECTS-region deliverable is level-based 2D mapping or independently supported full-volume 3D masks.
- Resolution of questionable image/mask geometry before affected comparisons.

**Overall conclusion:** APIS is a useful NCCT research cohort, but anatomical ground truth is missing. Build a small, geometry-safe, independently testable baseline first, then add and validate ASPECTS-specific anatomical mapping. Treat the project as research and engineering, not a clinically validated diagnostic system.
