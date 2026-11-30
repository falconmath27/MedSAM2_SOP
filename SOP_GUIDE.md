# Study Project (SOP) Guide: 3D Brain & Stroke Lesion Segmentation with MedSAM-2 on the APIS Dataset

## Project Status & Reading Notes (Reviewed 2026-10-01)

Here, **SOP means Study Project**. This document describes the proposed research pipeline, with implementation examples; it is not a record of a completed or clinically validated system.

- **Research question:** How well can prompt-driven MedSAM-2 segment ischemic stroke lesions across 3D APIS scans, using brain-specific preprocessing and slice-to-slice memory?
- **Supporting task:** Whole-brain/intracranial extraction constrains lesion predictions. The lesion masks described below do not by themselves provide ground truth for evaluating whole-brain extraction.
- **Verified locally:** `APIS_Dataset/` contains 60 patient directories; the existing knee pipelines and `pipeline_medsam2/MedSAM2/checkpoints/MedSAM2_latest.pt` are present. The proposed `pipeline_medsam2_brain/` directory is not yet present. Sections 5–7 describe planned files and commands, not runnable brain-pipeline functionality.
- **Separate experiments:** Report NCCT-only, ADC-assisted, interactive, and ground-truth-prompted results separately. Oracle prompts use annotation information at inference time and measure performance under privileged prompts; they are neither an automatic NCCT-only benchmark nor a guaranteed mathematical upper bound.
- **Evidence status:** Statements below about superiority, avoiding collapse, and clinical utility are motivations or hypotheses, not established outcomes of this project. Historical baseline numbers attributed to `ResultSummary.pdf` still need to be checked against that report and a comparable evaluation protocol.
- **Validation requirements:** Fix patient-level train/validation/test membership before training or tuning. Verify modality alignment, ADC units, native geometry restoration, and empty-mask metric behavior. Evaluate on held-out patients and report physical distances using voxel spacing. Clinical readiness is outside what the current repository demonstrates.
- **Local loader compatibility:** The bundled video-directory loader accepts JPEG frames, not PNG frames. Use ordered zero-padded filenames such as `00000.jpg`, or implement and verify a lossless loader explicitly.

---

## 1. Executive Summary & Project Aim

### 1.1 Objective
The primary aim of this project is to build an end-to-end, reproducible, clinically viable 3D segmentation pipeline utilizing **MedSAM-2** (`wanglab/MedSAM2`, based on Meta's SAM 2.1 Hiera architecture) for **Brain Segmentation** using the **APIS Dataset** (`APIS_Dataset/`).

### 1.2 Two Complementary Levels of Brain Segmentation
In clinical neuroimaging for acute ischemic stroke, "Brain Segmentation" operates on two interconnected anatomical and pathological levels:
1. **Tier 1 — Whole Brain / Intracranial Cavity Segmentation (Skull Stripping)**:
   - Separating the intracranial brain parenchyma (cerebral cortex, white matter, ventricles, brainstem, cerebellum) from the calvarium (cranial bone), scalp, facial soft tissues, and air.
   - *Clinical Role*: Eliminates beam-hardening artifacts, hyperdense bone edges, and external noise, restricting the subsequent analysis purely to brain tissue.
2. **Tier 2 — Acute Ischemic Stroke (AIS) Lesion / Infarct Segmentation**:
   - Segmenting the acute ischemic core / infarct lesion within the brain tissue.
   - *Clinical Role*: Quantifies core volume, enables automated ASPECTS scoring, and determines eligibility for acute reperfusion therapies (intravenous thrombolysis / endovascular thrombectomy). This is the ground-truth benchmark provided in `APIS_Dataset/*/masks/*_r1_mask.nii`.

### 1.3 Motivation for Evaluating MedSAM-2 Against Previous Baselines
As documented in the repository's historical project notes (`ResultSummary.pdf`), previous standard architectures (2D U-Net, ResNet-34 U-Net, Swin-UNETR, and 2D nnU-Net) suffered from **baseline collapse (Dice ≈ 0.30)** due to:
- **Extreme Class Imbalance**: Ischemic infarcts often occupy less than $0.5\%$ of the total intracranial volume. Slices without lesions bias 2D models toward predicting 100% background.
- **Lack of Inter-slice Memory**: 2D slice-wise training ignores 3D spatial continuity. Faint lesions on peripheral slices are missed without context from core slices.
- **Inadequate Contrast Windowing**: Sub-optimal Hounsfield Unit (HU) mapping conceals early cytotoxic edema.

**MedSAM-2 may help address these limitations** by:
1. Leveraging foundation medical priors trained on millions of masks.
2. Using **Hiera vision encoders** with **3D temporal/volumetric memory attention**. An anchor prompt on a primary lesion slice dynamically propagates forward and backward across all adjacent 3D slices through the video predictor memory bank.
3. Enabling dual-prompting (multi-modal ADC/NCCT priors, automated bounding boxes, or interactive clinician point-clicks).

---

## 2. APIS Dataset Deep-Dive & Physics

### 2.1 Dataset Inventory & Modalities
The workspace `APIS_Dataset/` contains **60 patient studies** (`train_000` to `train_059`).
For each patient `train_XXX`, three core volumes exist:

| Volume | Modality / File Path | Dimensionality & Spacing | Clinical Value & Physical Interpretation |
|---|---|---|---|
| **NCCT** | Non-Contrast CT<br>`train_XXX_ncct.nii` (or `.gz`) | Native: $568\times 455\times 26$ to $256\times 256\times 26$<br>Voxel: $\sim 0.5\text{--}0.95\,\text{mm}$ in-plane, $6.0\text{--}6.5\,\text{mm}$ slice thickness | First-line emergency imaging. Rapid, ubiquitous, rules out intracranial hemorrhage (ICH). Acute ischemia manifests subtly as mild hypoattenuation ($20\text{--}30\,\text{HU}$) due to cytotoxic water accumulation. |
| **ADC** | Apparent Diffusion Coefficient<br>`train_XXX_adc.nii` (or `.gz`) | Co-registered with NCCT<br>Matched voxel dimensions & slice stack | Diffusion-weighted MRI (DWI) derivative. The gold standard for acute core. Acute cellular swelling restricts water movement, appearing hypointense (dark) with high contrast. |
| **Mask** | Expert Annotation<br>`masks/train_XXX_r1_mask.nii` (or `.gz`) | Matched to NCCT & ADC grid ($Z \times Y \times X$) | Binary mask ($0 = \text{background}$, $1 = \text{ischemic infarct}$) manually delineated by expert neuroradiologists (Reader 1) with paired DWI/ADC reference. |

### 2.2 Critical Directory Anomaly Handled
- In `train_000` and `train_001`: `train_000_adc.nii` and `train_000_ncct.nii` were saved as **subdirectories** containing the corresponding `.nii` file inside.
- In `train_002` through `train_059`: `train_XXX_adc.nii` and `train_XXX_ncct.nii` (and `.nii.gz`) are standard files directly in the patient directory.
- *Pipeline Requirement*: The data loader must use a polymorphic resolver:
  ```python
  def resolve_nifti_path(patient_dir: str, modality: str) -> str:
      """Resolves direct file or nested directory quirk in APIS_Dataset."""
      candidates = [
          os.path.join(patient_dir, f"{os.path.basename(patient_dir)}_{modality}.nii.gz"),
          os.path.join(patient_dir, f"{os.path.basename(patient_dir)}_{modality}.nii"),
          os.path.join(patient_dir, f"{os.path.basename(patient_dir)}_{modality}.nii", f"{os.path.basename(patient_dir)}_{modality}.nii"),
          os.path.join(patient_dir, f"{os.path.basename(patient_dir)}_{modality}.nii.gz", f"{os.path.basename(patient_dir)}_{modality}.nii.gz"),
      ]
      for path in candidates:
          if os.path.isfile(path):
              return path
      raise FileNotFoundError(f"Cannot resolve {modality} in {patient_dir}")
  ```

### 2.3 Radiometry & CT Windowing Physics (Brain vs. Bone)
The previous knee CT pipeline in `pipeline_medsam2_3d/` used a **bone window** ($\text{Center} = +400\,\text{HU}, \text{Width} = 1500\,\text{HU}$). 
**Using bone windowing on brain CT will completely erase brain tissue and stroke lesions!**
Normal brain parenchyma has narrow density differences:
- Gray Matter: $35\text{--}40\,\text{HU}$
- White Matter: $25\text{--}30\,\text{HU}$
- Ischemic Core Edema: $15\text{--}25\,\text{HU}$ (subtle shift of only $5\text{--}15\,\text{HU}$!)
- Cerebrospinal Fluid (CSF): $0\text{--}10\,\text{HU}$
- Acute Blood: $+60\text{--}80\,\text{HU}$
- Calvarial Bone: $> +700\,\text{HU}$

#### Mathematical Windowing Function:
$$\text{Pixel}_{\text{norm}} = \text{clip}\left(\frac{\text{HU} - (\text{Center} - \text{Width}/2)}{\text{Width}}, 0, 1\right) \times 255$$

#### Recommended Multi-Channel Windowing Schemes for MedSAM-2:
MedSAM-2 expects a 3-channel (RGB) input at $512 \times 512$:
1. **Scheme A — Dual-Window Brain Composite (NCCT-Only Inference)**:
   - **Channel R (Standard Brain Window)**: $W = 80\,\text{HU}, C = 40\,\text{HU}$ (range: $[0, 80]\,\text{HU}$). Captures whole-brain morphology, ventricles, and hemispheres.
   - **Channel G (Narrow Stroke Window)**: $W = 30\,\text{HU}, C = 32\,\text{HU}$ (range: $[17, 47]\,\text{HU}$). Maximizes contrast between early ischemic edema and normal cortex.
   - **Channel B (Wide Subdural/Parenchymal Window)**: $W = 150\,\text{HU}, C = 50\,\text{HU}$ (range: $[-25, 125]\,\text{HU}$). Distinguishes hemorrhages and calvarial boundaries.
2. **Scheme B — Multi-Modal Fusion (NCCT + Paired ADC)**:
   - **Channel R**: NCCT Standard Brain Window ($[0, 80]\,\text{HU}$).
   - **Channel G**: NCCT Stroke Window ($[17, 47]\,\text{HU}$).
   - **Channel B**: Normalized ADC MRI ($0.5\text{--}99.5\text{ percentile clipped and scaled to }[0, 255]$). Provides direct diffusion restriction contrast.

---

## 3. System Architecture Plan

### 3.1 Visual Flowchart (Text / ASCII Architecture)
```
+---------------------------------------------------------------------------------------------------+
|                            RAW APIS DATASET (NCCT, ADC, Mask NIfTI)                               |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
| PHASE 1: PREPROCESSING & MULTI-CHANNEL WINDOWING                                                  |
|  * Polymorphic Path Resolver (handles train_000/001 nested subdirs vs train_002-059 direct files) |
|  * Canonical Reorientation (RAS+) & Voxel Resampling                                              |
|  * Multi-Channel Fusion: Ch 0 = Brain Window [0, 80 HU]                                          |
|                          Ch 1 = Stroke Window [17, 47 HU]                                         |
|                          Ch 2 = Normalized ADC MRI (or Subdural Window [-25, 125 HU])             |
|  * Ordered 512x512 JPEG Slice Generation (00000.jpg ... final slice)                              |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
| PHASE 2: TIER 1 - INTRACRANIAL BRAIN EXTRACTION (SKULL STRIPPING)                                 |
|  * Thresholding [0, 80 HU] + 3D Morphological Opening & Largest Connected Component               |
|  * Output: 3D Binary Brain Envelope (eliminates calvarial bone, scalp & external noise)           |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
| PHASE 3: PROMPTING ENGINE                                                                         |
|  [Mode A] Auto-YOLO Detector: Brain-trained YOLOv11/12 box prompt on axial slice                  |
|  [Mode B] Multi-Modal ADC Prior: Diffusion-restriction anomaly box transfer to NCCT              |
|  [Mode C] Interactive Clinician Prompt: Single point-click or bounding box on anchor slice        |
|  [Mode D] Oracle Ground-Truth Prior: Delineated anchor box for theoretical upper-bound benchmark  |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
| PHASE 4: TIER 2 - MEDSAM-2 3D VIDEO MEMORY ENGINE                                                 |
|  * Model: Meta SAM 2.1 Hiera Vision Transformer (MedSAM2_latest.pt)                               |
|  * Video Predictor: build_sam2_video_predictor (tracks axial slice stack as video frames)         |
|  * Memory Conditioning on Anchor Frame -> Bidirectional Attention across all 3D Slices           |
|  * Generates per-slice probabilistic mask logits                                                  |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
| PHASE 5: 3D VOLUMETRIC POSTPROCESSING & REFINEMENT                                                |
|  * Brain Mask Boundary Clipping: Mask_clean = Mask_MedSAM2 x Brain_Envelope                       |
|  * 3D Connected Component Filtering (removes artifacts < 10 voxels, retains micro-infarcts)       |
|  * Optional: Multi-view (Axial + Coronal) consensus intersection                                  |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
| PHASE 6: 3D RECONSTRUCTION & CLINICAL BENCHMARKING                                                |
|  * Reconstruct 2D slice stack into 3D NIfTI (.nii.gz) preserving native APIS header & spacing     |
|  * 3D Volumetric Metrics: True 3D Dice (DSC), 3D Jaccard (IoU), 95% Hausdorff Distance (HD95)    |
|  * Quantitative JSON Report & Multi-planar Visual Overlay Previews (Axial, Coronal, Sagittal)    |
+---------------------------------------------------------------------------------------------------+
```

### 3.2 Mermaid Architecture Diagram
```mermaid
flowchart TD
    A["Raw APIS Patient Data (NCCT, ADC, Mask NIfTI)"] --> B["Phase 1: Ingestion & Preprocessing"]
    
    subgraph P1["Phase 1: Preprocessing"]
        B --> B1["Polymorphic Path Resolver"]
        B1 --> B2["RAS Canonical Reorientation"]
        B2 --> B3["Multi-Channel Brain Windowing"]
        B3 --> B4["Slice Extraction & 512x512 Resizing"]
    end

    B4 --> C["Phase 2: Intracranial Skull Stripping"]
    
    subgraph P2["Phase 2: Brain Extraction"]
        C --> C1["Threshold & Morphological Closure"]
        C1 --> C2["Intracranial Brain Mask"]
    end

    C2 --> D["Phase 3: Prompt Generation"]
    
    subgraph P3["Phase 3: Prompting Engine"]
        D --> D1["Mode A: Auto-YOLO Detector Box"]
        D --> D2["Mode B: Multi-Modal ADC Prior"]
        D --> D3["Mode C: Key-Slice Point/Box Click"]
        D --> D4["Mode D: Oracle GT Bounding Box"]
    end

    D1 --> E["Phase 4: MedSAM-2 3D Video Memory Engine"]
    D2 --> E
    D3 --> E
    D4 --> E

    subgraph P4["Phase 4: MedSAM-2 Core Engine"]
        E --> E1["Hiera Vision Backbone"]
        E1 --> E2["Memory Conditioning on Key Frame(s)"]
        E2 --> E3["Bidirectional Memory Attention Across 3D Slices"]
        E3 --> E4["Mask Decoder & Logit Generation"]
    end

    E4 --> F["Phase 5: 3D Volumetric Postprocessing"]
    
    subgraph P5["Phase 5: Refinement"]
        F --> F1["Intracranial Boundary Clipping"]
        F1 --> F2["3D Connected Component Filtering"]
        F2 --> F3["Gaussian Surface Smoothing"]
    end

    F3 --> G["Phase 6: 3D Reconstruction & Evaluation"]
    
    subgraph P6["Phase 6: Output & Validation"]
        G --> G1["2D Slices Stacking to 3D NIfTI Volume"]
        G1 --> G2["3D Volumetric Metrics: Dice, IoU, HD95"]
        G2 --> G3["JSON Reports & Slice Overlay Previews"]
    end
```

---

## 4. Phase-by-Phase Technical Implementation

### Phase 1: Ingestion, Multi-Channel Windowing & Slicing
- **Input**: `APIS_Dataset/train_XXX/`
- **Transforms**:
  1. Load NIfTI volumes using `nibabel` or `SimpleITK`.
  2. Ensure identical spatial orientation: canonicalize to `RAS+` coordinate system.
  3. Extract axial slices along the Z-axis ($Z = 0 \dots D-1$).
  4. Form 3-channel composite images for each slice $z$:
     $$I_z(x, y, 0) = \text{Window}_{\text{Brain}}(\text{NCCT}_z(x, y))$$
     $$I_z(x, y, 1) = \text{Window}_{\text{Stroke}}(\text{NCCT}_z(x, y))$$
     $$I_z(x, y, 2) = \text{Normalize}(\text{ADC}_z(x, y)) \quad \text{or} \quad \text{Window}_{\text{Subdural}}(\text{NCCT}_z(x, y))$$
  5. Bilinear resize to $512 \times 512$ with aspect-ratio preserving padding.
  6. Export zero-padded JPEG frames: `00000.jpg` through the actual final slice. The bundled video-directory loader does not accept PNG; a lossless alternative requires a verified loader change.

### Phase 2: Whole Brain Segmentation (Skull Stripping)
- Isolate the brain parenchyma to prevent false positives in bone or extracranial tissues:
  ```python
  def extract_brain_mask_3d(ncct_volume: np.ndarray) -> np.ndarray:
      # Brain tissue HU range: 0 to 80 HU
      brain_voxels = (ncct_volume >= 0) & (ncct_volume <= 80)
      # 3D morphological opening to break dura/scalp bridges
      opened = scipy.ndimage.binary_opening(brain_voxels, structure=np.ones((3, 3, 3)))
      # Retain largest 3D connected component (the brain)
      labeled, num_features = scipy.ndimage.label(opened)
      counts = np.bincount(labeled.flat)
      largest_component = (labeled == np.argmax(counts[1:]) + 1)
      # 3D morphological closing and hole filling
      brain_mask = scipy.ndimage.binary_closing(largest_component, structure=np.ones((5, 5, 5)))
      brain_mask = scipy.ndimage.binary_fill_holes(brain_mask)
      return brain_mask.astype(np.uint8)
  ```

### Phase 3: Prompting Engine Strategies
MedSAM-2 is prompt-driven. The proposed 3D workflow uses prompts on 1 or 2 **anchor slices** and propagates segmentation across the available slice stack. Four complementary prompting strategies are planned:

1. **Strategy A: ADC Prior Auto-Prompting (Multi-Modal Transfer)**:
   - In paired scans, the infarct is conspicuous on ADC.
   - Threshold normalized ADC ($< 620 \times 10^{-6}\,\text{mm}^2/\text{s}$ or bottom 5% intensity inside the brain mask).
   - Compute bounding box: $[x_{\min} - \delta, y_{\min} - \delta, x_{\max} + \delta, y_{\max} + \delta]$ with 5-pixel padding on the slice with maximum lesion area.
   - Use this box as the seed prompt on MedSAM-2 for NCCT propagation!
2. **Strategy B: YOLO Detector Auto-Prompting (NCCT-Only)**:
   - Train an ultralytics YOLO (v11n or v12n) detector on NCCT 2D stroke window slices with bounding boxes derived from `train_XXX_r1_mask.nii`.
   - YOLO detects candidate lesion boxes on axial slices.
   - Link detections across slices into 3D tracks (as demonstrated in the knee CT project `pipeline_medsam2_3d/inference_medsam2_3d.py`).
   - Pick the highest-confidence slice as the anchor box prompt for MedSAM-2.
3. **Strategy C: Interactive Clinician Point-Click**:
   - The user or radiologist clicks a single point inside the suspected infarct on any slice.
   - MedSAM-2 initializes memory at that frame and propagates throughout the 3D volume.
4. **Strategy D: Oracle / Ground-Truth Simulation (Benchmarking)**:
   - Derive the tight bounding box or centroid from `train_XXX_r1_mask.nii` on the slice of largest lesion cross-section.
   - Evaluates the upper bound of MedSAM-2's 3D segmentation capabilities.

### Phase 4: MedSAM-2 3D Video Memory Propagation
Using the SAM 2.1 video predictor (`build_sam2_video_predictor`):
```python
from sam2.build_sam import build_sam2_video_predictor

# 1. Initialize predictor
predictor = build_sam2_video_predictor(config_file, checkpoint_path, device=device)

# 2. Initialize video state with 3D slice directory
inference_state = predictor.init_state(video_path=slice_dir)

# 3. Add anchor prompt on the key slice (frame_idx = anchor_slice)
_, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
    inference_state=inference_state,
    frame_idx=anchor_slice,
    obj_id=1,
    box=anchor_bbox,
)

# 4. Propagate bidirectional through the entire 3D volume
video_segments = {}
for reverse in (False, True):
    for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
        inference_state, start_frame_idx=anchor_slice, reverse=reverse
    ):
        video_segments[out_frame_idx] = {
            out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy().squeeze()
            for i, out_obj_id in enumerate(out_obj_ids)
        }
```

### Phase 5: 3D Volumetric Postprocessing
1. **Intracranial Mask Filtering**:
   $$\text{Mask}_{\text{clean}}(x, y, z) = \text{Mask}_{\text{MedSAM2}}(x, y, z) \times \text{BrainMask}(x, y, z)$$
   Eliminates all false-positive leakage into cranial bone, sinuses, scalp, or background.
2. **Micro-Lesion Retention vs. Noise Removal**:
   - As observed in `ResultSummary.pdf`, setting minimum object size to 50 pixels erases real micro-infarcts.
   - Use 3D connected components with a conservative threshold: discard clusters $< 10$ contiguous voxels ($< 0.05\,\text{cm}^3$).
3. **Multi-View Intersection (Optional)**:
   - For ambiguous cases, run MedSAM-2 independently on Axial and Coronal slices, then compute intersection or majority vote in 3D:
     $$\text{Mask}_{\text{final}} = \text{Mask}_{\text{axial}} \cap \text{Mask}_{\text{coronal}}$$

### Phase 6: 3D Evaluation & Benchmarking
To avoid the "empty slice smoothing loophole" and provide clinically meaningful evaluation:
1. **3D Volumetric Dice Similarity Coefficient (DSC)**:
   $$\text{DSC} = \frac{2 |P \cap G|}{|P| + |G| + \epsilon}$$
   *(Computed across the full 3D volume, not averaged over empty 2D slices)*.
2. **3D Intersection over Union (IoU / Jaccard Index)**:
   $$\text{IoU} = \frac{|P \cap G|}{|P \cup G| + \epsilon}$$
3. **95th Percentile Hausdorff Distance (HD95)**:
   Measures boundary distance between predicted lesion contour and ground truth.
4. **Volume Correlation & Error**:
   $$\Delta V = |V_{\text{pred}} - V_{\text{gt}}| \quad (\text{in mL / cm}^3)$$

---

## 5. New Dedicated Architecture: `pipeline_medsam2_brain/`

To maintain clean separation from the legacy knee CT project, the new brain pipeline will reside in `pipeline_medsam2_brain/`:

```
c:\Users\ASUS\OneDrive\Desktop\SOP\
├── APIS_Dataset/                            # 60 patient datasets (train_000 to train_059)
│   ├── train_000/                           # NCCT, ADC, Masks
│   └── ...
├── pipeline_medsam2/                        # Base MedSAM2 repository & model weights
│   └── MedSAM2/
│       ├── checkpoints/
│       │   └── MedSAM2_latest.pt            # Pretrained SAM 2.1 Hiera weights (156 MB)
│       └── sam2/                            # Core SAM2 model library
├── pipeline_medsam2_brain/                  # [NEW] DEDICATED BRAIN SEGMENTATION PIPELINE
│   ├── configs/
│   │   └── brain_medsam2.yaml               # Pipeline hyperparameters & window configs
│   ├── src/
│   │   ├── dataset_resolver.py              # Robust path resolution for APIS files/subdirs
│   │   ├── ct_windowing.py                  # Brain & stroke windowing + multi-channel fusion
│   │   ├── skull_strip.py                   # Automated 3D brain extraction / parenchyma masking
│   │   ├── prompt_generator.py              # ADC priors, YOLO boxes, and GT oracle prompts
│   │   ├── medsam2_video_engine.py          # 3D MedSAM-2 video memory propagation runner
│   │   ├── postprocessor_3d.py              # Intracranial clipping, 3D connected components
│   │   └── metrics_3d.py                    # Volumetric Dice, IoU, HD95, volume error
│   ├── extract_brain_dataset.py             # Preprocessing CLI: APIS -> 512x512 JPEG slice stacks
│   ├── train_brain_yolo.py                  # Optional: Train YOLOv11/12 on stroke boxes
│   ├── run_brain_inference_3d.py            # End-to-end 3D MedSAM-2 inference on APIS patients
│   └── evaluate_predictions.py              # Batch validation & clinical report generator
├── SOP_GUIDE.md                             # [THIS FILE] Complete documentation & SOP
└── Guide.md                                 # Legacy Knee CT guide (kept for reference)
```

---

## 6. What More Needs To Be Done & Execution Blueprint

| Step | Action Item | Technical Details & Deliverable | Status |
|---|---|---|---|
| **Step 1** | **Dataset Ingestion & Path Resolver** | Implement `dataset_resolver.py` to handle `train_000` & `train_001` nested folders and direct files in `train_002-059`. Parse headers, affine matrices, and voxel sizes. | Ready to execute |
| **Step 2** | **CT Windowing & Slice Preprocessing** | Implement `ct_windowing.py` and `extract_brain_dataset.py`. Convert 3D NCCT into 3-channel composite images (Brain window + Stroke window + ADC/Subdural) at $512\times 512$ resolution. | Ready to execute |
| **Step 3** | **Skull-Stripping Subsystem** | Implement `skull_strip.py`. Create whole-brain parenchyma masks to prevent false-positive segmentation outside the cranial cavity. | Ready to execute |
| **Step 4** | **Prompting Engine Implementation** | Implement `prompt_generator.py` supporting: (1) ADC prior detection, (2) Ground-Truth Oracle simulation for upper-bound analysis, and (3) Point-click anchor prompts. | Ready to execute |
| **Step 5** | **MedSAM-2 3D Inference Engine** | Implement `run_brain_inference_3d.py` using `build_sam2_video_predictor`. Propagate bidirectional memory across axial slices from anchor frames. | Ready to execute |
| **Step 6** | **3D NIfTI Rebuilder & Post-Processing** | Implement `postprocessor_3d.py` to clip masks by brain envelope, filter $<10$ voxel noise, and re-pack slices into NIfTI volumes preserving original APIS coordinate space. | Ready to execute |
| **Step 7** | **Volumetric 3D Validation & Benchmarking** | Implement `evaluate_predictions.py` calculating 3D Volumetric Dice, IoU, sensitivity, specificity, and volume error across the APIS cohort (train 48 / val 6 / test 6). | Ready to execute |

---

## 7. Step-by-Step Execution Commands

### 7.1 Environment Verification
Ensure dependencies are available. On Windows with Python:
```powershell
pip install nibabel SimpleITK scikit-image opencv-python pydicom ultralytics
```
*(PyTorch 2.10, torchvision, scipy, and pillow are already installed in the system environment).*

### 7.2 Running Phase 1: Preprocessing & Slice Extraction
Extract multi-channel brain-windowed slices for patient `train_000` and `train_001`:
```powershell
python pipeline_medsam2_brain/extract_brain_dataset.py `
    --data-dir APIS_Dataset `
    --patient-id train_000 `
    --output-dir pipeline_medsam2_brain/data/processed/train_000 `
    --use-adc
```

### 7.3 Running Phase 2 & 4: 3D MedSAM-2 Volumetric Segmentation
Run MedSAM-2 3D video propagation with automated ADC/Oracle anchor box:
```powershell
python pipeline_medsam2_brain/run_brain_inference_3d.py `
    --patient-dir pipeline_medsam2_brain/data/processed/train_000 `
    --medsam2-checkpoint pipeline_medsam2/MedSAM2/checkpoints/MedSAM2_latest.pt `
    --model-cfg configs/sam2.1_hiera_t512.yaml `
    --output-dir pipeline_medsam2_brain/results/train_000 `
    --prompt-mode oracle
```

### 7.4 Running Phase 6: Volumetric Evaluation
Evaluate the predicted 3D segmentation against ground-truth:
```powershell
python pipeline_medsam2_brain/evaluate_predictions.py `
    --pred-mask pipeline_medsam2_brain/results/train_000/train_000_pred_medsam2.nii.gz `
    --gt-mask APIS_Dataset/train_000/masks/train_000_r1_mask.nii `
    --output-json pipeline_medsam2_brain/results/train_000/eval_report.json
```

---

## 8. Summary Table: APIS Dataset vs. MedSAM-2 Strategy

| Dimension | Challenge in APIS Dataset | MedSAM-2 Strategic Solution |
|---|---|---|
| **Contrast** | Subtle hypoattenuation ($15\text{--}25\,\text{HU}$) on NCCT | Multi-channel composite ($R=\text{Brain}, G=\text{Stroke}, B=\text{ADC}$) |
| **Imbalance** | Small infarcts can occupy a tiny fraction of scan volume | Prompted focus + 3D memory bank; robustness must be measured experimentally |
| **Continuity** | Small lesions disappear on adjacent 2D slices | Bidirectional temporal attention carries memory across all slices |
| **Anatomy** | Cranial bone and scalp cause high-density artifacts | Automated Stage 1 Skull-Stripping restricts search space |
| **Multi-modality** | Paired NCCT and ADC available for all 60 subjects | Multi-modal prompt transfer (ADC seeds NCCT segmentation) |
| **Validation** | Past baselines used flawed 2D slice Dice | Full 3D Volumetric Dice, IoU, HD95, and absolute lesion volume ($\text{cm}^3$) |

---
*Created for the MedSAM2 Brain Segmentation Project — SOP & Architectural Blueprint.*
