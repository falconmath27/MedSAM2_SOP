# 3D Knee CT Bone Segmentation — Project Guide

## In one minute

This project finds the knee bones in a CT scan and produces a **3D mask**: a volume marking which parts belong to bone. It uses **YOLO** to find likely bone locations and **MedSAM2** to trace their shapes across neighboring CT slices. Results from different viewing directions can be combined and compared with a reference mask.

This folder is the **3D pipeline**. The sibling `pipeline_medsam2/` folder contains the MedSAM2 code and checkpoint it uses. Here, `p15` means patient 15; the same pattern is used for other patients.

## A few useful terms

| Term | Plain meaning |
| --- | --- |
| CT / DICOM | The original scan, usually stored as many ordered image slices. |
| Axial / coronal / sagittal | Looking at the volume from the top / front / side. |
| Mask or segmentation | An image or volume where marked pixels are the predicted bone area. |
| Bounding box | A rectangle telling the model roughly where a bone is. |
| NIfTI (`.nii.gz`) | A 3D medical-image file with spatial position and orientation. |
| Ground truth | A reference segmentation used for training or comparison. |
| IoU | Overlap score: shared marked area divided by the total marked area in either mask. Higher is better. |

## How the work flows

1. **Prepare the scans.** `dicom_metadata.py` reads slice positions so DICOM images stay in the right order. `extract_pngs.py` builds a CT volume, applies a bone-friendly brightness window, and exports PNG slices in all three views.
2. **Prepare training labels.** `extract_masks.py` turns a reference NIfTI mask into 2D mask PNGs. `bbox_from_masks.py` turns each separate marked region into a YOLO box; `bbox_from_masks_erosion.py` can split bones joined by a thin bridge. The training notebooks use these images and boxes to train YOLO models. The `preview_masks.py` and `preview_bbox.py` scripts create visual checks.
3. **Find and follow bones.** `inference_medsam2_3d.py` runs YOLO on the CT slices, removes weak or duplicate detections, separates left and right, and links boxes across slices into bone tracks.
4. **Draw full masks.** For each track, the script chooses a clear slice as a prompt. MedSAM2 then spreads the bone mask forward and backward through the slice stack. It processes overlapping chunks to fit GPU memory, adds periodic prompts, and merges the results into per-slice masks.
5. **Rebuild 3D results.** `2d_to_nifti.py` stacks the mask PNGs into a NIfTI volume using DICOM geometry or a reference NIfTI header. Correct orientation matters: the mask must line up with the CT in all three views.
6. **Combine and check.** `merge_axial_sagittal_intersection_nifti.py` keeps only voxels marked in both axial and sagittal results. Other saved examples include three-view intersections and majority-vote masks. `smooth_mask_nifti.py` optionally softens jagged edges. `compute_nifti_iou.py` measures overlap overall, by side, and by slice group after aligning volumes.

`run_batch_inference_and_nifti.py` automates the inference and NIfTI-conversion steps for a configured list of patients and views.

## What is in this folder?

| Path or pattern | What it contains |
| --- | --- |
| `p15_extracted_pngs/`, `p15_extracted_masks/` | CT slice PNGs and reference-mask PNGs; other patients use their own `p<number>_...` folders. |
| `p15_labels/`, `p15_labels_erosion/` | YOLO training boxes made from reference masks. |
| `p15_preview_masks/`, `p15_preview_bbox/` | Images for visually checking masks and boxes against CT slices. |
| `train_yolov12n_selected_patients*.ipynb` | Notebooks for preparing data and training/validating YOLO detectors. |
| `runs_yolo12/`, `weights/`, `models/` | Training runs and model checkpoints. |
| `p15_3d_axial_segmentation_*.nii.gz` | One 3D prediction made from axial slices; sagittal and coronal files follow the same naming. |
| `p15_3d_intersection_*.nii.gz`, `p15_3d_majority_*.nii.gz` | Combined predictions from multiple views. |
| `postprocessed_p15_3d/` | Patient 15 masks refined with CT intensity (HU) information. |
| `p15_*iou_report*.json` | Saved numerical overlap reports. |
| `batch_logs/` | Logs from automated runs. |

The patient 15 files are examples, not a claim that every view or combination exists for every patient.

## Viewing a result in ITK-SNAP

Open the **original CT volume** as the main image, then open a matching `p<number>_3d_...segmentation...nii.gz` file as a segmentation. Check the overlay in axial, coronal, and sagittal views. For patient 15, `p15_3d_intersection_all_N10_conf05_iou05.nii.gz` is one combined result to inspect. Save manual corrections to a **new** NIfTI file.

The original CT or DICOM data and reference NIfTI files are not present in this folder. The scripts refer to external patient data, including files such as `Pat15segbonecomplete.nii`. A predicted mask alone cannot show whether it aligns with the anatomy.

## Running it on another machine

This is a research pipeline, not a ready-to-run installer. Several scripts contain absolute Linux paths under `PROJECT_ROOT` and patient-specific defaults. Before running them, point those paths to your local data and outputs; provide the DICOM series, any reference mask used for training/evaluation, YOLO weights, and the MedSAM2 checkpoint. The inference script is configured for CUDA GPU use. Run the preparation, training, inference, reconstruction, and evaluation stages in the order above; review the outputs visually before trusting an IoU score.

## Current result and main caution

The project notes report directional and combined volumes for several patients. For one patient 15 smoothed axial–sagittal result, the reported overall IoU was **0.5963**; the right side scored **0.8683**, while the left side scored **0.0000**. That uneven result points to a possible side or orientation alignment problem. It is an example result, not a general accuracy figure. The next priority is to verify CT-to-mask alignment and left/right orientation, then improve tracking and prompts where detections are sparse.
