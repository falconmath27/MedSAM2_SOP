# Professor walkthrough: ASPECTS atlas registration

## A short explanation to say aloud

“My project transfers the standard ASPECTS brain territories onto a patient's
3D non-contrast CT using atlas-based registration.

I started with existing registration code from our Harvard-Oxford experiment.
I reused its preprocessing and registration functions, but replaced the reference
inputs with the Johns Hopkins ASPECTS atlas and its matching b0 brain template.
I verified their dimensions, physical coordinates and label dictionary first.

The template is the reference brain image used to find alignment. The atlas is
the corresponding map of named regions. The patient CT is the fixed image;
the reference template is moved to match it.

First, I emphasize brain soft-tissue intensities in the CT. Then affine registration
moves, rotates and stretches the template as a whole. If the basic output checks
pass, nonlinear registration makes additional local shape adjustments. Both use
mutual information because MRI and CT have different intensity patterns.

I apply the resulting transformation to the atlas labels using label-preserving
interpolation. This creates a separate 3D label map on the patient's original CT
grid. The CT itself stays unchanged.

There are ten ASPECTS territories in each hemisphere: caudate, lentiform nucleus,
internal capsule, insula and M1 to M6. The output therefore has twenty target
labels. I check their presence, geometry, left/right ordering and region volumes,
and inspect colored overlays on the CT.

The first patient produced all twenty regions with both registration methods.
Nonlinear registration improved the alignment metric slightly, but some boundary
mismatches remain. This is an atlas-derived research segmentation, not manually
annotated ground truth. I have now added batch support for all sixty patients;
their registrations and anatomical quality still need to be assessed.”

## How the code works

```text
Patient CT + JHU reference template
                 |
      Intensity preprocessing
                 |
        Affine registration
                 |
   Optional nonlinear refinement
                 |
     Template-to-CT transformation
                 + original JHU ASPECTS label atlas
                 |
       Label-preserving transfer
                 |
  3D ASPECTS labels on original CT grid
                 |
      Checks, statistics and overlays
```

- `configs/aspects_registration.json`: input paths and registration settings.
- `src/task7_prompt_generators.py`: reused CT loading, preprocessing, registration
  and geometry checks. Its old bounding-box generation is not called here.
- `scripts/run_aspects_single_case.py`: verifies JHU labels, selects patients,
  runs registration, transfers labels, saves figures and records batch outcomes.

The reference atlas has values 0..21. The supplied lookup and exact source voxel
counts verify IDs 1..20 as ASPECTS regions. ID 21 is named “brain”; it is preserved
in the full transferred atlas but becomes background in the ASPECTS-only output.

## What to show

1. `overview.png`: CT, template, registered template and colored region overlay.
2. `affine_vs_nonlinear.png`: both results on the same patient slices.
3. `individual_regions.png`: separate views of the twenty regions.
4. Original CT plus `aspects_on_ct.nii.gz` in 3D Slicer: scroll through the full
   volume with the labels overlaid, rather than viewing the mask alone.

## Questions to be ready for

**Where is MedSAM2 used?** It is not used in this experiment. The current output
comes entirely from atlas registration and label transfer. No training is done.

**Is this registration or segmentation?** Registration estimates how the reference
brain aligns with the patient. Transferring the anatomical atlas through that
alignment produces atlas-based segmentation, also called anatomical parcellation.

**Does 20/20 mean correct segmentation?** No. It means every target label is present.
It does not prove that the boundaries are correctly positioned.

**Why not reuse the Harvard transformation?** It was calculated for a different
reference brain. The registration code is reusable, but the JHU-to-patient
transformation must be estimated using the correct JHU template.

**Is nonlinear better?** It allows more flexible alignment. The first case had a
slightly better mutual-information value, but this does not prove better anatomical
accuracy. Both outputs need review.

**What are the limitations?** MRI-to-CT appearance differences, coarse CT slice
spacing and patient variation can cause misalignment. Some peripheral labels in
the first case reach the skull boundary. We have no independent anatomical ground
truth, so we do not claim Dice accuracy or clinical validation. No stroke lesions
or ASPECTS scores are computed.
