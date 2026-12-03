# Local data

- `raw/<SeriesInstanceUID>/` holds DICOM files extracted from a single TCIA series.
- `manifests/pilot.json` holds exact patient/series matches, ordered time points, catalog estimates and fixed patient splits.
- `manifests/processed.json` adds success/failure and paths. `processed/` holds volumes in NPZ and rigid transforms in HDF5.
- The repository allowlists source and selected documentation. DICOMs, local identifiers, volumes, weights, caches, generated reports and environment files remain untracked.

TCIA publishes NLST images under CC BY 4.0 through [NLST](https://www.cancerimagingarchive.net/collection/nlst/) and its dedicated [NBIA guest API](https://wiki.cancerimagingarchive.net/display/Public/NBIA+Advanced+REST+API+Guide). The [Farina et al. Zenodo record](https://zenodo.org/records/16792855) publishes a 189.7 kB CSV with PatientID, Time, ID_nodule, i, j, k, Cancer, and series. It contains point annotations. No image volumes or segmentation masks are distributed in that file. Cite both datasets if used.

The verified join is exact on PatientID and series (DICOM SeriesInstanceUID), then distinct study UIDs and increasing study dates. The Time column identifies T0/T1/T2; use T0/T1 to keep one intended annual interval. Ambiguous or unmatched visits are skipped. Annotation coordinates and cancer labels never enter the model. Match counts and DICOM QC differ: only run training once the downloaded pairs pass geometry and overlap checks.

Preprocessing checks catalog slice counts and the patient, series, study, and study date on every DICOM slice. It resamples T0 linearly to 2 mm spacing in LPS orientation. T1 is mapped to the T0 grid with a six-degree-of-freedom Mattes mutual-information rigid registration. The transform and follow-up support mask are used only to build and score the supervised target. The T0 lung mask identifies interior air with a slice-wise fallback for scans connected to exterior air. This mask is approximate, and coverage checks measure the T1 field of view rather than anatomical correspondence. Inspect the three-plane QC images for residual misalignment. Breathing, reconstruction, interpolation and actual longitudinal change can all contribute to error.

An expanded manifest can preserve every existing split assignment. Use a separate output path with `src.data plan --extend-from data/manifests/pilot.json`, then use that same manifest for download and preprocessing. Keep all patient-level manifests and QC images local.
