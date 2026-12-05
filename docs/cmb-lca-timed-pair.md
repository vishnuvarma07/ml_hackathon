# CMB-LCA timed CT feasibility pilot

Requiring both studies to explicitly mention the chest, thorax, or lung and excluding PET descriptions retained 50 candidate pairs from 24 patients. The public series catalog reports a combined 13.70 GB for their unique series. This remains a description-based filter. It can admit reformat series, and it can miss thoracic scans with generic labels.

The pilot selected the smallest pair with both studies labeled CT_CHEST and both series labeled AXIAL. The catalog estimated 131,182,222 bytes. All downloaded slices agreed on their visit's relative day from enrollment, and the difference was 98 days. Both series had 0.703 × 0.703 × 2.5 mm spacing.

Rigid registration yielded 100% image support within the earlier automatic lung mask. Copy-forward scored 129.91 HU MAE in that mask. The registered automatic airway masks had 30.7% centerline recall, 28.1% precision and 69.9% Dice. The vessel masks had 31.3% recall, 29.5% precision and 53.1% Dice. Centerline matches used a 2 mm tolerance. The matched slices showed residual differences after rigid alignment.

The result establishes a timed imaging and registration example on one diagnosed cancer patient. Screening labels and treatment history for this interval are unverified. A screening forecast requires an appropriate cohort and separate validation. [CMB-LCA collection](https://www.cancerimagingarchive.net/collection/cmb-lca/)

Run `python -m src.audit_short_ct_catalog` followed by `python -m src.validate_short_ct_pilot`. Review the estimated size and selected series before downloading. Source DICOMs, scan identifiers, image overlays and masks stay in ignored local directories.
