# Annual CT patch registration review

Reviewed matched axial, coronal and sagittal slices in eight previously scored development patients. The original registration used centered whole-volume rigid initialization, Mattes mutual information with 32 bins and 25% regular sampling, and two resolution levels. The comparison held the baseline-derived crop and scoring geometry fixed. Acquired through-plane spacing was 1.5–2.5 mm.

The trial optimized one local rigid translation by mutual information inside the original valid patch. The advance protocol rejected shifts greater than 4 mm. The most visibly mismatched case proposed a 12.21 mm shift and was excluded from the refinement comparison. Its original-frame case remains in the forecast comparison. The images show local airway and vessel position differences. The relative contribution of inspiration, acquisition, residual misalignment and real change is unresolved.

| Mean on seven accepted pairs | Original rigid | With local translation |
|---|---:|---:|
| Matched CT MAE | 82.83 HU | 73.04 HU |
| Symmetric automatic airway centerline distance | 2.065 mm | 1.890 mm |
| Symmetric automatic vessel centerline distance | 2.409 mm | 2.216 mm |

Both structure distances improved on six of seven accepted cases. Each comparison used the shared intersection, which retained 93.9–98.0% of the original valid crop. Mean distances were measured between separately segmented earlier and later anatomy and serve as alignment proxies. The translation preserves distances and topology in physical space. Mask resampling can affect thin structures, and preservation of individual nodules was unverified because this cohort lacks matched nodule landmarks. The result supports further landmark validation. The forecast trial uses the existing registration for its matched comparison.

Reproduce from the repository root with `python -m src.validate_branch_alignment alignment`. Patient-level measurements, images, training arrays and checkpoints stay in ignored local directories.
