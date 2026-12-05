# Short-interval CT catalog audit

The TCIA public series catalog returned the following candidates for chest CT studies 60–120 days apart. The audit selected one series per study by slice count after a description filter. These counts are a metadata prescreen. A patient can contribute multiple overlapping pairs.

| Collection | CT series checked | Candidate patients | Candidate pairs | Sum of pair series sizes |
|---|---:|---:|---:|---:|
| CPTAC-LSCC | 213 | 1 | 3 | 0.71 GB |
| CMB-LCA | 2,373 | 50 | 129 | 34.87 GB |
| CPTAC-LUAD | 406 | 1 | 2 | 0.49 GB |

The size column can count a series more than once. An imaging pilot would require a unique-series estimate. Full lung coverage and comparable reconstructions would need checking before scoring. These collections comprise patients with diagnosed cancer and include standard-of-care imaging. Treatment between scans and linked screening nodule labels were unverified. The public catalogs support a short-interval imaging feasibility study, with insufficient evidence for a screening forecast cohort. [CPTAC-LSCC](https://www.cancerimagingarchive.net/collection/cptac-lscc/) · [CMB-LCA](https://www.cancerimagingarchive.net/collection/cmb-lca/) · [CPTAC-LUAD](https://www.cancerimagingarchive.net/collection/cptac-luad/)

CSTL publishes longitudinal CTs with nodule boxes. The annotation CSV checked during the previous audit had patient and image fields but lacked elapsed scan dates. Exact intervals and reviewed incident-negative coverage remain unverified. [CSTL release](https://zenodo.org/records/12582356) · [Data descriptor](https://www.nature.com/articles/s41597-024-03851-7)

Reproduce from the repository root with `python -m src.audit_short_ct_catalog`. The aggregate table is shareable. The generated pair rosters contain patient and series identifiers and stay local under the ignored reports directory.
