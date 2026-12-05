# Anatomy data expansion

The next annual patch experiment has six additional NLSTx earlier/follow-up pairs available for training. The roster excluded all patients in the existing manifests before selecting cases. Each pair has a published same-nodule link and exact CT series matches. The 12 series occupied 864,646,158 estimated catalog bytes. All six pairs passed the existing rigid registration and coverage checks. Airway and vessel supervision for these pairs still requires segmentation and quality review.

Three additional noncontrast AirRC CTs provide human-reviewed airway lumen, airway wall, artery and vein reference masks. The 304,372,818-byte catalog estimate covers the source CTs. Each matched its published series and passed label-class and physical-coverage checks. These single-visit scans are reserved for evaluating segmentation and are outside longitudinal model training.

From the repository root, run the following with the LungTwin virtual environment:

```powershell
python -m src.plan_anatomy_expansion
python -m src.data download --approve --manifest data/manifests/nlstx-anatomy-expansion.json --max-gib 2 --workers 4
python -m src.download_airrc_expansion
python -m src.preprocess --manifest data/manifests/nlstx-anatomy-expansion.json --qc-manifest data/manifests/nlstx-anatomy-expansion-processed.json --workers 2
```

The AirRC downloader expects the previously verified publisher label archives and metadata under the local raw data folder. Rosters, images, labels, and per-case quality checks stay under the ignored data and reports directories.
