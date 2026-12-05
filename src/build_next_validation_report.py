"""Write a shareable scorecard from aggregate experiment outputs only."""
from pathlib import Path

from src.target_cycle import read


def main():
    root = Path("reports/next-validation")
    rows = read(root / "catalog-summary.json")
    lines = ["# LungTwin follow-up validation", "", "## Short-interval imaging", "",
             "| Collection | CT series | Patients with date candidates | Candidate pairs |",
             "|---|---:|---:|---:|"]
    for row in rows:
        if "candidate_pairs" in row:
            lines.append(f"| {row['collection']} | {row['ct_series']} | {row['candidate_people']} | {row['candidate_pairs']} |")
    lines += ["", "The above are date and description matches. Treatment history, full thoracic coverage and paired "
              "screening nodule references remain unverified. Requiring both CMB-LCA descriptions to identify "
              "chest or lung and excluding PET descriptions leaves 50 candidates across 24 patients. The public CSTL "
              "5 mm annotation archive provides series IDs, coordinates and diameter. It provides no date or interval "
              "field. Screening forecast metrics are pending a usable cohort.", ""]
    if (root / "short-pilot-result.json").exists():
        pilot = read(root / "short-pilot-result.json")
        lines += [f"One CMB-LCA axial CT pair had a verified {pilot['days']:.0f}-day DICOM interval, "
                  f"{pilot['mask_coverage']:.1%} coverage and {pilot['copy_lung_mae_hu']:.2f} HU copy-forward error. "
                  "This measured acquisition and registration feasibility in one cancer patient with unknown treatment.", ""]
        if "airways" in pilot and "vessels" in pilot:
            lines += [f"The automatic masks on the two scans had {pilot['airways']['recall']:.1%} airway and "
                      f"{pilot['vessels']['recall']:.1%} vessel centerline recall within 2 mm after rigid registration. "
                      "These figures reflect a mixture of registration, scan acquisition, anatomy change and segmentation.", ""]
    lines += [
              "## Annual airway and vessel validation", "",
              "The candidate retained 50% of the fine-grid boundary checkpoint's predicted CT change. It used "
              "only baseline CT information. The baseline centroid crop, 2 mm matching tolerance and the native "
              "follow-up automatic references followed the original scoring protocol. This is development validation.", ""]
    branch = root / "branches"
    decision = "Full-volume testing requires a completed comparison with consistent branch gains."
    if (branch / "aggregate.json").exists():
        completed = read(branch / "patients.local.json")
        scored = [row for row in completed if "metrics" in row]
        lines.extend([f"{len(completed)} of eight planned patients processed, {len(scored)} scored, "
                      f"{len(completed)-len(scored)} excluded.", "",
                      "| Metric | N | Blend | Boundary forecast | Current annual | Copy-forward | Stretch goal |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        targets = {"airways recall": "75%", "airways precision": "70%",
                   "vessels recall": "70%", "vessels precision": "70%"}
        methods = ("blend", "boundary", "Current annual", "Copy-forward fine")
        results = read(branch / "aggregate.json")
        vessel = results["vessels recall"]["blend_gain"]["Copy-forward fine"]
        hu = results["HU mae_hu"]["blend_gain"]["Copy-forward fine"]
        if len(completed) == 8 and vessel and vessel["losses"] == 8 and hu and hu["wins"] == 8:
            decision = ("The blend improved matched CT error versus copy-forward in all eight cases. "
                        "Copy-forward recovered more vessel centerline points in every case. "
                        "The blend did not pass the branch criterion for full-volume testing.")
        for key, row in results.items():
            means = row["means"]
            values = [format(means[m], ".2f" if key.startswith("HU") else ".1%")
                      if m in means else "—" for m in methods]
            lines.append(f"| {key} | {row['paired_patients']} | {' | '.join(values)} | {targets.get(key, '—')} |")
        if scored:
            lines.append(f"\nScored runtime {sum(r['seconds'] for r in scored):.1f} seconds. "
                         f"Peak PyTorch allocation {max(r['gpu_allocated_mib'] for r in scored):.0f} MiB.")
            lines += ["", "The actual follow-up resampled to the fine grid provides an acquisition and segmentation control "
                      "against the automatic native reference. Its lateral recall was " + ", ".join(
                          f"{name} {sum(values)/len(values):.1%} ({len(values)} patients)" if values else f"{name} unmeasured"
                          for name in ("airways", "vessels")
                          for values in [[row["metrics"]["Actual fine"]["peripheral"][name]["recall"]
                                           for row in scored
                                           if row["metrics"]["Actual fine"]["peripheral"][name]["recall"] is not None]]) + "."]
        lines += ["", "Paired wins, losses and intervals are in the local aggregate JSON. "
                  "Automatic anatomy masks limit interpretation. The forecast was compared in patches.", ""]
    else:
        lines += ["GPU scoring is in progress. The executable froze eight patients outside the earlier branch experiment.", ""]
    reference = root / "airrc/result.json"
    lines += ["## Segmentation on recorded noncontrast CT", "",
              "AirRC version 6 provides 254 masks and exact CT series identifiers, including 22 scans marked "
              "noncontrast. The publisher files passed their size and MD5 checks. Thirteen exact noncontrast "
              "CT matches fit the pilot download cap and avoided local series overlap. The smallest catalog match "
              "was 74,224,060 bytes. [Reference release](https://doi.org/10.6084/m9.figshare.26878867)", ""]
    if reference.exists():
        data = read(reference)
        lines.extend(["| Segmentation grid | Structure | Overall recall | Precision | Dice | Lateral recall | Lateral precision |",
                      "|---|---|---:|---:|---:|---:|---:|"])
        native = root / "airrc/native-result.json"
        grids = [("1 mm label grid", data)]
        if native.exists():
            grids.append(("Native", read(native)))
        for grid, result in grids:
            for name, metric in result["results"].items():
                fields = ("recall", "precision", "dice", "lateral_recall", "lateral_precision")
                cells = [f"{metric[key]:.1%}" if metric.get(key) is not None else "—" for key in fields]
                lines.append(f"| {grid} | {name} | {' | '.join(cells)} |")
        lines += ["", "One recorded CT, scored across valid coverage. Segmenter training overlap is unknown. "
                  "The local overlay illustrates alignment and differences in the masks.", ""]
    else:
        lines += ["A segmentation result has yet to pass the verification checks.", ""]
    lines += ["## Annual nodules", "",
              "On seven common measurable cases, the fixed half-strength size-change estimate scored 0.830 mm "
              "versus 0.806 mm for zero growth, 0.820 mm for the annual model, 1.356 mm for the patch and 1.605 mm "
              "for the real-scan detector. Four wins and three losses versus zero growth. The paired mean gain was "
              "−0.024 mm and the descriptive interval included zero. The size-change target is at most 1.0 mm and "
              "at least 20% better than zero growth.", "",
              "The annual new-lesion archive records 2/69 forecast matches, 2/69 for copy-forward, "
              "and 53/69 on actual scans. Stretch goal is 51% with a gain over copy-forward. The 14 later-visit reserve "
              "pairs and the 96-patient confirmation group were outside this run.", "",
              "## Full-volume readiness and next actions", "",
              "The annual demo uses cohort150.pt. " + decision + " The annual full-volume benchmark "
              "on 177 patients remains the relevant comparison for coverage, HU error and lung shape.", "",
              "1. Check eligibility on a timed short-interval roster, especially treatment dates, reconstruction and label coverage.",
              "2. Review local branch alignment, then test a forecast change designed to retain baseline anatomy without erasing local changes.",
              "3. Add verified linked size measurements and adjudicated incident findings before independent confirmation.", "",
              "Run from the repository root with the LungTwin environment. Use `python -m src.audit_short_ct_catalog`, "
              "`python -m src.validate_branch_blend`, `python -m src.validate_airrc`, "
              "`python -m src.validate_airrc --score`, and `python -m src.validate_growth_shrinkage`. "
              "Keep the local protocols, checkpoints and medical artifacts in the ignored directories.", ""]
    (root / "scorecard.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
