"""Write a local scorecard from the completed target experiments."""
from src.target_cycle import ROOT, read


def main():
    shape = read(ROOT/"shape/metrics.json")
    growth = read(ROOT/"growth/metrics.json")
    incident = read(ROOT/"incident-label-audit.json")
    elapsed = read(ROOT/"runtime.json")
    s = shape["summary"]
    hu = s["lung_mae_hu"]["means"]
    surface = s["mean_surface_mm"]["means"]
    gain = 100*(1-hu["refined"]/hu["copy"])
    win_rate = 100*s["lung_mae_hu"]["refined_vs_copy"]["wins"]/shape["count"]
    ci = s["mean_surface_mm"]["refined_vs_copy"]["ci95"]
    lines = ["# LungTwin annual forecast scorecard", "", "## Lung shape", "",
             f"Reproduced the archived benchmark across {shape['count']} patients.",
             f"Surface target met: {surface['refined']<=surface['copy']}. "
             f"Whole-lung targets met: {gain>=10 and win_rate>=80}.",
             f"The refinement reduced HU error by {gain:.2f}% and improved {win_rate:.1f}% of patients. "
             f"The paired 95% interval for the copy-minus-refined surface difference was "
             f"{ci[0]:.3f} to {ci[1]:.3f} mm.", "",
             "| Metric | Copy | Raw forecast | Refined |", "|---|---:|---:|---:|"]
    for label,key in (("Mean surface distance (mm)","mean_surface_mm"),("Dice","dice"),
                      ("HD95 (mm)","hd95_mm"),("Whole-lung MAE (HU)","lung_mae_hu")):
        m = s[key]["means"]
        lines.append(f"| {label} | {m['copy']:.4f} | {m['forecast']:.4f} | {m['refined']:.4f} |")
    lines += ["","The masks were generated automatically. Confirm the refinement on an untouched cohort.",
              "", "## Existing nodule growth", "",
              f"{growth['eligible']} of {growth['linked_ready']} linked pairs met the local alignment "
              f"and coverage checks. The detector matched the earlier nodule in {growth['baseline_detected']} pairs.",
              "", "| Method | Detected | Missed | Measurable | MAE (mm) | Paired zero-change MAE (mm) |",
              "|---|---:|---:|---:|---:|---:|"]
    for name,row in growth["summary"].items():
        values = [f"{row[k]:.3f}" if row[k] is not None else "Unavailable" for k in ("mae_mm","zero_mae_mm")]
        lines.append(f"| {name} | {row['detected']} | {row['missed']} | {row['measurable']} | {values[0]} | {values[1]} |")
    lines += ["",f"Common subset of {growth['common_count']} measured by every method: "
              f"{growth['common_mae_mm']}. The detector on the actual scans serves as a measurement control.", ""]
    optional = ROOT/"growth/size-regression.json"
    if optional.exists():
        a = read(optional)
        lines.append(f"The baseline-size model trained on {a['train']} development patients scored "
                     f"{a['mae_mm']:.3f} mm versus {a['zero_mae_mm']:.3f} mm for zero change "
                     f"on {a['validation']} separate development validation patients.")
    baseline = incident["baseline"]
    reserved = incident["reserved"]
    lines += ["","## New lesions","",
              f"The existing reserve reported {baseline['reduction_percent']:.2f}% lower HU error across "
              f"{baseline['patients']} patients. Detector matches out of {baseline['points']}: {baseline['detector']}.",
              f"Verified and reserved {reserved['exact_pairs']} exact T1-to-T2 pairs with {reserved['points']} "
              f"positive points. Estimated archive size is {reserved['archive_gib']:.2f} GiB.",
              "The public positive cohort lacks adjudicated no-incident scans and exhaustive reference labels. "
              "This blocks supervised risk evaluation at a fixed whole-scan false-alert rate.",
              "","## Run record","",
              f"Shape and growth took {elapsed['seconds']/60:.1f} minutes and peak allocated GPU memory "
              f"was {elapsed['peak_allocated_mib']:.1f} MiB.",
              "The protocol records the fixed thresholds, cohort, reference and checkpoint hashes. "
              "The result JSON files retain per-patient comparisons, exclusions and paired uncertainty."]
    (ROOT/"scorecard.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
