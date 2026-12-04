"""Write a readable scorecard for the bounded experiment cycle."""
from src.target_cycle import read
from src.target_training_loop import ROOT


def main():
    run=read(ROOT/"final.json")
    shape=run["shape"]
    growth=run["growth"]
    comparison=read(ROOT/"growth-image-comparison/comparison.json")
    detector=read(ROOT/"growth-image-comparison/growth/metrics.json")
    audits=[read(p) for p in sorted((ROOT/"audit").glob("*.json"))]
    lines=["# LungTwin bounded training scorecard","","## Shape","",
           "All methods used the same frozen development patients and automatic masks.",
           "", "| Model | Surface distance (mm) | Dice | HD95 (mm) | Lung HU MAE | HU wins |",
           "|---|---:|---:|---:|---:|---:|"]
    series=[("Copy-forward",shape["baseline"],"copy"),("Current checkpoint",shape["baseline"],"forecast")]
    for p in sorted((ROOT/"shape").glob("surface-*/metrics.json")):
        score=read(p)
        series.append((f"Surface fine-tune, {score['config']['steps']} steps",score["summary"],"forecast"))
    for label,r,key in series:
        values=[f"{r[m][key]:.4f}" for m in ("mean_surface_mm","dice","hd95_mm","hu")]
        wins=r["hu"]["paired"]
        status=f"{wins['wins']}/{wins['n']}" if key=="forecast" else "Reference"
        lines.append(f"| {label} | "+" | ".join(values)+f" | {status} |")
    lines+=["",f"Selected checkpoint: {shape['selected']['checkpoint'] if shape['selected'] else 'current checkpoint retained'}.",
            "Candidate metrics retain individual scores, uncertainty, runtime, memory and exclusions.",
            "The earlier boundary-refinement benchmark remains a separate comparison.",
            "", "## Growth","",
            "The scalar model used only the published baseline box span. It does not output a CT.",
            "", "| Weight on changes of at least 2 mm | Validation cases | MAE (mm) | Zero-change MAE (mm) |",
            "|---|---:|---:|---:|"]
    for path in sorted((ROOT/"growth").glob("change-weight-*/metrics.json")):
        r=read(path)
        lines.append(f"| {r['config']['change_weight']:.0f} | {r['validation']} | {r['mae']:.3f} | {r['zero_mae']:.3f} |")
    lines+=["",f"Best scalar checkpoint: {growth['best']['checkpoint']}.",
            f"Common measurable image subset: {comparison['common']} patients. MAE (mm): {comparison['mae_mm']}.",
            f"Image detector eligible: {detector['eligible']}. Compare detection and measurement denominators below.","",
            "| Image source | Matched | Missed | Measurable |","|---|---:|---:|---:|"]
    for name,r in detector["summary"].items():
        lines.append(f"| {name} | {r['detected']} | {r['missed']} | {r['measurable']} |")
    lines+=["","These are exploratory comparisons on development patients. Use fresh patients to confirm any gain.",
            "", "## New lesions","",
            "The public reference contains selected positives. No adjudicated scan-negative set was verified.",
            "Retained the 14 later-visit cases for future evaluation. The existing 4.05% HU improvement "
            "and two-versus-two detector result remain below target.",
            "", "## Data audit","",
            f"{len(audits)} metadata audit(s) ran during the cycle. The cycle finished before the first hourly repeat.",
            "The audit records exact sources, available annotations, overlap, sampled match counts, access gaps and size estimates.",
            "The run fetched metadata only and kept the locked confirmation cohorts out of development."]
    (ROOT/"scorecard.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
