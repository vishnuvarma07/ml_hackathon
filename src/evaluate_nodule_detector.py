"""Compare a frozen nodule detector at known CT locations on matched patches."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
from monai.apps.detection.networks.retinanet_network import RetinaNet, resnet_fpn_feature_extractor
from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
from monai.networks.nets import resnet50
import numpy as np
import SimpleITK as sitk
import torch

from src.evaluate_published_nodules import physical_point, workbook
from src.model import forecast, load_model


DETECTOR = Path("models/monai-nodule-detector-0.6.9.pt")
SHA256 = "b5e79231466adae93a6fe8e8594029e9add142914e223b879aa0343bb2402d01"
SPACING = np.asarray([0.703125, 0.703125, 1.25])
CROP = (112, 112, 64)
RAS_TO_LPS = np.diag([-1., -1., 1.])
RADIUS_MM = 8.0


def load_detector(device):
    if hashlib.sha256(DETECTOR.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Detector checkpoint digest does not match the frozen version")
    backbone = resnet50(spatial_dims=3, n_input_channels=1, conv1_t_stride=[2, 2, 1],
                        conv1_t_size=[7, 7, 7])
    extractor = resnet_fpn_feature_extractor(backbone, 3, False, [1, 2], None)
    divisible = [16, 16, 8]
    network = RetinaNet(3, 1, 3, extractor, size_divisible=divisible, use_list_output=False)
    network.load_state_dict(torch.load(DETECTOR, map_location="cpu", weights_only=True))
    anchors = AnchorGeneratorWithAnchorShape([1, 2, 4], [[6, 8, 4], [8, 6, 5], [10, 10, 6]])
    detector = RetinaNetDetector(network, anchors, spatial_dims=3, num_classes=1, size_divisible=divisible)
    detector.set_target_keys(box_key="box", label_key="label")
    detector.set_box_selector_parameters(score_thresh=0.02, topk_candidates_per_level=1000,
                                         nms_thresh=0.22, detections_per_img=300)
    return detector.eval().to(device)


def image_on_grid(volume, data):
    image = sitk.GetImageFromArray(np.asarray(volume, dtype=np.float32))
    image.SetSpacing(tuple(data["spacing_xyz"]))
    image.SetOrigin(tuple(data["origin_xyz"]))
    image.SetDirection(tuple(data["direction_xyz"].ravel()))
    return image


def localized_crop(image, point, interpolation, default):
    origin = np.asarray(point) - RAS_TO_LPS @ (SPACING * (np.asarray(CROP) - 1) / 2)
    return sitk.Resample(image, CROP, sitk.Transform(), interpolation, tuple(origin),
                         tuple(SPACING), tuple(RAS_TO_LPS.ravel()), default, sitk.sitkFloat32)


@torch.inference_mode()
def match(detector, image, point, device):
    crop = localized_crop(image, point, sitk.sitkLinear, -1024)
    hu = sitk.GetArrayFromImage(crop).transpose(2, 1, 0)
    scaled = np.ascontiguousarray(np.clip((hu + 1024) / 1324, 0, 1))
    estimate = detector([torch.from_numpy(scaled[None]).to(device)])[0]
    boxes = estimate["box"].cpu().numpy()
    centers = (boxes[:, :3]+boxes[:, 3:])/2
    center = (np.asarray(CROP)-1)/2
    distances = np.linalg.norm((centers-center)*SPACING, axis=1)
    matching = np.flatnonzero(distances <= RADIUS_MM)
    if not matching.size:
        return None
    scores = estimate["label_scores"].cpu().numpy()
    index = matching[np.argmax(scores[matching])]
    extent = (boxes[index, 3:]-boxes[index, :3])*SPACING
    location = crop.TransformContinuousIndexToPhysicalPoint(tuple(centers[index].astype(float)))
    return dict(score=float(scores[index]), offset_mm=float(distances[index]),
                axial_box_span_mm=float(max(extent[:2])), center_lps=list(location))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, help="Limit the number of patients for a smoke test")
    args = parser.parse_args()
    device = torch.device("cuda")
    model, detector = load_model(Path("models/cohort150.pt"), device), load_detector(device)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    reference = {str(r["pid"]): (r["SeriesInstanceUID_b"], r["SeriesInstanceUID_fu"])
                 for r in workbook("regpairs_all") if r["study_yr_b"] == 0 and r["study_yr"] == 1}
    labels = defaultdict(list)
    for r in workbook("pointannotations_all_dicomslices_pnl"):
        if r["study_yr"] == 1 and r["pseudo_nl"] == 0:
            labels[str(r["pid"])].append(r)
    cases = [r for r in manifest if r["split"] == "test" and r["preprocessing_status"] == "ready"]
    results = []
    for index, case in enumerate(cases[:args.limit], 1):
        started = time.perf_counter()
        pid = str(case["patient_id"])
        if tuple(s["series_id"] for s in case["scans"]) != reference.get(pid) or not labels.get(pid):
            raise ValueError("Missing exact CT pair or published new-lesion label")
        path = Path(case["path"])
        inverse = sitk.ReadTransform(str(path.with_suffix(".h5"))).GetInverse()
        with np.load(path, allow_pickle=False) as data:
            earlier = data["hu"]
            images = {key: image_on_grid(hu, data) for key, hu in
                      (("copy", earlier), ("actual", data["later"]),
                       ("forecast", forecast(model, earlier, model.patch, device)))}
            covered = data["covered"]
            for label in labels[pid]:
                point = inverse.TransformPoint(physical_point(case["scans"][1], label))
                xyz = np.asarray(images["actual"].TransformPhysicalPointToContinuousIndex(point))
                zyx = xyz[::-1]
                grids = np.ogrid[tuple(slice(n) for n in earlier.shape)]
                sphere = sum(((g-c)*s)**2 for g,c,s in zip(grids,zyx,data["spacing_xyz"][::-1])) <= 100
                sphere_coverage = (sphere & covered).sum() / (4*np.pi*1000/(3*np.prod(data["spacing_xyz"])))
                if sphere_coverage < 0.90 or np.any(zyx < 0) or np.any(zyx >= earlier.shape):
                    results.append(dict(case=index, status="excluded", reason="insufficient lesion-region coverage"))
                    continue
                row = {key: match(detector, image, point, device) for key,image in images.items()}
                results.append(dict(case=index, status="scored", **row))
        print(f"Detector checked patient {index}/{len(cases[:args.limit])} in {time.perf_counter()-started:.1f}s", flush=True)
    scored = [r for r in results if r["status"] == "scored"]
    if not scored:
        raise ValueError("No eligible mapped lesions")
    stats = dict(eligible_points=len(scored), excluded_points=len(results)-len(scored),
                 localized_matches={key: sum(r[key] is not None for r in scored)
                                    for key in ("copy", "forecast", "actual")},
                 peak_gpu_mib=round(torch.cuda.max_memory_reserved(device)/2**20, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats | {"results": results}, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
