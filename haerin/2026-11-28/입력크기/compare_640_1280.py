"""v3 at input 640 vs 1280 on our photos and the other checks (analysis venv).

Outline accuracy with the same matching and boundary F1 as 외곽선/audit_contours.py, on the 24 extra test photos
and the five demo photos; diameter from heldout_diameter.py (same views paired, 95 % range by resampling apple IDs);
five-photo calliper error and ripeness changes from compare_detections.py; validation input size, Multi-Stage clean
test and validation mAP from the runs listed in README.md. Writes 입력640_1280_비교.json and 윤곽_사과별_640_1280.json.
"""
import csv
import importlib.util
import json
import random
import zipfile
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
W = HERE.parent
spec = importlib.util.spec_from_file_location("audit_contours", W / "외곽선/audit_contours.py")
ac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ac)
from detection_input import decode_rle  # noqa: E402  (path added by audit_contours)

DEMO = ("_MG_2669_18.png", "_MG_2724_16.png", "_MG_2756_08.png", "_MG_2765_14.png", "_MG_2800_19.png")
EXTRA = json.loads((W / "외곽선/추가사진_실제추론_검증.json").read_text(encoding="utf-8"))["files"]
with zipfile.ZipFile(ac.DATA / "02-annotated_data_fuji.zip") as z:
    TEST = {r["filename"]: r for r in json.loads(z.read("02-annotated_data_fuji/gt_json/test/via_region_data_modal.json")).values()}


def truth(name, kind):
    if kind == "24":
        regions = TEST[name]["regions"].values()
        return [dict(id=str(a["region_attributes"]["apple_ID"]),
                     polygon=list(map(list, zip(a["shape_attributes"]["all_points_x"], a["shape_attributes"]["all_points_y"]))))
                for a in regions]
    return json.loads((W / "통합/주석윤곽" / f"{Path(name).stem}_검출입력예시.json").read_text(encoding="utf-8"))["instances"]


def detections(folder, name):
    inst = json.loads((folder / "raw" / f"{Path(name).stem}.json").read_text(encoding="utf-8"))["instances"]
    return inst, [decode_rle(i["segmentation"], tuple(i["segmentation"]["size"])) for i in inst]


def outline_scores(kind, folder):
    rows = []
    for name in (EXTRA if kind == "24" else DEMO):
        det, pred = detections(folder, name)
        gt = truth(name, kind)
        shape = pred[0].shape if pred else (1300, 1300)
        rows += ac.score_image(name, gt, det, [ac.binary_mask(g, shape) for g in gt], pred)
    s = ac.summarize(rows)
    keep = ("gt", "predictions", "matches", "missed", "unmatched_predictions", "matched_mean_iou", "matched_mean_boundary_f1")
    return {k: s[k] for k in keep} | dict(excess_fraction=s["matched_areas"]["excess_fraction_of_predictions"],
                                           missing_fraction=s["matched_areas"]["missing_fraction_of_truth"]), rows


def per_apple(folder):
    with (folder / "YOLO윤곽_사과별_지름.csv").open(encoding="utf-8-sig") as f:
        return {(r["image"], r["id"]): r for r in csv.DictReader(f)}


def paired(a, b, key_a, key_b):
    """Mean of |b - calliper| - |a - calliper| over views both measured, 95 % range by resampling apple IDs."""
    keys = [k for k in a if k in b and a[k][key_a] and b[k][key_b]]
    diff = {k: abs(float(b[k][key_b]) - float(b[k]["calliper_mm"])) - abs(float(a[k][key_a]) - float(a[k]["calliper_mm"])) for k in keys}
    by_apple = {}
    for k in keys:
        by_apple.setdefault(k[1], []).append(diff[k])
    ids = list(by_apple)
    rng = random.Random(0)
    boot = []
    for _ in range(2000):
        sample = [d for i in (rng.choice(ids) for _ in ids) for d in by_apple[i]]
        boot.append(mean(sample))
    boot.sort()
    mae_a = mean(abs(float(a[k][key_a]) - float(a[k]["calliper_mm"])) for k in keys)
    mae_b = mean(abs(float(b[k][key_b]) - float(b[k]["calliper_mm"])) for k in keys)
    return dict(views=len(keys), apples=len(ids), mae_640=mae_a, mae_1280=mae_b, mean_difference=mean(diff.values()),
                ci95=[boot[49], boot[1949]], views_where_1280_closer=sum(d < 0 for d in diff.values()))


def calliper(run_dir):
    run = json.loads((run_dir / "detection_comparison.json").read_text(encoding="utf-8"))
    rows = run["apples"]
    def err(field):
        v = [abs(r[field] - r["caliper_mm"]) for r in rows if r.get(field) is not None and r.get("caliper_mm") is not None]
        return dict(n=len(v), mae_mm=mean(v) if v else None)
    return dict(total=run["summary"]["total"], matched_mean_iou=run["summary"]["matched_mean_iou"],
                ripeness_changed=run["summary"]["ripeness_decision_changed"],
                annotated=err("gt_diameter_mm"), detected=err("det_diameter_mm"))


report = {}
pairs = {}
for kind, f640, f1280 in (("24", W / "지름/검출마스크_v3", W / "지름/검출마스크_v3_1280"),
                          ("5", W / "지름/검출마스크_5장_v3", W / "지름/검출마스크_5장_v3_1280")):
    for size, folder in (("640", f640), ("1280", f1280)):
        report[f"outline_{kind}_{size}"], pairs[(kind, size)] = outline_scores(kind, folder)
stored = json.loads((W / "검출추가학습/윤곽_경계비교.json").read_text(encoding="utf-8"))["24_v3_raw"]
report["check_640_matches_stored"] = dict(stored_matches=stored["matches"], stored_bf1=stored["matched_mean_boundary_f1"],
                                          recomputed_matches=report["outline_24_640"]["matches"],
                                          recomputed_bf1=report["outline_24_640"]["matched_mean_boundary_f1"])
d640 = json.loads((W / "지름/결과_v3/YOLO윤곽_지름_결과.json").read_text(encoding="utf-8"))
d1280 = json.loads((W / "지름/결과_v3_1280/YOLO윤곽_지름_결과.json").read_text(encoding="utf-8"))
for size, d in (("640", d640), ("1280", d1280)):
    report[f"diameter_24_{size}"] = dict(compared=d["matched_by_both_detectors_with_diameter"],
                                         annotated_mae=d["mae"]["all"]["annotated"]["mae_mm"],
                                         detected_mae=d["mae"]["all"]["raw"]["mae_mm"],
                                         detected_minus_annotated=d["paired"]["all"]["raw_minus_annotated"],
                                         bias_detected=d["bias_mm"]["raw"],
                                         ripeness_changed=d["ripeness"]["changed_vs_annotated"]["raw"],
                                         ripe_call_on_unripe_label=d["ripeness"]["ripe_call_on_unripe_label"]["raw"])
report["diameter_24_paired_640_vs_1280"] = paired(per_apple(W / "지름/결과_v3"), per_apple(W / "지름/결과_v3_1280"), "raw_mm", "raw_mm")
report["demo5_640"] = calliper(W / "통합/v3_윤곽비교")
report["demo5_1280"] = calliper(W / "통합/v3_1280_윤곽비교")
val = json.loads((HERE / "v3_입력크기_검증.json").read_text(encoding="utf-8"))
report["validation_input_size"] = dict(chosen=val["chosen_imgsz"], sizes=val["sizes"])
ms640 = json.loads((W / "근접검증/근접검증_결과.json").read_text(encoding="utf-8"))["results"]["minneapple_epoch08_joint_ft_v3.pt"]["clean"]
ms1280 = json.loads((HERE / "근접검증_1280/근접검증_결과.json").read_text(encoding="utf-8"))["results"]["minneapple_epoch08_joint_ft_v3.pt"]["clean"]
report["multistage_clean"] = {"640": ms640["summary"], "1280": ms1280["summary"]}
vb640 = json.loads((W / "검출추가학습/검증분할_비교.json").read_text(encoding="utf-8"))["minneapple_epoch08_joint_ft_v3.pt"]
vb1280 = json.loads((HERE / "검증분할_1280.json").read_text(encoding="utf-8"))["minneapple_epoch08_joint_ft_v3.pt"]
report["val_splits"] = {"640": vb640, "1280": vb1280}
(HERE / "입력640_1280_비교.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

# per-apple outline pairs for the picture: boundary F1 at 640 and 1280 for the same annotated apple
b640 = {(r["image"], r["gt"]): r for r in pairs[("24", "640")] if r["status"] == "matched"}
b1280 = {(r["image"], r["gt"]): r for r in pairs[("24", "1280")] if r["status"] == "matched"}
both = sorted(((b1280[k]["boundary_f1"] - b640[k]["boundary_f1"], k) for k in b640 if k in b1280), reverse=True)
(HERE / "윤곽_사과별_640_1280.json").write_text(json.dumps(
    [dict(image=k[0], gt=k[1], bf1_640=b640[k]["boundary_f1"], bf1_1280=b1280[k]["boundary_f1"],
          iou_640=b640[k]["iou"], iou_1280=b1280[k]["iou"]) for _, k in both], ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k != "val_splits"}, ensure_ascii=False, indent=1)[:6000])
print("val splits 640", {k: round(v["box_map50"], 4) for k, v in vb640.items()}, {k: round(v["mask_map50"], 4) for k, v in vb640.items()})
print("val splits 1280", {k: round(v["box_map50"], 4) for k, v in vb1280.items()}, {k: round(v["mask_map50"], 4) for k, v in vb1280.items()})
print("both matched", len(both), "bf1 improved", sum(d > 0 for d, _ in both))
