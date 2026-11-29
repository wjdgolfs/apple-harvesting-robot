"""Reconcile the five annotated RGB-D frames with independent calliper readings."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def errors(rows, field):
    pairs = [(row["id"], row[field] - row["caliper_mm"]) for row in rows
             if row.get(field) is not None and row.get("caliper_mm") is not None]
    grouped = defaultdict(list)
    for fruit, error in pairs:
        grouped[fruit].append(abs(error))
    values = [abs(error) for _, error in pairs]
    return dict(n=len(pairs), fruit_ids=len(grouped),
                mae_mm=mean(values) if values else None,
                median_absolute_mm=median(values) if values else None,
                max_absolute_mm=max(values) if values else None,
                equally_weighted_fruit_mae_mm=mean(map(mean, grouped.values())) if grouped else None)


def main():
    observations = []
    for path in sorted((ROOT / "주석윤곽").glob("*_결과.json")):
        frame = read(path)
        for apple in frame["apples"]:
            observations.append(dict(image=frame["image"], number=apple["number"], id=apple["id"],
                                     caliper_mm=apple["truth_diameter_mm"], predicted_mm=apple["diameter_mm"],
                                     predicted_g=apple["weight_g"], method=apple["confidence"],
                                     reason=apple["estimate_note"], ripeness=apple["ripeness"]))
    if not observations:
        raise ValueError("Run demo.py for the five RGB-D images first")
    with (ROOT / "실측지름_대조.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, observations[0])
        writer.writeheader()
        writer.writerows(observations)
    report = dict(source="Visible annotations, five selected RGB-D frames, repeated fruit IDs",
                  observations=len(observations), distinct_ids=len({r["id"] for r in observations}),
                  ripeness=Counter(r["ripeness"] for r in observations),
                  scope={})
    for name, subset in (("five_frames", observations),
                         ("example", [r for r in observations if r["image"] == "_MG_2669_18.png"])):
        report["scope"][name] = {
            key: errors(group, "predicted_mm") for key, group in
            (("all", subset), ("regular", [r for r in subset if r["method"] != "참고"]),
             ("supplement", [r for r in subset if r["method"] == "참고"]))}
    report["matched_instances"] = {}
    # team model (best.pt): planned input 640, and 224 chosen on validation photos (best_input_size.py);
    # ft: best.pt fine-tuned on AmodalAppleSize with scale augmentation (검출추가학습), input 640
    team = ("best_윤곽비교", "best_보정_윤곽비교", "best_224_윤곽비교", "best_224_보정_윤곽비교",
            "ft_윤곽비교", "ft_보정_윤곽비교", "v2_윤곽비교", "v2_보정_윤곽비교", "v3_윤곽비교", "v3_보정_윤곽비교")
    for label in ("COCO_윤곽비교", "외곽보정_윤곽비교") + team:
        if label in team and not (ROOT / label / "detection_comparison.json").is_file():
            continue
        run = read(ROOT / label / "detection_comparison.json")
        rows = [dict(r, id=r["gt_id"]) for r in run["apples"]]
        report["matched_instances"][label] = dict(
            total=run["summary"]["total"], annotated_mask=errors(rows, "gt_diameter_mm"),
            predicted_mask=errors(rows, "det_diameter_mm"),
            mask_to_mask=run["summary"]["diameter_change_mm"],
            different_ripeness_calls=run["summary"]["ripeness_decision_changed"])
    (ROOT / "실측지름_요약.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
