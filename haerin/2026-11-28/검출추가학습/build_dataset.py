"""Build a YOLO segmentation dataset from the AmodalAppleSize train/val splits for fine-tuning the team model.

The team model (MinneApple, no scale augmentation) does not find apples that look large in the frame. This dataset
gives it such apples. Labels are the visible (modal) polygons, class 0 'apple', normalised to the 1300 x 1300 PNG.

The published splits share apples (train and test have 291 apple IDs in common), so every train/val photo that
contains an apple of the 29 evaluation photos (5 demo + 24 extra test photos) or comes from the same raw camera frame
is left out. Evaluation photos stay unseen in training and model selection. Images are hard-linked (same drive), so the
dataset takes no extra space. Apples of the background tree row are not annotated in the source and stay background.
"""
import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
DATA = Path(os.environ.get("APPLE_DATA_ROOT", "D:/Apple-harvest-data"))
DEMO = ("_MG_2669_18.png", "_MG_2724_16.png", "_MG_2756_08.png", "_MG_2765_14.png", "_MG_2800_19.png")
SIZE = 1300


def apple_ids(item):
    return {str(r["region_attributes"]["apple_ID"]) for r in item["regions"].values()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA / "yolo_amodal_ft_v1")
    args = parser.parse_args()
    with ZipFile(DATA / "02-annotated_data_fuji.zip") as z:
        records = {s: json.loads(z.read(f"02-annotated_data_fuji/gt_json/{s}/via_region_data_modal.json"))
                   for s in ("train", "val", "test")}
    extra = json.loads((WEEK / "지름/검출마스크/provenance.json").read_text(encoding="utf-8"))["photos"]
    evaluation = set(DEMO) | set(extra)
    test = {v["filename"]: v for v in records["test"].values()}
    held_ids = set().union(*(apple_ids(test[n]) for n in evaluation))
    held_frames = {n.rsplit("_", 1)[0] for n in evaluation}
    summary = dict(source="AmodalAppleSize_RGB-D Fuji, modal polygons", evaluation_photos=sorted(evaluation),
                   held_out_apples=len(held_ids), splits={})
    for split in ("train", "val"):
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)
        kept = dropped = instances = 0
        for item in records[split].values():
            name = item["filename"]
            if apple_ids(item) & held_ids or name.rsplit("_", 1)[0] in held_frames:
                dropped += 1
                continue
            source = DATA / "ripeness" / split / "images" / name
            target = args.out / "images" / split / name
            if not target.exists():
                os.link(source, target)
            lines = []
            for region in item["regions"].values():
                xs, ys = region["shape_attributes"]["all_points_x"], region["shape_attributes"]["all_points_y"]
                if len(xs) < 3:
                    continue
                coords = []
                for x, y in zip(xs, ys):
                    coords += [min(max(x / SIZE, 0.0), 1.0), min(max(y / SIZE, 0.0), 1.0)]
                lines.append("0 " + " ".join(f"{c:.6f}" for c in coords))
            (args.out / "labels" / split / (Path(name).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
            kept += 1
            instances += len(lines)
        summary["splits"][split] = dict(photos=kept, dropped_for_evaluation_apples=dropped, apples=instances)
    (args.out / "data.yaml").write_text(
        f"path: {args.out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: apple\n", encoding="utf-8")
    (HERE / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["splits"], ensure_ascii=False))


if __name__ == "__main__":
    main()
