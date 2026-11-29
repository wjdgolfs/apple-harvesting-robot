"""Write the data YAML for joint training on several YOLO datasets (no files are copied).

v1 YAML (joint_ft_v2): MinneApple + AmodalAppleSize. Fine-tuning on AmodalAppleSize alone (amodal_ft_v1) made the team
model forget MinneApple: box mAP50 on the MinneApple validation split fell from 0.730 to 0.018 (val_both.py).
v2 YAML (joint_ft_v3): + Multi-Stage Apple train/val (build_multistage.py). joint_ft_v2 found only 8 of the 234 test
apples that fill at least a quarter of the frame width (근접검증), so close-range photos are added.

MinneApple: the team's fixed 518/152 split rebuilt from the official detection.tar.gz with convert_masks_to_yolo.py and
prepare_dataset_config.py (all SHA-256 matched). AmodalAppleSize: build_dataset.py, evaluation-photo apples removed.
Ultralytics picks the epoch on the validation splits pooled; MinneApple has the most apples (6,101 vs 813 and 185),
so each split is also validated on its own afterwards (val_both.py).
"""
import argparse
import os
from pathlib import Path

DATA = Path(os.environ.get("APPLE_DATA_ROOT", "D:/Apple-harvest-data"))
PARTS = {"v1": ("minneapple_yolo_v1", "yolo_amodal_ft_v1"),
         "v2": ("minneapple_yolo_v1", "yolo_amodal_ft_v1", "yolo_multistage_v1")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", choices=sorted(PARTS), default="v1")
    args = parser.parse_args()
    parts = PARTS[args.version]
    for part in parts:
        for split in ("train", "val"):
            if not any((DATA / part / "images" / split).iterdir()):
                raise FileNotFoundError(DATA / part / "images" / split)
    name = {"v1": "joint_minneapple_amodal_v1.yaml", "v2": "joint_minneapple_amodal_multistage_v2.yaml"}[args.version]
    target = DATA / name
    lines = [f"path: {DATA.as_posix()}", "train:"] + [f"  - {p}/images/train" for p in parts]
    lines += ["val:"] + [f"  - {p}/images/val" for p in parts] + ["names:", "  0: apple", ""]
    target.write_text("\n".join(lines), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
