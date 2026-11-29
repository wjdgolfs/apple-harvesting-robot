"""Convert the Multi-Stage Apple v4 train/val splits to YOLO segmentation labels (one class, 'apple').

Joint training on MinneApple + AmodalAppleSize (joint_ft_v2) kept both of those, but on the Multi-Stage test split it
found only 8 of the 234 apples that fill at least a quarter of the frame width (근접검증/evaluate_multistage.py).
None of its training data has apples that large, so the Multi-Stage train (1,041) and val (126) photos of 640 x 480
(train_resize/val_resize, the same resolution as the test split used for the check) are added. The test split is not
touched. Growth-stage names are dropped: the detector has one class. Images are extracted from the archive as-is.
"""
import argparse
import io
import json
import os
import zipfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("APPLE_DATA_ROOT", "D:/Apple-harvest-data"))
ROOT = "dataset-20260508"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DATA / "multistage_apple_v4/dataset-20260508.zip")
    parser.add_argument("--out", type=Path, default=DATA / "yolo_multistage_v1")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    summary = {}
    with zipfile.ZipFile(args.archive) as z:
        test_names = {v["filename"] for v in json.loads(z.read(f"{ROOT}/test_resize.json")).values()}
        for split in ("train", "val"):
            (args.out / "images" / split).mkdir(parents=True)
            (args.out / "labels" / split).mkdir(parents=True)
            items = json.loads(z.read(f"{ROOT}/{split}_resize.json")).values()
            photos = apples = skipped = 0
            for item in items:
                name = item["filename"]
                if name in test_names:
                    raise ValueError(f"{name} is also in the test split")
                raw = z.read(f"{ROOT}/{split}_resize/{name}")
                with Image.open(io.BytesIO(raw)) as im:
                    w, h = im.size
                lines = []
                for region in item["regions"]:
                    shape = region["shape_attributes"]
                    if "all_points_x" not in shape or len(shape["all_points_x"]) < 3:
                        skipped += 1
                        continue
                    coords = []
                    for x, y in zip(shape["all_points_x"], shape["all_points_y"]):
                        coords += [min(max(x / w, 0.0), 1.0), min(max(y / h, 0.0), 1.0)]
                    lines.append("0 " + " ".join(f"{c:.6f}" for c in coords))
                (args.out / "images" / split / name).write_bytes(raw)
                (args.out / "labels" / split / (Path(name).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
                photos += 1
                apples += len(lines)
            summary[split] = dict(photos=photos, apples=apples, regions_without_polygon=skipped)
    (args.out / "data.yaml").write_text(f"path: {args.out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: apple\n",
                                        encoding="utf-8")
    (HERE / "multistage_summary.json").write_text(json.dumps(dict(archive=args.archive.name, splits=summary), indent=2),
                                                 encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
