"""Train v4 detectors on the three photo datasets + close-range video frames (YOLO venv).

v4n: continues from v3 (nano; best.pt -> MinneApple + AmodalAppleSize + Multi-Stage), same settings as v3.
v4s: YOLOv8s-seg from COCO weights (the team model is nano only, so no apple-trained small model exists to continue).
Settings as 검출추가학습/train.py: input 640, AdamW, lr0 0.001, seed 42, Ultralytics default augmentation (mosaic,
scale 0.5, translate, flip, HSV), epoch chosen on the pooled validation splits, workers 2 (4 ran out of PC memory).
Ultralytics saves last.pt every epoch; if the PC stops, rerun with --resume.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
DATA = Path("D:/Apple-harvest-data")
RUNS = {"v4n": (WEEK / "weights/minneapple_epoch08_joint_ft_v3.pt", 40, 10, 16),
        "v4s": (WEEK / "weights/yolov8s-seg.pt", 30, 8, 16)}  # 30 epochs: the user needed results before work


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=sorted(RUNS))
    ap.add_argument("--data", type=Path, default=DATA / "joint_minneapple_amodal_multistage_close_v4.yaml")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    weights, epochs, patience, batch = RUNS[args.name]
    run = HERE / "runs" / args.name
    if args.resume:
        YOLO(str(run / "weights/last.pt")).train(resume=True, workers=2)
    else:
        YOLO(str(weights)).train(
            data=str(args.data), epochs=epochs, patience=patience, imgsz=640, batch=batch, optimizer="AdamW", lr0=0.001,
            warmup_epochs=3.0, seed=42, deterministic=True, device=0, workers=2, cache=False, amp=True, plots=True,
            val=True, project=str(HERE / "runs"), name=args.name, exist_ok=False)
    target = WEEK / f"weights/close_{args.name}.pt"
    shutil.copy2(run / "weights/best.pt", target)
    for f in ("results.csv", "args.yaml"):
        shutil.copy2(run / f, HERE / f"{args.name}_{f}")
    print("saved", target)


if __name__ == "__main__":
    main()
