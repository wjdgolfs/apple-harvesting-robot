"""Fine-tune the team model (best.pt, MinneApple epoch 8) on AmodalAppleSize with scale augmentation (YOLO venv).

Same input size and optimiser as the team's run (640, AdamW, lr0 0.001, seed 42); the change is the data (apples that
look large in the frame, build_dataset.py) and Ultralytics' default augmentation instead of none: mosaic 1.0,
scale 0.5, translate 0.1, left-right flip, HSV jitter. The epoch is chosen by Ultralytics on the validation split only.
The run folder (runs/) and weights are not tracked by Git; results.csv and args.yaml are copied next to this script.
"""
import argparse
import os
import shutil
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
DATA = Path(os.environ.get("APPLE_DATA_ROOT", "D:/Apple-harvest-data"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEEK / "weights/minneapple_colab_epoch08_best.pt")
    parser.add_argument("--data", type=Path, default=DATA / "yolo_amodal_ft_v1/data.yaml")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", default="amodal_ft_v1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true",
                        help="continue runs/<name>/weights/last.pt (the first run stopped at epoch 31 when a data "
                             "loader worker could not get system memory; it was resumed with --workers 2)")
    args = parser.parse_args()
    run = HERE / "runs" / args.name
    if args.resume:
        YOLO(str(run / "weights/last.pt")).train(resume=True, workers=args.workers)
    else:
        YOLO(str(args.weights)).train(
            data=str(args.data), epochs=args.epochs, patience=10, imgsz=640, batch=args.batch,
            optimizer="AdamW", lr0=0.001, warmup_epochs=3.0, seed=42, deterministic=True,
            device=0, workers=args.workers, cache=False, amp=True, plots=True, val=True,
            project=str(HERE / "runs"), name=args.name, exist_ok=False)
    best = run / "weights/best.pt"
    target = WEEK / f"weights/minneapple_epoch08_{args.name}.pt"  # amodal_ft_v1 -> minneapple_epoch08_amodal_ft_v1.pt
    shutil.copy2(best, target)
    for name in ("results.csv", "args.yaml"):
        shutil.copy2(run / name, HERE / f"{args.name}_{name}")
    print("saved", target)


if __name__ == "__main__":
    main()
