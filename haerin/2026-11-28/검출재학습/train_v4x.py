"""Train YOLOv8x-seg on the same v4 splits as small, with validation and resumable checkpoints."""
import argparse
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("D:/Apple-harvest-data"))
    p.add_argument("--repo", type=Path, default=Path("C:/apple-harvest-vision"))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    work = args.data_root / "13주차_실험/검출재학습"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(work / "runs/config"))
    os.environ.setdefault("PYTHONUTF8", "1")
    from ultralytics import YOLO

    weights = work / "runs/v4x/weights"
    if args.resume:
        YOLO(str(weights / "last.pt")).train(resume=True)
        return
    if (work/"runs/v4x").exists():
        p.error("runs/v4x already exists. Use --resume for an interrupted run.")
    init = args.repo / "haerin/2026-11-16/통합데모/weights/yolov8x-seg.pt"
    if not init.is_file():
        raise FileNotFoundError(init)
    # time mode targets a 23-hour ceiling; validation patience can finish earlier.
    YOLO(str(init)).train(data=str(args.data_root / "joint_minneapple_amodal_multistage_close_v4.yaml"),
                          epochs=120,time=23,patience=24,imgsz=640,batch=4,device=0,workers=2,
                          optimizer="AdamW",lr0=.001,warmup_epochs=3.,seed=42,deterministic=True,
                          cache=False,amp=True,plots=True,val=True,save=True,
                          project=str(work / "runs"),name="v4x")


if __name__ == "__main__":
    main()
