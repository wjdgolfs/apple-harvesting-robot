"""Run each detector on the TEST segments with 영상확인/track_ripeness.py, unchanged (YOLO venv).

Usage: python predict_video.py v3 multistage_only v4n v4s   -> D:/.../검출재학습/preds/<model>/<test>.jsonl
"""
import subprocess
import sys

import segments as seg

WEIGHTS = {"v3": "minneapple_epoch08_joint_ft_v3.pt", "multistage_only": "multistage_only_best.pt",
           "v4n": "close_v4n.pt", "v4s": "close_v4s.pt", "v4x": "close_v4x.pt"}
TESTS = [n for n, (_, role, _, _) in seg.SEGMENTS.items() if role == "test"]


def main():
    for model in sys.argv[1:] or list(WEIGHTS):
        for t in TESTS:
            out = seg.WORK / "preds" / model / f"{t}.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, "-X", "utf8", "-B", str(seg.WEEK / "영상확인/track_ripeness.py"),
                            str(seg.WORK / "segments" / f"{t}_hq.mp4"), str(seg.WEEK / "weights" / WEIGHTS[model]), str(out),
                            "--imgsz", "640"], check=True, cwd=str(seg.WEEK / "영상확인"))
            print(model, t, "done", flush=True)


if __name__ == "__main__":
    main()
