"""Calyx-hollow predictions for every drawn apple outline of a video scene (YOLO venv, 12/6).

For each SAM outline in cache/sam_outlines_<scene>.json (the outlines 통합라벨.py draws), the apple's bounding box
gives the same 128 px crop as the hand-checked review crops (흡착점/calyx_data.apple_crop), and ContactNet
(흡착점/calyx_contact.pt) gives the hollow's position and a score. Writes cache/calyx_<scene>.json:
{"<scene>/<frame>/<track>": [x_px, y_px, score]}. 통합라벨.py --calyx uses it.

  python calyx_video.py 91515_t1 126036_t1 47166_t1 90990_t1 friend_t1
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "검출재학습"
SUCTION = next(base / "통합데모_개선본/흡착점" for base in HERE.parents if (base / "통합데모_개선본/흡착점/calyx_model.py").is_file())
sys.path.insert(0, str(SUCTION))
from calyx_data import apple_crop, crop_window  # noqa: E402
from calyx_model import ContactNet, image_tensor, read_peaks  # noqa: E402


def main(scenes):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(SUCTION / "calyx_contact.pt", map_location="cpu", weights_only=False)
    model = ContactNet(ck["coco"])
    model.load_state_dict(ck["state"])
    model.to(device).eval()
    for scene in scenes:
        sam = json.loads((HERE / "cache" / f"sam_outlines_{scene}.json").read_text(encoding="utf-8"))
        by_frame = {}
        for key, polys in sam.items():
            if polys:
                by_frame.setdefault(int(key.split("/")[1]), []).append((key, polys))
        out = {}
        for k, entries in sorted(by_frame.items()):
            frame = cv2.imdecode(np.fromfile(str(WORK / "frames" / scene / f"{k:04d}.png"), np.uint8), cv2.IMREAD_COLOR)
            crops, wins = [], []
            for key, polys in entries:
                x, y, w, h = cv2.boundingRect(np.concatenate([np.asarray(p, np.int32).reshape(-1, 2) for p in polys]))
                box = [x, y, x + w, y + h]
                crops.append(apple_crop(frame, box))
                wins.append(crop_window(box))
            with torch.no_grad():
                peaks = read_peaks(model(image_tensor(crops, device)))
            for (key, _), (cx, cy, s), (u, v, score) in zip(entries, wins, peaks):
                out[key] = [round(float(cx + u * s), 1), round(float(cy + v * s), 1), round(float(score), 4)]
        (HERE / "cache" / f"calyx_{scene}.json").write_text(json.dumps(out), encoding="utf-8")
        scores = np.array([v[2] for v in out.values()])
        print(scene, len(out), "outlines; score >= 0.108:", int((scores >= 0.108).sum()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
