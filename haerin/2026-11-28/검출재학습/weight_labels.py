"""Draw ripeness, diameter and weight right next to each apple on the demo photos (analysis venv).

Reads the integrated demo's output (데모_<model>/<photo>_결과.json, 통합데모_개선본/demo.py run unchanged) and the
detector outlines it used (지름/검출마스크_5장_<model>/raw/<photo>.json, original-pixel RLE). Apples are matched by
the detection id. Weight comes from the demo's diameter (depth from the RGB-D camera) and is "보류" when the demo
holds the diameter. Usage: python weight_labels.py v4n  -> 데모_<model>/<photo>_무게라벨.jpg
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
DATA = Path("D:/Apple-harvest-data")
spec = importlib.util.spec_from_file_location("detection_input", WEEK / "통합데모_개선본/detection_input.py")
di = importlib.util.module_from_spec(spec); spec.loader.exec_module(di)
COL = {"ripe": (227, 73, 72), "hold": (150, 150, 145), "unripe": (12, 163, 12)}
KO = {"ripe": "익음", "hold": "보류", "unripe": "미숙"}
PHOTOS = ("_MG_2669_18", "_MG_2724_16", "_MG_2756_08", "_MG_2765_14", "_MG_2800_19")


def find_image(name):
    """Same lookup as 통합데모_개선본/demo.py find_image."""
    for split in ("test", "val", "train"):
        p = DATA / "ripeness" / split / "images" / name
        if p.exists():
            return p
    return None


def main(model):
    out_dir = HERE / f"데모_{model}"
    font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 22)
    for stem in PHOTOS:
        res = json.loads((out_dir / f"{stem}_결과.json").read_text(encoding="utf-8"))
        det = json.loads((HERE / f"지름/검출마스크_5장_{model}/raw/{stem}.json").read_text(encoding="utf-8"))
        path = find_image(f"{stem}.png")
        if path is None:
            print("no image", stem); continue
        im = Image.open(path).convert("RGB")
        arr = np.array(im)
        masks = {str(i["id"]): di.decode_rle(i["segmentation"], arr.shape[:2]) for i in det["instances"]}
        for a in res["apples"]:
            m = masks.get(str(a["id"]))
            if m is None:
                continue
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.polylines(arr, cs, True, COL.get(a["ripeness"], (255, 255, 255)), 4, cv2.LINE_AA)
        im = Image.fromarray(arr); d = ImageDraw.Draw(im)
        for a in res["apples"]:
            m = masks.get(str(a["id"]))
            if m is None:
                continue
            ys, xs = np.nonzero(m)
            x, y = int(xs.min()), int(ys.min())
            dia = f"{a['diameter_mm']:.0f} mm" if a.get("diameter_mm") else "지름 보류"
            w = f"{a['weight_g']:.0f} g" if a.get("weight_g") else "무게 보류"
            t = f"{a['number']} {KO.get(a['ripeness'], a['ripeness'])} · {dia} · {w}"
            tw = d.textlength(t, font=font)
            y0 = max(0, y - 30)
            x0 = min(max(0, x), im.width - tw - 12)
            d.rectangle([x0, y0, x0 + tw + 12, y0 + 28], fill=(20, 24, 22))
            d.text((x0 + 6, y0 + 1), t, font=font, fill=COL.get(a["ripeness"], (255, 255, 255)))
        head = f"{model} 윤곽 · 익음도 · 지름(깊이로 환산) · 무게 = 0.0037 × 지름^2.52 · {stem}"
        d.rectangle([0, 0, d.textlength(head, font=font) + 16, 32], fill=(17, 32, 24)); d.text((8, 2), head, font=font, fill=(229, 246, 233))
        im.save(out_dir / f"{stem}_무게라벨.jpg", quality=88)
        print(stem, len(res["apples"]), "apples")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v4n")
