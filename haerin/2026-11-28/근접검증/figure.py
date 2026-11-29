"""Figure: one clean Multi-Stage test photo with the annotated outlines and each team model's outlines (YOLO venv).

The photo is an example, picked among clean test photos (no train/val copy, > 90 bits from every train/val photo)
where large apples dominate; the panel titles carry the totals over all 326 apples of the 183 clean test photos.
"""
import io
import json
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
DATA = Path(os.environ.get("APPLE_DATA_ROOT", "D:/Apple-harvest-data"))
PHOTO = "65.jpg"
MODELS = (("best.pt 원본", "minneapple_colab_epoch08_best.pt", (0, 200, 235)),
          ("v1 · AmodalAppleSize만", "minneapple_epoch08_amodal_ft_v1.pt", (255, 120, 0)),
          ("v2 · MinneApple + AmodalAppleSize", "minneapple_epoch08_joint_ft_v2.pt", (235, 60, 180)),
          ("v3 · 세 자료 함께", "minneapple_epoch08_joint_ft_v3.pt", (40, 170, 70)))


def main():
    font = lambda size, bold=False: ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf" if bold else "C:/Windows/Fonts/malgun.ttf", size)
    results = json.loads((HERE / "근접검증_결과.json").read_text(encoding="utf-8"))["results"]
    with zipfile.ZipFile(DATA / "multistage_apple_v4/dataset-20260508.zip") as z:
        raw = z.read(f"dataset-20260508/test_resize/{PHOTO}")
        item = next(v for v in json.loads(z.read("dataset-20260508/test_resize.json")).values() if v["filename"] == PHOTO)
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    photo = Image.open(io.BytesIO(raw)).convert("RGB")
    tile_w, tile_h = 460, 345
    canvas = Image.new("RGB", (len(MODELS) * (tile_w + 20) + 20, 528), "#F8F7F1")
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 12), "가까이 찍은 사과: 팀 모델 이어 학습 단계별 윤곽", font=font(28, True), fill="#153C2D")
    draw.text((20, 52), "노랑: 사람이 그린 사과 윤곽   색 선: 모델 윤곽   괄호: 깨끗한 시험 사진 183장의 사과 326개 중 찾은 수",
              font=font(17), fill="#465E51")
    for k, (title, weights, color) in enumerate(MODELS):
        tile = photo.copy()
        d = ImageDraw.Draw(tile)
        for region in item["regions"]:
            s = region["shape_attributes"]
            pts = list(zip(s["all_points_x"], s["all_points_y"]))
            d.line(pts + pts[:1], fill=(255, 225, 0), width=4)
        pred = YOLO(str(WEEK / "weights" / weights)).predict(bgr, imgsz=640, conf=.25, retina_masks=True, verbose=False)[0]
        count = 0 if pred.masks is None else len(pred.masks.data)
        if pred.masks is not None:
            for mask in pred.masks.data.cpu().numpy().astype("uint8"):
                for contour in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]:
                    pts = [tuple(map(int, q)) for q in contour.reshape(-1, 2)]
                    if len(pts) > 1:
                        d.line(pts + pts[:1], fill=color, width=4)
        x = 20 + k * (tile_w + 20)
        canvas.paste(tile.resize((tile_w, tile_h), Image.Resampling.LANCZOS), (x, 90))
        found = results[weights]["clean"]["summary"]["matched"]
        draw.text((x, 444), f"{title}", font=font(18, True), fill="#153C2D")
        draw.text((x, 468), f"이 사진 검출 {count}개  ·  ({found})", font=font(16), fill="#153C2D")
    draw.text((20, 500), "사진과 윤곽 주석  A Multi-Stage, Pixel-Level Annotated Apple Dataset (Mendeley Data, doi 10.17632/gfcmdbvw65.4, "
              f"CC BY 4.0)  ·  시험 사진 {PHOTO}에 윤곽을 덧그림", font=font(14), fill="#465E51")
    canvas.save(HERE / "근접검증_윤곽예시.png")
    print(HERE / "근접검증_윤곽예시.png")


if __name__ == "__main__":
    main()
