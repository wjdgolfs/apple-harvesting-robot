"""One figure: the same photo with annotated outlines and the team model's outlines at input 640 and 224, and COCO."""
import sys
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
sys.path.insert(0, str(WEEK / "통합데모_개선본"))
import demo  # noqa: E402
from detection_input import decode_rle, load_detections  # noqa: E402

PHOTO = "_MG_2669_18.png"
PANELS = (("best.pt 원본 · 입력 640", "지름/검출마스크_5장_best/raw", (0, 200, 235)),
          ("v1 · AmodalAppleSize만 · 640", "지름/검출마스크_5장_ft/raw", (255, 120, 0)),
          ("v3 · 세 자료 함께 · 640", "지름/검출마스크_5장_v3/raw", (235, 60, 180)),
          ("COCO YOLOv8x-seg · 입력 1280", "지름/검출마스크_5장_coco/raw", (40, 160, 70)))


def main():
    font = lambda size, bold=False: ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf" if bold else "C:/Windows/Fonts/malgun.ttf", size)
    with ZipFile(demo.Path("D:/Apple-harvest-data") / "02-annotated_data_fuji.zip") as z:
        polygons = demo.dataset_detections(z, PHOTO)
    with Image.open(demo.find_image(demo.Path("D:/Apple-harvest-data"), PHOTO)) as source:
        photo = source.convert("RGB")
    canvas = Image.new("RGB", (len(PANELS) * 620 + 40, 760), "#F8F7F1")
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 12), "같은 사진에서 팀 모델 이어 학습 단계별 윤곽", font=font(30, True), fill="#153C2D")
    draw.text((20, 56), "노랑: 사람이 그린 보이는 사과 윤곽(실측 사과만)   색 선: 모델 윤곽", font=font(19), fill="#465E51")
    for k, (title, folder, color) in enumerate(PANELS):
        tile = photo.copy()
        d = ImageDraw.Draw(tile)
        for p in polygons:
            pts = [tuple(q) for q in p["polygon"]]
            d.line(pts + pts[:1], fill=(255, 225, 0), width=4)
        detections = load_detections(WEEK / folder, PHOTO, photo.size)
        for det in detections:
            mask = decode_rle(det["segmentation"], photo.size[::-1]).astype("uint8")
            for contour in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]:
                pts = [tuple(map(int, q)) for q in contour.reshape(-1, 2)]
                if len(pts) > 1:
                    d.line(pts + pts[:1], fill=color, width=4)
        tile = tile.crop((137, 137, 1161, 1161)).resize((600, 600), Image.Resampling.LANCZOS)
        x = 20 + k * 620
        canvas.paste(tile, (x, 100))
        draw.text((x, 708), f"{title}  ·  검출 {len(detections)}개", font=font(18, True), fill="#153C2D")
    draw.text((20, 736), "사진과 윤곽 주석  Gené-Mola 외, AmodalAppleSize_RGB-D (CC BY 4.0)  ·  사진을 잘라 윤곽을 덧그림",
              font=font(14), fill="#465E51")
    canvas.save(HERE / "팀모델_윤곽비교.png")
    print(HERE / "팀모델_윤곽비교.png")


if __name__ == "__main__":
    main()
