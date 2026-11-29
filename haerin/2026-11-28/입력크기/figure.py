"""Pictures for v3 input 640 vs 1280 (analysis venv): outline examples on our test photos and a summary chart.

Reads compare_640_1280.py output; writes 입력1280_윤곽예시.png and 입력1280_요약.png to this folder.
"""
import importlib.util
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
W = HERE.parent
FIG = HERE
spec = importlib.util.spec_from_file_location("audit_contours", W / "외곽선/audit_contours.py")
ac = importlib.util.module_from_spec(spec); spec.loader.exec_module(ac)
from detection_input import decode_rle  # noqa: E402

R = json.loads((HERE / "입력640_1280_비교.json").read_text(encoding="utf-8"))
apples = json.loads((HERE / "윤곽_사과별_640_1280.json").read_text(encoding="utf-8"))
with zipfile.ZipFile(ac.DATA / "02-annotated_data_fuji.zip") as z:
    TEST = {r["filename"]: r for r in json.loads(z.read("02-annotated_data_fuji/gt_json/test/via_region_data_modal.json")).values()}

YEL, PINK, CYAN = (255, 221, 0), (255, 60, 200), (0, 200, 255)


def masks(folder, name):
    inst = json.loads((folder / "raw" / f"{Path(name).stem}.json").read_text(encoding="utf-8"))["instances"]
    return [decode_rle(i["segmentation"], tuple(i["segmentation"]["size"])) for i in inst]


def best_match(gt, preds):
    ious = [(gt & p).sum() / (gt | p).sum() for p in preds]
    return preds[int(np.argmax(ious))] if ious and max(ious) >= 0.5 else None


def outline(img, mask, color, x0, y0, s):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    d = ImageDraw.Draw(img)
    for c in cs:
        pts = [((x - x0 + 0.5) * s, (y - y0 + 0.5) * s) for x, y in c.reshape(-1, 2)]
        if len(pts) > 2:
            d.line(pts + [pts[0]], fill=color, width=3)


picks = [(apples[0], "가장 좋아진 사과"), (apples[len(apples) // 2], "중간 사과"), (apples[-1], "가장 나빠진 사과")]
S, PANEL = 3, 300
rows = []
for a, label in picks:
    name = a["image"]
    rgb = np.array(Image.open(ac.DATA / "ripeness/test/images" / name).convert("RGB"))
    region = next(r for r in TEST[name]["regions"].values() if str(r["region_attributes"]["apple_ID"]) == a["gt"])
    gt = ac.binary_mask(dict(polygon=list(map(list, zip(region["shape_attributes"]["all_points_x"], region["shape_attributes"]["all_points_y"])))), rgb.shape[:2])
    m640 = best_match(gt, masks(W / "지름/검출마스크_v3", name))
    m1280 = best_match(gt, masks(W / "지름/검출마스크_v3_1280", name))
    ys, xs = np.nonzero(gt | (m640 if m640 is not None else gt) | (m1280 if m1280 is not None else gt))
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) // 2 + 14
    x0, y0, x1, y1 = cx - half, cy - half, cx + half, cy + half
    crop = Image.fromarray(rgb[max(y0, 0):y1, max(x0, 0):x1]).resize((2 * half * S, 2 * half * S), Image.LANCZOS)
    tiles = []
    for mask, color, title in ((gt, YEL, "사람 주석"), (m640, PINK, f"입력 640 · 경계 F1 {a['bf1_640']:.2f}"),
                               (m1280, CYAN, f"입력 1280 · 경계 F1 {a['bf1_1280']:.2f}")):
        t = crop.copy()
        if mask is not None:
            if mask is not gt:  # white = the annotation, for comparison
                outline(t, gt, (255, 255, 255), x0, y0, S)
            outline(t, mask, color, x0, y0, S)
        tiles.append((title, t.resize((PANEL, PANEL), Image.LANCZOS)))
    rows.append((f"{label} · {name[:-4]} 사과 {a['gt']}", tiles))

bold, reg, small = (ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 22), ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 16),
                    ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 14))
gap, top, row_h = 18, 92, PANEL + 64
c = Image.new("RGB", (gap + 3 * (PANEL + gap), top + len(rows) * row_h + 40), (250, 249, 245)); d = ImageDraw.Draw(c)
d.text((gap, 14), "우리 시험 사진에서 v3 윤곽: 입력 640 대 1280", font=bold, fill=(20, 20, 20))
d.text((gap, 50), "노랑 = 사람 주석(보이는 부분), 분홍 = 입력 640, 하늘색 = 입력 1280, 흰 선 = 비교용 주석 윤곽", font=reg, fill=(60, 60, 60))
y = top
for head, tiles in rows:
    d.text((gap, y), head, font=reg, fill=(30, 30, 30))
    for k, (title, t) in enumerate(tiles):
        x = gap + k * (PANEL + gap)
        c.paste(t, (x, y + 24))
        d.text((x, y + 26 + PANEL), title, font=small, fill=(60, 60, 60))
    y += row_h
d.text((gap, c.height - 26), "사진·주석 Gené-Mola 외, AmodalAppleSize_RGB-D (CC BY 4.0) · 사과 96개 중 71개에서 1280의 경계 F1이 높음", font=small, fill=(110, 110, 110))
c.save(FIG / "입력1280_윤곽예시.png"); print("saved outline", c.size)

# --- summary chart: one panel per check, 640 vs 1280 --------------------------------------------------------
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
C640, C1280 = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "font.size": 11})
ms = R["multistage_clean"]
vs = R["val_splits"]
panels = [
    ("우리 시험 24장\n찾은 사과 (117개 중)", R["outline_24_640"]["matches"], R["outline_24_1280"]["matches"], "{:.0f}개", 117, True),
    ("우리 시험 24장\n경계 F1", R["outline_24_640"]["matched_mean_boundary_f1"], R["outline_24_1280"]["matched_mean_boundary_f1"], "{:.2f}", 1, True),
    ("같은 사과 96개\n지름 오차 (낮을수록 좋음)", R["diameter_24_paired_640_vs_1280"]["mae_640"], R["diameter_24_paired_640_vs_1280"]["mae_1280"], "{:.2f} mm", 7, False),
    ("가까이 찍은 사과\n찾은 수 (326개 중)", int(ms["640"]["matched"].split("/")[0]), int(ms["1280"]["matched"].split("/")[0]), "{:.0f}개", 326, True),
    ("MinneApple 검증\n박스 mAP50", 100 * vs["640"]["MinneApple val"]["box_map50"], 100 * vs["1280"]["MinneApple val"]["box_map50"], "{:.1f}%", 100, True),
]
fig, axes = plt.subplots(1, len(panels), figsize=(15, 4.6), dpi=150)
fig.subplots_adjust(top=0.72, bottom=0.12, left=0.03, right=0.99, wspace=0.35)
fig.text(0.03, 0.95, "v3 입력 1280: 우리 사진의 윤곽은 좋아지지만 가까운 사과와 MinneApple은 나빠짐", fontsize=15, fontweight="bold", color=INK)
fig.text(0.03, 0.885, "왼쪽 막대 = 입력 640 (지금 설정), 오른쪽 막대 = 입력 1280 · 같은 v3 가중치, 신뢰도 0.25", fontsize=11, color=INK2)
for ax, (title, a, b, fmt, top_v, higher_better) in zip(axes, panels):
    ax.bar([0, 1], [a, b], width=0.5, color=[C640, C1280])
    ax.set_xticks([0, 1], ["640", "1280"])
    ax.set_ylim(0, top_v * 1.12)
    ax.set_yticks([])
    ax.grid(False)
    for x, v in ((0, a), (1, b)):
        ax.text(x, v + top_v * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=11, color=INK)
    ax.set_title(title, fontsize=11.5, color=INK, loc="left", pad=8)
    ax.tick_params(axis="x", length=0, labelsize=11)
fig.text(0.03, 0.02, "지름 오차 차이 +0.42 mm (95% 범위 -0.35~+1.28, 사과 단위 재표본) · 근접 사과는 학습 사진과 겹치지 않는 깨끗한 시험 사진 183장",
         fontsize=9.5, color="#8a8984")
fig.savefig(FIG / "입력1280_요약.png"); print("saved chart")
