"""Grid of test views for checking the bottom (calyx-side) approach by eye.

Each tile: visible outline (white), fitted full outline (cyan), sphere from the dataset (yellow, dashed),
bottom cup point (cyan triangle) and the true bottom (yellow dot), the corridor below coloured by its decision
(green = candidate, red = blocked, grey = hold) with obstacle pixels in red.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import io
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import evaluate_bottom as E
from bottom_approach import DEFAULT, label, plan

FONT = "C:/Windows/Fonts/malgun.ttf"
COLOR = {"candidate": (40, 200, 90), "blocked": (235, 60, 60), "hold": (150, 150, 150)}


def tile(rgb, depth, view, result, size=300):
    t = view["sphere"]
    span = 2.2 * t["r"] + result.get("px_per_mm", t["r"] / 37) * 110
    x0, y0 = int(t["cx"] - span / 2), int(t["cy"] - 1.3 * t["r"])
    box = (x0, y0, x0 + int(span), y0 + int(span))
    crop = Image.fromarray(rgb).crop(box)
    k = size / span
    crop = crop.resize((size, size), Image.Resampling.LANCZOS)
    img = np.asarray(crop).copy()

    def p(x, y):
        return int(round((x - box[0]) * k)), int(round((y - box[1]) * k))

    lane = result.get("corridor")
    if lane:
        bx0, by0, bx1, by1 = lane["box_px"]
        col = COLOR[result["status"]]
        if result.get("mode") == "rgbd" and result["status"] == "blocked":
            # Re-mark the obstacle pixels for display only.
            X0, Y0 = max(0, int(bx0)), max(0, int(by0))
            X1, Y1 = min(depth.shape[1], int(np.ceil(bx1))), min(depth.shape[0], int(np.ceil(by1)))
            if X1 > X0 and Y1 > Y0:
                d = depth[Y0:Y1, X0:X1] * 1000
                yy, xx = np.mgrid[Y0:Y1, X0:X1]
                dx = (xx + .5 - result["circle_px"][0]) / result["px_per_mm"]
                half = np.sqrt(np.maximum(0, (lane["width_mm"] / 2) ** 2 - dx ** 2))
                z = result["depth_m"] * 1000
                hit = (d > 0) & (d >= z - half - 10) & (d <= z + half + 10)
                for y, x in zip(*np.nonzero(hit[::2, ::2])):
                    cx, cy = p(X0 + 2 * x, Y0 + 2 * y)
                    if 0 <= cx < size and 0 <= cy < size:
                        img[cy, cx] = (255, 40, 40)
        cv2.rectangle(img, p(bx0, by0), p(bx1, by1), col, 2)
    for path in [view["target"]]:
        (left, top), mask = path
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            pts = np.array([p(x + left, y + top) for x, y in c.reshape(-1, 2)], np.int32)
            cv2.polylines(img, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)
    for a in np.arange(0, 2 * np.pi, np.pi / 18):
        b = a + np.pi / 36
        cv2.line(img, p(t["cx"] + t["r"] * np.cos(a), t["cy"] + t["r"] * np.sin(a)),
                 p(t["cx"] + t["r"] * np.cos(b), t["cy"] + t["r"] * np.sin(b)), (255, 220, 0), 1, cv2.LINE_AA)
    if result.get("circle_px"):
        cx, cy, r = result["circle_px"]
        cv2.circle(img, p(cx, cy), int(round(r * k)), (60, 230, 255), 1, cv2.LINE_AA)
        bx, by = p(*result["xy_px"])
        tri = np.array([(bx, by - 1), (bx - 7, by + 11), (bx + 7, by + 11)], np.int32)
        cv2.fillPoly(img, [tri], (60, 230, 255))
        cv2.polylines(img, [tri], True, (10, 30, 40), 1, cv2.LINE_AA)
    gx, gy = p(t["cx"], t["cy"] + t["r"])
    cv2.circle(img, (gx, gy), 4, (255, 220, 0), -1, cv2.LINE_AA)
    return Image.fromarray(img)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=Path("D:/Apple-harvest-data/02-annotated_data_fuji.zip"))
    parser.add_argument("--per-group", type=int, default=3)
    parser.add_argument("--out", type=Path, default=E.HERE / "아래접근_예시.png")
    args = parser.parse_args()
    chosen = json.loads((E.HERE / "bottom_metrics.json").read_text(encoding="utf-8"))["chosen"]
    s = replace(DEFAULT, occluder_mm=chosen["occluder_mm"], trim=chosen["trim"])
    split_ids = json.loads((E.HERE / "split_ids.json").read_text(encoding="utf-8"))
    archive = ZipFile(args.zip)
    per_image, views = E.load_views(archive, split_ids, "test")
    prepared = E.prepare(archive, per_image, views, E.demo.load_settings(), E.demo.measure.table(archive, "GT_diameter.txt"))
    found = defaultdict(list)
    for i, vv in enumerate(E.with_depth(archive, prepared)):
        result = plan(vv["target"], vv["others"], vv["depth"].shape, vv["depth"], vv["focal"],
                      vv["diameter_mm"], vv["valid"], s, rgb=vv["rgb"])
        found[f"{result['status']}:{result['reason']}"].append((i, result))
    rng = np.random.default_rng(20261204)
    groups = {}
    for k, g in found.items():
        picked = [g[j] for j in sorted(rng.choice(len(g), min(args.per_group, len(g)), replace=False))]
        groups[k] = [(dict(prepared[i], depth=E.load_depth(archive, prepared[i]["name"])), r) for i, r in picked]
    tiles = []
    for key in sorted(groups):
        for v, result in groups[key]:
            rgb = np.asarray(Image.open(io.BytesIO(archive.read(
                [n for n in archive.namelist() if n.endswith("/" + v["name"]) and "/images/" in n][0]))).convert("RGB"))
            tiles.append((tile(rgb, v["depth"], v, result), result, v))
    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 310 + 10, rows * 350 + 70), "#fcfcfb")
    d = ImageDraw.Draw(sheet)
    title, small = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 14)
    d.text((10, 10), "아래(꽃받침 쪽) 접근점 · 시험 사진 · 하늘색 = 추정 윤곽·접근점, 노랑 = 데이터셋 구(정답) 아래 끝, "
                     "상자 = 아래 60 mm × 100 mm 통로(초록 후보 · 빨강 막힘 · 회색 보류)", font=small, fill="#0b0b0b")
    for j, (img, result, v) in enumerate(tiles):
        x, y = 10 + (j % cols) * 310, 40 + (j // cols) * 350
        sheet.paste(img, (x, y))
        err = None
        if result.get("xy_px"):
            t = v["sphere"]
            err = np.hypot(result["xy_px"][0] - t["cx"], result["xy_px"][1] - t["cy"] - t["r"]) * t["z_mm"] / v["focal"]
        text = label(result)
        d.text((x, y + 304), text, font=title if len(text) < 14 else small, fill="#0b0b0b")
        d.text((x, y + 328), f"{v['name']} #{v['apple']} · 보임 {v['visible_fraction']:.0%}"
               + (f" · 오차 {err:.0f} mm" if err is not None else ""), font=small, fill="#52514e")
    sheet.save(args.out, optimize=True)
    print(args.out, {k: len(g) for k, g in groups.items()})


if __name__ == "__main__":
    main()
