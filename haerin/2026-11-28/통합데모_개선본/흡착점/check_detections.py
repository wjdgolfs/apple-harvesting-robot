"""Check projected contact footprints from the demo against independent visible fruit masks."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw, ImageFont

from suction import FRONT_LIMIT
from train import measurement_helpers, source_frame

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detection_input import decode_rle, load_detections


def match(truth, predicted):
    pairs = []
    for key, (mask, _) in truth.items():
        for det_id, prediction in predicted.items():
            overlap = np.count_nonzero(mask & prediction)
            if overlap:
                iou = overlap / np.count_nonzero(mask | prediction)
                if iou >= .5:
                    pairs.append((iou, key, det_id))
    used = set()
    matched = {}
    for _, key, det_id in sorted(pairs, reverse=True):
        if key not in used and det_id not in matched:
            used.add(key)
            matched[det_id] = key
    return matched


def draw_comparison(cases, annotations, payloads, archive_path, picture):
    """Choose two views of the same apple, one with clearance and one crossing its outline."""
    fit = [c for c in cases if c.get("fits")]
    misses = [c for c in cases if c.get("fits") is False and c["annotated_clearance_px"] < c["radius_px"]]
    pairs = [(a, b) for a in fit for b in misses if a["apple_id"] == b["apple_id"]]
    if not pairs:
        raise ValueError("No paired same-apple comparison is available")
    pair = max(pairs, key=lambda p: p[0]["annotated_clearance_px"] - p[0]["radius_px"])
    board = Image.new("RGB", (962, 638), "white")
    draw = ImageDraw.Draw(board)
    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 19)
    title = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 27)
    draw.text((22, 12), f"같은 사과 #{pair[0]['apple_id']}에서 비교한 30 mm 흡착 후보", font=title, fill="#152e26")
    draw.text((22, 55), "초록선  사람이 표시한 사과 표면     파란 원  가정한 컵 면적     파란 점  예측 중심", font=font, fill="#36453d")
    with ZipFile(archive_path) as archive:
        images = {Path(n).name: n for n in archive.namelist() if "/images/" in n and n.endswith(".png")}
        for index, c in enumerate(pair):
            name, key = c["image"], c["apple_id"]
            polygon = np.array(annotations[name][key]["modal"])
            x, y = c["xy_px"]
            r = c["radius_px"]
            lower = np.minimum(polygon.min(axis=0), [x-r, y-r])
            upper = np.maximum(polygon.max(axis=0), [x+r, y+r])
            side = max(60, int(np.ceil(max(upper-lower) * 1.28)))
            left, top = np.floor((upper + lower - side) / 2).astype(int)
            scale = 448 / side
            with archive.open(images[name]) as stream, Image.open(stream) as image:
                crop = image.convert("RGB").crop((left, top, left+side, top+side)).resize((448, 448), Image.Resampling.LANCZOS)
            pen = ImageDraw.Draw(crop)
            line = [((a-left)*scale, (b-top)*scale) for a,b in polygon]
            pen.line(line + line[:1], fill="#70ff65", width=3)
            box = ((x-r-left)*scale, (y-r-top)*scale, (x+r-left)*scale, (y+r-top)*scale)
            pen.ellipse(box, outline="#061e42", width=5)
            pen.ellipse(box, outline="#4bdeff", width=3)
            px, py = (x-left)*scale, (y-top)*scale
            pen.ellipse((px-4, py-4, px+4, py+4), fill="#4bdeff", outline="#061e42")
            dx = 22 + index * 470
            board.paste(crop, (dx, 91))
            draw.text((dx, 545), "컵이 표면 안에 들어옴" if c["fits"] else "컵 가장자리가 윤곽을 넘음", font=title, fill="#152e26")
            apple = next(a for p in payloads if p["image"] == name for a in p["apples"] if a["id"] == c["detection_id"])
            size = f"{apple['diameter_mm']:.0f} mm" if apple["diameter_mm"] else "지름 보류"
            mass = f"{apple['weight_g']:.0f} g" if apple["weight_g"] else "무게 보류"
            draw.text((dx, 586), f"{Path(name).stem}   ·   추정 {size} / {mass}", font=font, fill="#36453d")
    draw.text((22, 615), "영상  Gené-Mola et al., AmodalAppleSize_RGB-D (CC BY 4.0)  ·  원본 확대 및 윤곽 표시", font=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 14), fill="#55635f")
    board.save(picture)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--zip", type=Path, default=Path("D:/Apple-harvest-data/02-annotated_data_fuji.zip"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, help="Optional same-apple, two-view PNG (Windows font)")
    args = parser.parse_args()
    helpers = measurement_helpers()
    files = sorted(args.results.glob("*_결과.json"))
    if not files:
        raise ValueError("No demo results to evaluate")
    payloads = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    names = {p["image"] for p in payloads}
    split = json.loads((Path(__file__).parent / "split_ids.json").read_text(encoding="utf-8"))
    assert all(source_frame(name) in split["test"]["source_frames"] for name in names)
    annotations = {name: {} for name in names}
    with ZipFile(args.zip) as archive:
        for s in ("train", "val", "test"):
            for (name, key), polys in helpers.read_pairs(archive, s).items():
                if name in names:
                    assert key in split["test"]["apples"]
                    annotations[name][key] = polys
    counts, cases = Counter(), []
    for p in payloads:
        name = p["image"]
        detections = load_detections(args.detections, name, (1300, 1300))
        predicted = {str(d["id"]): decode_rle(d["segmentation"], (1300, 1300)) for d in detections}
        truth = {}
        for key, polys in annotations[name].items():
            mask = np.zeros((1300, 1300), dtype=bool)
            part, (l, t) = helpers.rasterize(polys["modal"], mask.shape)
            mask[t:t + part.shape[0], l:l + part.shape[1]] = part
            truth[key] = mask, np.array(polys["amodal"])
        matches = match(truth, predicted)
        counts.update(images=1, annotated=len(truth), detections=len(predicted), matched=len(matches),
                      missed=len(truth) - len(matches))
        for apple in p["apples"]:
            contact = apple["suction"]
            key = matches.get(apple["id"])
            case = dict(image=name, detection_id=apple["id"], apple_id=key, xy_px=contact["xy_px"])
            cases.append(case)
            if contact["xy_px"] is None:
                counts["held"] += 1
                continue
            counts["issued"] += 1
            if key is None:
                counts["issued_unmatched"] += 1
                continue
            mask, amodal = truth[key]
            x, y = contact["xy_px"]
            clearance = float(ndimage.distance_transform_edt(mask)[y, x])
            lo, hi = amodal.min(axis=0), amodal.max(axis=0)
            radial = float(np.linalg.norm(((x, y) - (hi + lo) / 2) / ((hi - lo) / 2)))
            fits = clearance > contact["radius_px"] + 1
            frontal = radial <= FRONT_LIMIT
            counts.update(issued_matched=1, center_inside=int(mask[y, x]), cup_inside=int(fits),
                          frontal_and_inside=int(fits and frontal))
            case.update(radius_px=contact["radius_px"], annotated_clearance_px=clearance,
                        radial_fraction=radial, fits=fits, frontal=frontal)
    report = dict(counts=dict(counts), cases=cases)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.comparison:
        draw_comparison(cases, annotations, payloads, args.zip, args.comparison)
    print(json.dumps(dict(counts)))


if __name__ == "__main__":
    main()
