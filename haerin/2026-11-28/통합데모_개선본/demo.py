"""One orchard image in, one result screen out: ripeness, diameter and hold reasons per apple.

Input masks come from detection JSON files (the hand-off format for the YOLO segmentation side), one per image
named <image stem>.json. Without them, the demo uses the dataset's own visible-apple polygons as stand-in detections.

    <stem>.json = {"image": "<file name>", "instances": [{"id": "<str>", "polygon": [[x, y], ...], "score": <float>}]}

Coordinates are pixels of the original PNG (1300 x 1300; the 1024 x 1024 photo occupies pixels 137..1160).
Ripeness uses the colour-feature model chosen again on validation in 익음도보강 (select_model.py) with a
three-way decision (ripe / unripe / hold); --ripeness-model finetuned or linear selects the earlier ResNet18 models. Diameter uses the pinhole rule and hold settings
chosen in 지름추정; by default an apple with usable depth gets a diameter from the shape model of
지름추정/shape_model.py with a 90 % error range and a confidence (--diameter-method hold: the earlier hold rule).
Weight uses the diameter formula of 무게추정, with the range carried through.
"""

import argparse
import csv
import importlib.util
import io
import json
import os
import pickle
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
import torch
from torch import nn
from torchvision.models import resnet18

from detection_input import decode_rle, load_detections, outline_paths, visible_geometry

HERE = Path(__file__).resolve().parent
# Use sibling experiment files when installed back into the original project.
BASE = HERE.parent if (HERE.parent / "전이학습/imagenet_encoder.py").is_file() else (
    HERE.parents[1] / "2026-11-16" if (HERE.parents[1] / "2026-11-16/전이학습/imagenet_encoder.py").is_file() else
    Path(os.environ.get("APPLE_VISION_ROOT", "C:/apple-harvest-vision")) / "haerin/2026-11-16"
)
sys.path.insert(0, str(BASE / "전이학습"))
from imagenet_encoder import build_encoder, encode_batch  # noqa: E402

ZIP_ROOT = "02-annotated_data_fuji"
PADDED_SHAPE, INNER_MIN, INNER_MAX = (1300, 1300), 137, 1160
# A visible outline this close to the photo edge is treated as cut by it. Outlines stop a few pixels inside the
# edge; 10 px had the best F1 (0.93) against 'full outline leaves the photo' on train+val.
EDGE_MARGIN_PX = 10
FONT = "C:/Windows/Fonts/malgun.ttf"
RIPE, UNRIPE, HOLD = "#e34948", "#0ca30c", "#8a8984"
KO = {"ripe": "익음", "unripe": "미숙", "hold": "보류"}
COLOR = {"ripe": RIPE, "unripe": UNRIPE, "hold": HOLD}
LANE = {"candidate": "#2fc46a", "blocked": RIPE, "hold": HOLD}
BOTTOM_REASON = {"fruit_below": "사과", "branch_or_leaf_below": "가지·잎"}


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = module_from_file("prepare_ripeness", BASE / "전이학습/ripeness/prepare_ripeness.py")
color = module_from_file("color_features", BASE / "익음도보강/color_features.py")
shape = module_from_file("shape_features", BASE / "지름추정/shape_features.py")
measure = module_from_file("measure_instances", BASE / "지름추정/measure_instances.py")


def find_image(data_root, name):
    for split in ("test", "val", "train"):
        path = data_root / "ripeness" / split / "images" / name
        if path.exists():
            return path
    raise FileNotFoundError(f"{name} not found under {data_root / 'ripeness'}")


class Ripeness:
    """Ripeness scorer with its decision thresholds and the train/val/test split of the apples it learned from."""

    def __init__(self, kind, device, weights, head_path, policy="previous"):
        self.device = device
        splits = {}
        self.kind = kind
        if kind == "color":
            sel = json.loads((BASE / "익음도보강/results/model_selection.json").read_text(encoding="utf-8"))
            strict = json.loads((BASE / "익음도보강/results/error_types.json").read_text(encoding="utf-8"))["strict_ripe_threshold"]
            if sel["chosen"] != "color_boosting":
                raise ValueError(f"Demo implements the colour boosting model, selection chose {sel['chosen']}")
            self.t_ripe, self.t_unripe = strict["color_boosting"], sel["thresholds"]["color_boosting"][1]
            if policy == "week13":
                self.t_unripe = 0.54  # published validation operating point, in the supplied week-12 deck
            with (BASE / "익음도보강/weights/ripeness_color_boosting.pkl").open("rb") as stream:
                saved = pickle.load(stream)
            if saved["version"] != color.VERSION:
                raise ValueError("Colour feature version differs from the saved model")
            self.model, self.head = saved["model"], None
            split_file = BASE / "익음도보강/results/apple_splits.csv"
            self.label = (f"익음도: 색 특징 부스팅(검증으로 재선정), 익음 ≥ {self.t_ripe:.2f} · 미숙 < {self.t_unripe:.2f} · 사이는 보류")
        elif kind == "finetuned":
            meta = json.loads((BASE / "익음도보강/results/metrics.json").read_text(encoding="utf-8"))
            th = meta["models"][meta["kept_finetune"]]["thresholds"]
            self.t_ripe, self.t_unripe = th["ripe"], th["unripe"]
            checkpoint = torch.load(BASE / "익음도보강/weights/ripeness_finetuned.pt", map_location="cpu", weights_only=True)
            model = resnet18(weights=None)
            model.fc = nn.Linear(512, 1)
            model.load_state_dict(checkpoint["state_dict"])
            self.model, self.head = model.to(device).eval(), None
            split_file = BASE / "익음도보강/results/apple_splits.csv"
            self.label = (f"익음도: ResNet18 미세조정, 익음 ≥ {self.t_ripe:.2f} · 미숙 < {self.t_unripe:.2f} · 사이는 보류")
        else:
            self.head = torch.load(head_path, map_location="cpu", weights_only=True)
            self.t_ripe = self.t_unripe = float(self.head["threshold"])
            self.model = build_encoder(weights, device)
            split_file = BASE / "ripeness/results/linked_predictions.csv"
            self.label = f"익음도: ImageNet ResNet18 고정 + 가림증강 분류층, 문턱 로짓 {self.t_ripe:.2f}"
        with split_file.open(encoding="utf-8-sig", newline="") as stream:
            for r in csv.DictReader(stream):
                splits.setdefault(r["apple_id"], set()).add(r["split"])
        self.splits = splits
        if kind == "color":  # first call of the colour features and the boosting model, excluded from timing
            self.region_scores([(Image.new("RGB", (40, 40), (200, 40, 40)), np.ones((40, 40), bool))] * 4)
        else:
            for n in (1, 4, 8, 12, 16):  # warm-up for typical batch sizes, excluded from timing
                encode_batch(self.model, [Image.new("RGB", (160, 160))] * n, device)

    def region_scores(self, regions):
        """Scores for (image, visible mask) pairs; the mask is a boolean array of the image size."""
        if not regions:
            return []
        if self.kind == "color":
            x = np.stack([color.features(np.asarray(image.convert("RGB"))[mask]) for image, mask in regions])
            return self.model.predict_proba(x)[:, 1].tolist()
        crops = []
        for image, mask in regions:
            ys, xs = np.nonzero(mask)
            crops.append(prepare.fit_square(image.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))))
        return self.scores(crops)

    def scores(self, crops):
        out = encode_batch(self.model, crops, self.device).double()
        if self.head is None:
            return out[:, 0].tolist()
        return (((out - self.head["mean"]) / self.head["scale"]).mv(self.head["weight"]) + self.head["bias"]).tolist()

    def decide(self, score):
        return "ripe" if score >= self.t_ripe else "unripe" if score < self.t_unripe else "hold"


def truth_tables(archive, name):
    """Calliper diameters and linked ripeness labels, only for the comparison lines."""
    diameters = measure.table(archive, "GT_diameter.txt")
    with (BASE / "integration/results/linked_instances.csv").open(encoding="utf-8-sig", newline="") as stream:
        labels = {r["apple_id"]: r["label"] for r in csv.DictReader(stream) if r["filename"] == name}
    return diameters, labels


def dataset_detections(archive, name):
    for split in ("test", "val", "train"):
        for row in json.loads(archive.read(f"{ZIP_ROOT}/gt_json/{split}/via_region_data_modal.json")).values():
            if row["filename"] == name:
                return [dict(id=r["region_attributes"]["apple_ID"], score=None,
                             polygon=[list(p) for p in zip(r["shape_attributes"]["all_points_x"],
                                                           r["shape_attributes"]["all_points_y"])])
                        for r in row["regions"].values()]
    raise KeyError(f"No visible-apple polygons for {name}")


def touches_edge(left, top, right, bottom, shape):
    """Whether an inclusive pixel box reaches the edge of the photo inside the PNG."""
    padded = tuple(shape) == PADDED_SHAPE
    low = INNER_MIN if padded else 0
    high_x, high_y = (INNER_MAX, INNER_MAX) if padded else (shape[1] - 1, shape[0] - 1)
    m = EDGE_MARGIN_PX
    return bool(left <= low + m or top <= low + m or right >= high_x - m or bottom >= high_y - m)


_SHAPE = {}


def shape_model():
    """The shape model of 지름추정/shape_model.py (loaded once)."""
    if not _SHAPE:
        with (BASE / "지름추정/weights/shape_model.pkl").open("rb") as stream:
            saved = pickle.load(stream)
        if saved["version"] != shape.VERSION or tuple(saved["names"]) != shape.NAMES:
            raise ValueError("Shape features differ from the saved diameter model")
        _SHAPE.update(saved)
    return _SHAPE


def rasterize_geometry(geometry, photo_shape):
    """Rasterize on the original pixel grid and crop only after decoding."""
    if not isinstance(geometry, dict):
        return measure.rasterize([tuple(p) for p in geometry], photo_shape)
    mask = decode_rle(geometry, photo_shape)
    ys, xs = np.nonzero(mask)
    left, top = int(xs.min()), int(ys.min())
    return mask[top:ys.max() + 1, left:xs.max() + 1], (left, top)


def diameter_of(polygon, depth, focal, settings):
    """Diameter of one visible outline given as a polygon in photo pixels."""
    mask, (left, top) = rasterize_geometry(polygon, depth.shape)
    window = depth[top:top + mask.shape[0], left:left + mask.shape[1]]
    return measure_region(mask, left, top, window, depth.shape, focal, settings)


def measure_region(mask, left, top, depth_window, photo_shape, focal, settings):
    """Diameter of one visible mask (boolean, depth_window aligned with it; left/top = its place in the photo).

    shape (default): every apple inside the photo with depth gets the shape-model diameter, a 90 % error range and a
    confidence; an apple cut by the photo edge or with under half of its depth valid gets a reference estimate
    (confidence '참고', wider range; --no-supplement holds it instead, as in video another frame is better);
    hold: the earlier rule, longer side x depth / focal x scale, held at the photo edge or below the fill threshold.
    """
    ys, xs = np.nonzero(mask)
    if not xs.size:
        return dict(longer_side_px=0, fill_ratio=0.0, depth_valid_fraction=0.0, edge=False, depth_m=None, diameter_mm=None,
                    diameter_range_mm=None, confidence="", hold_reason="보이는 영역 없음", diameter_uncorrected_mm=None,
                    diameter_estimate_mm=None, diameter_rule_mm=None, estimate_note="")
    side = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
    fill = mask.sum() / (np.pi / 4 * side ** 2)
    inside = depth_window[mask]
    valid_fraction = float((np.isfinite(inside) & (inside > 0)).mean())
    core = depth_window[ndimage.binary_erosion(mask, iterations=measure.EROSION_PX)]
    core = core[np.isfinite(core) & (core > 0)]
    touches = touches_edge(left + xs.min(), top + ys.min(), left + xs.max(), top + ys.max(), photo_shape)
    out = dict(longer_side_px=int(side), fill_ratio=float(fill), depth_valid_fraction=valid_fraction, edge=bool(touches),
               depth_m=float(np.median(core)) if core.size else None, diameter_mm=None, diameter_range_mm=None,
               confidence="", hold_reason="", diameter_uncorrected_mm=None, diameter_estimate_mm=None, diameter_rule_mm=None,
               estimate_note="")
    if not core.size:
        out["hold_reason"] = "깊이 부족"
        return out
    out["diameter_uncorrected_mm"] = float(1000 * side * out["depth_m"] / focal)
    out["diameter_estimate_mm"] = out["diameter_uncorrected_mm"] * settings["diameter_scale"]
    # cut by the photo edge or under half of the depth valid: in video another frame is better
    gap = "화면 경계" if touches else "깊이 부족" if valid_fraction < settings["min_depth_valid"] else ""
    rule_ok = not gap and fill >= settings["fill_threshold"]
    out["diameter_rule_mm"] = out["diameter_estimate_mm"] if rule_ok else None
    if settings["diameter_method"] == "hold":
        out["hold_reason"] = gap or ("" if rule_ok else f"가림 의심 (채움 {fill:.2f})")
        if not out["hold_reason"]:
            out["diameter_mm"] = out["diameter_estimate_mm"]
        return out
    if gap and not settings["supplement"]:
        out["hold_reason"] = gap
        return out
    model = shape_model()
    f = shape.features(mask, out["depth_m"], focal)
    if touches:  # reference estimate from the model trained with an edge flag
        out["diameter_mm"] = float(model["edge_model"].predict(np.array([f + [1.0]]))[0])
        out["diameter_range_mm"] = float(model["supplement_range_mm"]["경계"])
    else:
        out["diameter_mm"] = float(model["model"].predict(np.array([f]))[0])
        out["diameter_range_mm"] = float(model["supplement_range_mm"]["깊이"] if gap else model["range_mm"][shape.confidence(fill)])
    out["confidence"] = "참고" if gap else shape.confidence(fill)
    out["estimate_note"] = f"{gap} 보완" if gap else ""
    return out


def region_of(rgb, polygon):
    """The polygon's bounding box of the photo and its filled visible mask."""
    mask, (left, top) = rasterize_geometry(polygon, (rgb.height, rgb.width))
    return rgb.crop((left, top, left + mask.shape[1], top + mask.shape[0])), mask


def draw_input(rgb, name, path):
    """Same layout as the result screen, photo only: the first frame of each demo-video segment."""
    box = Image.eval(rgb, lambda v: 255 if v > 0 else 0).convert("L").getbbox() or (0, 0, *rgb.size)
    photo = rgb.crop(box)
    scale = 860 / max(photo.size)
    photo = photo.resize((round(photo.width * scale), round(photo.height * scale)), Image.Resampling.LANCZOS)
    title, body = (ImageFont.truetype(FONT, s) for s in (28, 18))
    canvas = Image.new("RGB", (photo.width + 640, 84 + max(photo.height, 860) + 52), "#fcfcfb")
    canvas.paste(photo, (24, 84))
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 22), "입력: 과수원 RGB-D 사진", font=title, fill="#0b0b0b")
    draw.text((photo.width + 56, 90), f"{name}\n\n분석 중…\n· 사과 윤곽\n· 익음도\n· 지름(깊이)\n· 예상 무게", font=body, fill="#52514e")
    canvas.save(path, optimize=True)


def draw_screen(rgb, results, settings, timing, path):
    """Photo with coloured outlines and numbered tags, plus a per-apple table on the right."""
    box = Image.eval(rgb, lambda v: 255 if v > 0 else 0).convert("L").getbbox() or (0, 0, *rgb.size)
    photo = rgb.crop(box)
    scale = 860 / max(photo.size)
    photo = photo.resize((round(photo.width * scale), round(photo.height * scale)), Image.Resampling.LANCZOS)
    title, body, small, tag_font = (ImageFont.truetype(FONT, s) for s in (28, 18, 15, 17))
    canvas = Image.new("RGB", (photo.width + 640, 84 + max(photo.height, 860) + 52), "#fcfcfb")
    canvas.paste(photo, (24, 84))
    draw = ImageDraw.Draw(canvas)
    heading = "사과별 결과 화면 · 익음도 · 지름 · 무게"
    draw.text((24, 22), heading + (" · 흡착 후보점" if settings.get("suction") else " · 판단 보류"), font=title, fill="#0b0b0b")
    draw.text((photo.width + 56, 52), "윤곽 색 = 익음도 예측 (빨강 익음, 초록 미숙, 회색 보류)", font=small, fill="#52514e")
    for r in results:
        paths = [[((x - box[0]) * scale + 24, (y - box[1]) * scale + 84) for x, y in path]
                 for path in r["outlines"]]
        color = COLOR[r["ripeness"]]
        for pts in paths:
            draw.line(pts + pts[:1], fill="white", width=5)
            draw.line(pts + pts[:1], fill=color, width=3)
        contact = r.get("suction")
        if contact and contact.get("approach") == "bottom":
            lane = contact.get("corridor")
            if lane:
                left_px, top_px = 24, 84
                right_px, bottom_px = 24 + photo.width, 84 + photo.height
                bx0, by0, bx1, by1 = lane["box_px"]
                rect = (max(left_px, (bx0 - box[0]) * scale + 24), max(top_px, (by0 - box[1]) * scale + 84),
                        min(right_px, (bx1 - box[0]) * scale + 24), min(bottom_px, (by1 - box[1]) * scale + 84))
                if rect[2] > rect[0] and rect[3] > rect[1]:
                    draw.rectangle(rect, outline="#102f40", width=4)
                    draw.rectangle(rect, outline=LANE[contact["status"]], width=2)
            inside = (contact["status"] == "candidate" and contact["xy_px"]
                      and box[0] <= contact["xy_px"][0] < box[2] and box[1] <= contact["xy_px"][1] < box[3])
            if inside:
                x, y = contact["xy_px"]
                px, py = (x - box[0]) * scale + 24, (y - box[1]) * scale + 84
                draw.polygon([(px, py - 2), (px - 8, py + 12), (px + 8, py + 12)], fill="#67eeff", outline="#102f40")
        elif contact and contact["xy_px"]:
            x, y = contact["xy_px"]
            px, py = (x - box[0]) * scale + 24, (y - box[1]) * scale + 84
            radius = contact["radius_px"] * scale
            circle = (px - radius, py - radius, px + radius, py + radius)
            draw.ellipse(circle, outline="#102f40", width=5)
            draw.ellipse(circle, outline="#67eeff", width=2)
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill="#67eeff", outline="#102f40")
        cx = min(p[0] for pts in paths for p in pts)
        cy = min(p[1] for pts in paths for p in pts)
        tag = str(r["number"])
        tw = draw.textbbox((0, 0), tag, font=tag_font)[2] + 12
        draw.rounded_rectangle((cx - 4, cy - 26, cx - 4 + tw, cy - 2), radius=6, fill=color)
        draw.text((cx + 2, cy - 25), tag, font=tag_font, fill="white")
    x0, y = photo.width + 56, 90
    head = ("번호", "익음도", "지름", "무게", "판단")
    cols = (x0, x0 + 56, x0 + 140, x0 + 225, x0 + 315)
    for c, h in zip(cols, head):
        draw.text((c, y), h, font=body, fill="#52514e")
    if settings.get("suction"):
        draw.text((x0 + 465, y), "흡착점", font=body, fill="#52514e")
    y += 34
    if not results:
        draw.text((x0, y), "검출된 사과 0개", font=body, fill="#52514e")
        y += 32
    for r in results:
        color = COLOR[r["ripeness"]]
        draw.ellipse((cols[0], y + 5, cols[0] + 14, y + 19), fill=color)
        draw.text((cols[0] + 22, y), str(r["number"]), font=body, fill="#0b0b0b")
        draw.text((cols[1], y), KO[r["ripeness"]], font=body, fill="#0b0b0b")
        if r["diameter_mm"] and r.get("diameter_range_mm"):
            dtext = f"{r['diameter_mm']:.0f}±{r['diameter_range_mm']:.0f}"
        else:
            dtext = f"{r['diameter_mm']:.0f} mm" if r["diameter_mm"] else "—"
        draw.text((cols[2], y), dtext, font=body, fill="#0b0b0b")
        weight = f"{r['weight_g']:.0f} g" + ("*" if r["weight_note"] else "") if r["weight_g"] else "—"
        draw.text((cols[3], y), weight, font=body, fill="#0b0b0b")
        judge = r["hold_reason"] or (f"참고·{r['estimate_note'][:2]}" if r.get("estimate_note") else
                                     f"신뢰도 {r['confidence']}" if r.get("confidence") else "사용")
        draw.text((cols[4], y), judge, font=body, fill=HOLD if r["hold_reason"] or r.get("confidence") == "낮음" else "#0b0b0b")
        if "suction" in r:
            if r["suction"].get("approach") == "bottom":
                contact = r["suction"]
                text = {"candidate": "아래 후보", "hold": "보류"}.get(
                    contact["status"], f"막힘({BOTTOM_REASON.get(contact['reason'], '')})")
                draw.text((x0 + 465, y), text, font=body, fill=LANE[contact["status"]] if contact["status"] != "candidate" else "#204751")
            else:
                draw.text((x0 + 465, y), "후보" if r["suction"]["xy_px"] else "보류", font=body, fill="#204751")
        y += 32
        if r.get("truth_ripeness") or r.get("truth_diameter_mm"):
            truth = f"정답 {KO.get(r.get('truth_ripeness'), '라벨 없음')}"
            if r.get("truth_diameter_mm"):
                truth += f" · 실측 {r['truth_diameter_mm']:.1f} mm"
            seen = r.get("ripeness_split_of_apple", "")
            if "train" in seen:
                truth += " · 익음도 학습 사과"
            elif "val" in seen:
                truth += " · 익음도 검증 사과"
            draw.text((cols[1], y - 4), truth, font=small, fill="#52514e")
            y += 26
    y += 18
    if settings["diameter_method"] == "hold":
        dnote = [f"지름: 긴 변 × 깊이 ÷ 초점거리 × {settings['diameter_scale']:.3f}(편향 보정), 채움 비율 < "
                 f"{settings['fill_threshold']:.2f} 이면 보류"]
    else:
        r_mm = settings["shape_range_mm"]
        dnote = [f"지름: 보이는 모양 특징으로 학습한 모델 (사과 단위 교차검증 {settings['shape_cv_mae_mm']:.1f} mm)",
                 f"±: 90% 오차 범위 · 신뢰도 높음 ±{r_mm['높음']:.0f}, 중간 ±{r_mm['중간']:.0f}, 낮음 ±{r_mm['낮음']:.0f} mm",
                 "낮음 = 절반 넘게 가림",
                 f"참고 = 사진 경계에서 잘림 ±{settings['supplement_range_mm']['경계']:.0f}, "
                 f"깊이 부족 ±{settings['supplement_range_mm']['깊이']:.0f} mm 보완 추정"]
    notes = [settings["ripeness_label"], *dnote,
             f"무게: {settings['weight_a']:.4f} × 지름^{settings['weight_b']:.2f} (실험실 후지 60개, 교차검증 오차 "
             f"{settings['weight_cv_mae_g']:.0f} g)",
             f"* 지름이 식을 맞춘 범위({settings['weight_lab_range_mm'][0]:.0f}~{settings['weight_lab_range_mm'][1]:.0f} mm) 밖",
             f"처리 시간 {timing['per_image_s']:.2f} s (모델 로드 제외, {timing['device']})",
             f"입력 마스크: {settings['mask_source']}"]
    if settings.get("suction", {}).get("approach") == "bottom":
        s = settings["suction"]
        notes[:0] = ["하늘색 ▲ = 아래(꽃받침 쪽)에서 받칠 점 · 꼭지 축은 수직으로 가정",
                     f"상자 = 아래 {s['corridor_mm']:g} × {s['corridor_length_mm']:g} mm 통로 (초록 후보 · 빨강 막힘 · 회색 보류)"]
    elif settings.get("suction"):
        notes.insert(0, f"하늘색 점 = 흡착 후보 · 원 = 가정한 컵 지름 {settings['suction']['cup_mm']:g} mm")
    for n in notes:
        draw.text((x0, y), n, font=small, fill="#52514e")
        y += 24
    draw.text((24, canvas.height - 34), "이미지·깊이  Gené-Mola et al., AmodalAppleSize_RGB-D (CC BY 4.0) · 크기 조정, 윤곽·결과 표시",
              font=small, fill="#52514e")
    canvas.save(path, optimize=True)


def load_settings():
    """Diameter, bias-correction and weight settings chosen in 지름추정 and 무게추정."""
    diameter_metrics = json.loads((BASE / "지름추정/results/metrics.json").read_text(encoding="utf-8"))
    chosen_depth = diameter_metrics["depth_choice_on_train_val_amodal_width"]["chosen"]
    if chosen_depth != "depth_eroded_median_m|centre=False":
        raise ValueError(f"Demo implements the eroded-median depth rule, metrics chose {chosen_depth}")
    calibration = json.loads((BASE / "지름추정/results/bias_calibration.json").read_text(encoding="utf-8"))
    if calibration["chosen"] != "scale":
        raise ValueError(f"Demo implements the constant-scale correction, calibration chose {calibration['chosen']}")
    weight_metrics = json.loads((BASE / "무게추정/results/metrics.json").read_text(encoding="utf-8"))
    power = weight_metrics["formula_all_60"]["power"]
    shape_report = json.loads((BASE / "지름추정/results/shape_model.json").read_text(encoding="utf-8"))
    return dict(fill_threshold=diameter_metrics["hold_rule"]["chosen_threshold"], min_depth_valid=0.5,
                diameter_method="shape", shape_range_mm=shape_report["range_mm"], supplement=True,
                supplement_range_mm=shape_report["supplement_range_mm"],
                shape_cv_mae_mm=shape_report["model"]["all"]["mae_mm"],
                diameter_scale=calibration["params_train_val"]["s"],
                weight_a=power["a"], weight_b=power["b"],
                weight_lab_range_mm=weight_metrics["measurement"]["diameter_range_mm"],
                weight_cv_mae_g=weight_metrics["cross_validation"]["power_three_views"]["mae_g"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, nargs="+", help="PNG file name(s), e.g. _MG_2669_18.png")
    parser.add_argument("--data-root", type=Path, default=Path("D:/Apple-harvest-data"))
    parser.add_argument("--detections-dir", type=Path,
                        help="Folder of <image stem>.json detections; default uses the dataset's visible polygons")
    parser.add_argument("--weights", type=Path, default=BASE / "전이학습/weights/resnet18-f37072fd.pth")
    parser.add_argument("--head", type=Path, default=BASE / "전이학습/ripeness/results/head_aug.pt",
                        help="Frozen-feature head, used only with --ripeness-model linear")
    parser.add_argument("--ripeness-model", choices=("color", "finetuned", "linear"), default="color")
    parser.add_argument("--ripeness-policy", choices=("week13", "previous"), default="week13",
                        help="For the color scorer, week13 uses the reported 0.54 lower cutoff")
    parser.add_argument("--diameter-method", choices=("shape", "hold"), default="shape",
                        help="shape: every apple with depth gets a diameter with a range; hold: the earlier hold rule")
    parser.add_argument("--no-supplement", action="store_true", help="Keep the original stricter size policy")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--no-truth", action="store_true", help="Leave out the ground-truth comparison columns")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--suction", action="store_true", help="Add the suction-point estimate")
    parser.add_argument("--approach", choices=("bottom", "front"), default="bottom",
                        help="bottom: cup from below on the calyx side (team method, 흡착점/bottom_approach.py); "
                             "front: the earlier camera-facing point model")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    ripeness = Ripeness(args.ripeness_model, args.device, args.weights, args.head, args.ripeness_policy)
    settings = dict(load_settings(), supplement=not args.no_supplement, ripeness_model=args.ripeness_model, diameter_method=args.diameter_method, ripeness_label=ripeness.label,
                    ripeness_ripe_threshold=ripeness.t_ripe, ripeness_unripe_threshold=ripeness.t_unripe,
                    mask_source="검출 JSON" if args.detections_dir else "데이터셋의 보이는 사과 윤곽(검출기 대신)")

    ranker = None
    if args.suction and args.approach == "front":
        from 흡착점.suction import load_ranker
        ranker = load_ranker()
        settings["suction"] = dict(approach="front", cup_mm=ranker["cup_mm"], target="geometric_proxy")
    elif args.suction:
        from 흡착점.bottom_approach import DEFAULT as BOTTOM
        settings["suction"] = dict(approach="bottom", corridor_mm=BOTTOM.corridor_mm,
                                   corridor_length_mm=BOTTOM.corridor_length_mm, target="calyx_side_geometry")
    summary = []
    with ZipFile(args.data_root / "02-annotated_data_fuji.zip") as archive:
        focal_table = measure.table(archive, "focal_length.txt")
        for name in args.image:
            summary.append(run_one(args, archive, focal_table, name, ripeness, settings, ranker))
    times = [s["per_image_s"] for s in summary]
    report = dict(images=summary, mean_s=float(np.mean(times)), apples=int(sum(s["apples"] for s in summary)),
                  device=args.device, note="Model loading and file reading excluded; RGB+depth already in memory")
    (args.out / "처리시간.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


def run_one(args, archive, focal_table, name, ripeness, settings, ranker=None):
    focal = focal_table[name]
    depth = np.load(io.BytesIO(archive.read(f"{ZIP_ROOT}/depth_maps/{Path(name).stem}.npy")))
    with Image.open(find_image(args.data_root, name)) as source:
        rgb = source.convert("RGB")
    if rgb.size[::-1] != depth.shape:
        raise ValueError("RGB and depth sizes differ")
    if args.detections_dir:
        detections = load_detections(args.detections_dir, name, rgb.size)
    else:
        detections = dataset_detections(archive, name)
    include_truth = not args.no_truth and not args.detections_dir
    if include_truth:
        diameters, labels = truth_tables(archive, name)

    start = time.perf_counter()
    logits = ripeness.region_scores([region_of(rgb, visible_geometry(det)) for det in detections])
    results = []
    regions = [rasterize_geometry(visible_geometry(det), depth.shape) for det in detections]
    photo_rgb = np.asarray(rgb)
    valid = np.ones(depth.shape, bool)
    if tuple(depth.shape) == PADDED_SHAPE:
        valid[:] = False
        valid[INNER_MIN:INNER_MAX + 1, INNER_MIN:INNER_MAX + 1] = True
    for index, (det, logit) in enumerate(zip(detections, logits)):
        mask, (left, top) = regions[index]
        window = depth[top:top + mask.shape[0], left:left + mask.shape[1]]
        size = measure_region(mask, left, top, window, depth.shape, focal, settings)
        if ranker is not None:
            from 흡착점.suction import pick
            size["suction"] = pick(ranker, mask, window, focal, left, top)
            size["suction"]["approach"] = "front"
        elif settings.get("suction"):
            from 흡착점.bottom_approach import plan
            others = [(xy, m) for j, (m, xy) in enumerate(regions) if j != index]
            size["suction"] = dict(plan(((left, top), mask), others, depth.shape, depth, focal,
                                        size["diameter_mm"], valid, rgb=photo_rgb), approach="bottom")
            size["suction"].pop("settings")
            contact = size["suction"]
            contact["candidate_xy_px"] = contact["xy_px"] if contact["status"] == "candidate" else None
        weight, weight_note, weight_range = None, "", None
        if size["diameter_mm"]:
            weight = settings["weight_a"] * size["diameter_mm"] ** settings["weight_b"]
            if size.get("diameter_range_mm"):
                d, r = size["diameter_mm"], size["diameter_range_mm"]
                weight_range = [settings["weight_a"] * max(d - r, 1) ** settings["weight_b"], settings["weight_a"] * (d + r) ** settings["weight_b"]]
            low, high = settings["weight_lab_range_mm"]
            if not low <= size["diameter_mm"] <= high:
                weight_note = "식 범위 밖"
        if settings.get("suction"):
            from 흡착점.suction_force import required as suction_force
            size["suction"]["estimated_weight_force_n"] = None if weight is None else weight * 0.00980665
            size["suction"]["suction_force"] = suction_force(weight)
        results.append(dict(id=str(det["id"]), score=det.get("score"), outlines=outline_paths(visible_geometry(det)),
                            ripeness=ripeness.decide(logit),
                            ripeness_logit=logit, **size, weight_g=weight, weight_range_g=weight_range, weight_note=weight_note))
    if args.device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    results.sort(key=lambda r: (min(p[1] for path in r["outlines"] for p in path), min(p[0] for path in r["outlines"] for p in path)))
    for i, r in enumerate(results, 1):
        r["number"] = i
        if include_truth:
            r["truth_ripeness"] = labels.get(r["id"])
            r["truth_diameter_mm"] = diameters.get(r["id"])
            r["ripeness_split_of_apple"] = ",".join(sorted(ripeness.splits.get(r["id"], ())))
    timing = dict(per_image_s=elapsed, apples=len(results), device=args.device)

    stem = Path(name).stem
    draw_screen(rgb, results, settings, timing, args.out / f"{stem}_결과화면.png")
    draw_input(rgb, name, args.out / f"{stem}_입력화면.png")
    payload = dict(image=name, focal_px=focal, settings=settings, timing=timing,
                   apples=[{k: v for k, v in r.items() if k != "outlines"} for r in results])
    (args.out / f"{stem}_결과.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.detections_dir:
        hand_off = dict(image=name, instances=[dict(id=r["id"], score=None, polygon=r["outlines"][0]) for r in results])
        (args.out / f"{stem}_검출입력예시.json").write_text(json.dumps(hand_off), encoding="utf-8")
    return dict(image=name, **timing)


if __name__ == "__main__":
    main()
