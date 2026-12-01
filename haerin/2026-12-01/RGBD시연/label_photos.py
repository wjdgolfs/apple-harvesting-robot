"""RGB-D photo demo, stage 2 (analysis venv): ripeness, diameter and weight per detected apple, next to the
calliper diameter of the same apple, as one frame per photo and one video.

Reads the detections of detect_photos.py and runs the integrated demo's own steps on them
(2026-11-28/통합데모_개선본/demo.py: colour ripeness model with ripe >= strict threshold and unripe < 0.54, shape-model
diameter from depth, weight = a x diameter^b of 무게추정). Detections are matched to the dataset's visible-apple
polygons (IoU >= 0.5, one to one, compare_detections.match). The calliper diameter is shown for matched apples; only
held-out apples (provenance.json) enter the error numbers. These orchard apples have no measured weight, so the
weight is compared with the same formula applied to the calliper diameter: that shows how the diameter error carries
into grams, not a weighing.

    python label_photos.py --detections 검출_v4s
Output (--out, default 결과_<detections folder>): 프레임/NNNN.png, RGB-D_시연.mp4, 사과별_결과.csv, 요약.json
"""

import argparse
import csv
import io
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("APPLE_VISION_ROOT", HERE.parents[2]))
sys.path.insert(0, str(REPO / "haerin/2026-11-28/통합데모_개선본"))
import demo  # noqa: E402
from compare_detections import match, rasterize  # noqa: E402

KO = {"ripe": "익음", "unripe": "미숙", "hold": "보류"}
INK, PAPER, MUTED = (17, 32, 24), (252, 252, 250), (90, 98, 94)
COLOUR = {"ripe": (227, 73, 72), "unripe": (12, 163, 12), "hold": (138, 137, 132)}
W, H, PHOTO = 1600, 1000, 940
FONTS = ("C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
BOLD = ("C:/Windows/Fonts/malgunbd.ttf", "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf")


def font(size, bold=False):
    for path in (BOLD if bold else FONTS) + FONTS:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def all_polygons(archive):
    """demo.dataset_detections for every photo at once."""
    out = {}
    for split in ("test", "val", "train"):
        for row in json.loads(archive.read(f"{demo.ZIP_ROOT}/gt_json/{split}/via_region_data_modal.json")).values():
            out.setdefault(row["filename"], [dict(id=str(r["region_attributes"]["apple_ID"]),
                                                  polygon=[list(p) for p in zip(r["shape_attributes"]["all_points_x"],
                                                                                r["shape_attributes"]["all_points_y"])])
                                             for r in row["regions"].values()])
    return out


def linked_labels():
    with (demo.BASE / "integration/results/linked_instances.csv").open(encoding="utf-8-sig", newline="") as stream:
        return {(r["filename"], r["apple_id"]): r["label"] for r in csv.DictReader(stream)}


def weight_of(d, settings):
    return settings["weight_a"] * d ** settings["weight_b"] if d else None


def analyse(name, archive, focal, polygons, calipers, labels, held, ripeness, settings, det_dir, data_root, iou):
    depth = np.load(io.BytesIO(archive.read(f"{demo.ZIP_ROOT}/depth_maps/{Path(name).stem}.npy")))
    with Image.open(demo.find_image(data_root, name)) as source:
        rgb = source.convert("RGB")
    if rgb.size[::-1] != depth.shape:
        raise ValueError(f"{name}: RGB and depth sizes differ")
    det = demo.load_detections(det_dir, name, rgb.size)
    gt = polygons.get(name, [])
    det_masks = [rasterize(demo.visible_geometry(d), depth.shape) for d in det]
    gt_masks = [rasterize(g["polygon"], depth.shape) for g in gt]
    pairs = {j: (i, v) for i, j, v in match(gt_masks, det_masks, iou)}
    scores = ripeness.region_scores([demo.region_of(rgb, demo.visible_geometry(d)) for d in det])
    rows = []
    for j, (d, score) in enumerate(zip(det, scores)):
        size = demo.diameter_of(demo.visible_geometry(d), depth, focal, settings)
        gt_id = gt[pairs[j][0]]["id"] if j in pairs else None
        calliper = calipers.get(gt_id) if gt_id else None
        diameter = size["diameter_mm"]
        is_held = gt_id in held
        ys, xs = np.nonzero(det_masks[j])
        rows.append(dict(
            photo=name, det_id=str(d["id"]), top=int(ys.min()) if ys.size else 0, left=int(xs.min()) if xs.size else 0,
            ripeness=ripeness.decide(score), score=float(score), diameter_mm=diameter,
            diameter_range_mm=size.get("diameter_range_mm"), confidence=size.get("confidence", ""),
            hold_reason=size.get("hold_reason", ""), estimate_note=size.get("estimate_note", ""),
            weight_g=weight_of(diameter, settings), gt_id=gt_id, iou=pairs[j][1] if j in pairs else None,
            held_out=is_held, calliper_mm=calliper,
            error_mm=(diameter - calliper) if (is_held and diameter and calliper) else None,
            weight_from_calliper_g=weight_of(calliper, settings) if calliper else None,
            truth_ripeness=labels.get((name, gt_id)) if gt_id else None,
            ripeness_split_of_apple=",".join(sorted(ripeness.splits.get(gt_id, ()))) if gt_id else ""))
    rows.sort(key=lambda r: (r["top"], r["left"]))
    for n, r in enumerate(rows, 1):
        r["number"] = n
    masks = {str(d["id"]): m for d, m in zip(det, det_masks)}
    return rgb, rows, masks, len(gt)


def frame(rgb, rows, masks, name, index, total, running):
    arr = np.asarray(rgb)
    box = Image.eval(rgb, lambda v: 255 if v > 0 else 0).convert("L").getbbox() or (0, 0, *rgb.size)
    x0, y0, x1, y1 = box
    scale = PHOTO / max(x1 - x0, y1 - y0)
    tw, th = round((x1 - x0) * scale), round((y1 - y0) * scale)
    ox, oy = 30, 30 + (PHOTO - th) // 2
    photo = cv2.resize(arr[y0:y1, x0:x1], (tw, th), interpolation=cv2.INTER_AREA)
    canvas = np.full((H, W, 3), PAPER, np.uint8)
    canvas[oy:oy + th, ox:ox + tw] = photo
    tags = []
    for r in rows:
        m = masks[r["det_id"]].astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cs = [np.rint((c.reshape(-1, 2) - [x0, y0]) * scale + [ox, oy]).astype(np.int32) for c in cs]
        cv2.polylines(canvas, cs, True, INK, 5, cv2.LINE_AA)
        cv2.polylines(canvas, cs, True, COLOUR[r["ripeness"]], 3, cv2.LINE_AA)
        if cs:
            p = np.concatenate(cs)
            tags.append((r, int(p[:, 0].min()), int(p[:, 1].min())))
    im = Image.fromarray(canvas)
    d = ImageDraw.Draw(im)
    tag = font(17, True)
    for r, x, y in tags:
        t = str(r["number"])
        w = d.textlength(t, font=tag) + 12
        x, y = max(ox, min(x, ox + tw - w)), max(oy, y - 24)
        d.rounded_rectangle((x, y, x + w, y + 24), radius=6, fill=INK, outline=COLOUR[r["ripeness"]], width=2)
        d.text((x + w / 2, y + 12), t, font=tag, fill=(255, 255, 255), anchor="mm")

    px = 30 + PHOTO + 30
    d.text((px, 30), "RGB-D 사진 · 익음도 · 지름 · 예상 무게", font=font(26, True), fill=INK)
    d.text((px, 70), f"{name}   ({index}/{total})", font=font(17), fill=MUTED)
    head, body, small = font(16, True), font(17), font(14)
    cols = (px, px + 44, px + 104, px + 214, px + 300)
    for c, t in zip(cols, ("번호", "익음도", "지름", "무게", "캘리퍼 실측 (오차)")):
        d.text((c, 112), t, font=head, fill=MUTED)
    y = 140
    shown = rows[:20]
    for r in shown:
        dia = f"{r['diameter_mm']:.0f} mm" if r["diameter_mm"] else "보류"
        wt = f"{r['weight_g']:.0f} g" if r["weight_g"] else "–"
        if r["calliper_mm"] and r["held_out"] and r["error_mm"] is not None:
            truth = f"{r['calliper_mm']:.0f} mm ({r['error_mm']:+.0f})"
        elif r["calliper_mm"] and r["held_out"]:
            truth = f"{r['calliper_mm']:.0f} mm (지름 보류)"
        elif r["gt_id"]:
            truth = "비교 제외 (학습 사과)"
        else:
            truth = "주석 없음"
        d.text((cols[0], y), str(r["number"]), font=body, fill=INK)
        d.text((cols[1], y), KO[r["ripeness"]], font=body, fill=COLOUR[r["ripeness"]])
        d.text((cols[2], y), dia, font=body, fill=INK)
        d.text((cols[3], y), wt, font=body, fill=INK)
        d.text((cols[4], y), truth, font=body, fill=INK if r["held_out"] else MUTED)
        y += 30
    if len(rows) > len(shown):
        d.text((px, y), f"외 {len(rows) - len(shown)}개", font=body, fill=MUTED)
    n, mae = running
    d.rounded_rectangle((px, H - 205, W - 30, H - 120), radius=10, fill=(238, 244, 240))
    d.text((px + 16, H - 192), "지금까지 실측과 비교한 사과 (학습에서 뺀 사과만)", font=small, fill=MUTED)
    d.text((px + 16, H - 165), f"{n}회 관측 · 지름 평균 오차 {mae:.1f} mm" if n else "아직 없음", font=font(22, True), fill=INK)
    d.text((px, H - 100), "지름: 깊이(SfM-MVS 재구성)와 윤곽 모양으로 추정\n무게 = 0.0037 × 지름^2.52 (실험실 후지 60개)\n"
                          "실측: 캘리퍼 지름. 과수원 사과의 실측 무게는 없음", font=small, fill=MUTED)
    d.text((30, H - 26), "AmodalAppleSize_RGB-D · Gené-Mola 외 · CC BY 4.0", font=small, fill=MUTED)
    return im


def summarise(rows, photos, annotated, provenance):
    held_rows = [r for r in rows if r["held_out"]]
    compared = [r for r in held_rows if r["error_mm"] is not None]
    per_apple = defaultdict(list)
    for r in compared:
        per_apple[r["gt_id"]].append(abs(r["error_mm"]))
    by_conf = defaultdict(list)
    for r in compared:
        by_conf[r["confidence"] or "없음"].append(abs(r["error_mm"]))
    ripe_check = [r for r in held_rows if r["truth_ripeness"]]
    agree = sum((r["ripeness"] == "ripe") == (r["truth_ripeness"] == "ripe") for r in ripe_check if r["ripeness"] != "hold")
    decided = sum(r["ripeness"] != "hold" for r in ripe_check)
    grams = [abs(r["weight_g"] - r["weight_from_calliper_g"]) for r in compared if r["weight_g"] and r["weight_from_calliper_g"]]
    return dict(
        photos=len(photos), detections=len(rows), annotated_apples_in_photos=annotated,
        matched_to_annotation=sum(r["gt_id"] is not None for r in rows),
        held_out_apples=len(provenance["held_out_apples"]), held_out_views_detected=len(held_rows),
        held_out_apples_detected=len({r["gt_id"] for r in held_rows}),
        diameter_vs_calliper=dict(
            views=len(compared), apples=len(per_apple),
            mae_mm=float(np.mean([abs(r["error_mm"]) for r in compared])) if compared else None,
            bias_mm=float(np.mean([r["error_mm"] for r in compared])) if compared else None,
            apple_level_mae_mm=float(np.mean([np.mean(v) for v in per_apple.values()])) if per_apple else None,
            by_confidence={k: dict(views=len(v), mae_mm=float(np.mean(v))) for k, v in sorted(by_conf.items())},
            held_views_without_diameter=sum(r["error_mm"] is None and r["calliper_mm"] is not None for r in held_rows)),
        weight_from_diameter_vs_formula_on_calliper=dict(
            views=len(grams), mean_abs_g=float(np.mean(grams)) if grams else None,
            note="Same formula on both sides: how the diameter error carries into grams. Not a weighing."),
        ripeness_vs_photo_label=dict(
            held_views_with_label=len(ripe_check), decided=decided, hold=len(ripe_check) - decided,
            agree_among_decided=agree,
            note="Labels are per photo region (Fuji-Ripeness-Size). Apples whose ripeness split includes 'train' were "
                 "seen by the colour model; see ripeness_split_of_apple in the CSV."),
        settings_note="demo.py defaults: colour boosting ripeness, unripe < 0.54 (week13), shape-model diameter with supplement")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detections", type=Path, default=HERE / "검출_v4s", help="folder written by detect_photos.py")
    parser.add_argument("--data-root", type=Path, default=Path("D:/Apple-harvest-data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--seconds", type=float, default=2.0, help="time each photo stays on screen")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    out = args.out or HERE / f"결과_{args.detections.name.replace('검출_', '')}"
    provenance = json.loads((args.detections / "provenance.json").read_text(encoding="utf-8"))
    photos, held = provenance["photos"], set(map(str, provenance["held_out_apples"]))
    settings = demo.load_settings()
    ripeness = demo.Ripeness("color", args.device, demo.BASE / "전이학습/weights/resnet18-f37072fd.pth",
                             demo.BASE / "전이학습/ripeness/results/head_aug.pt", "week13")
    labels = linked_labels()
    frames_dir = out / "프레임"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    rows, annotated, errors = [], 0, []
    with ZipFile(args.data_root / "02-annotated_data_fuji.zip") as archive:
        focal_table = demo.measure.table(archive, "focal_length.txt")
        calipers = demo.measure.table(archive, "GT_diameter.txt")
        polygons = all_polygons(archive)
        for k, name in enumerate(photos, 1):
            rgb, photo_rows, masks, n_gt = analyse(name, archive, focal_table[name], polygons, calipers, labels, held,
                                                   ripeness, settings, args.detections, args.data_root, args.iou)
            rows += photo_rows
            annotated += n_gt
            errors += [abs(r["error_mm"]) for r in photo_rows if r["error_mm"] is not None]
            running = (len(errors), float(np.mean(errors)) if errors else 0.0)
            frame(rgb, photo_rows, masks, name, k, len(photos), running).save(frames_dir / f"{k:04d}.png")
            print(f"{k}/{len(photos)} {name}: {len(photo_rows)} apples, running MAE "
                  f"{running[1]:.2f} mm over {running[0]}", flush=True)
    fields =["photo", "number", "det_id", "ripeness", "score", "diameter_mm", "diameter_range_mm", "confidence",
              "hold_reason", "estimate_note", "weight_g", "gt_id", "iou", "held_out", "calliper_mm", "error_mm",
              "weight_from_calliper_g", "truth_ripeness", "ripeness_split_of_apple"]
    with (out / "사과별_결과.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(dict(r, ripeness=KO[r["ripeness"]]) for r in rows)
    summary = summarise(rows, photos, annotated, provenance)
    summary["detections_folder"] = args.detections.name
    summary["detector"] = provenance.get("weights")
    ffmpeg = shutil.which(args.ffmpeg) or (args.ffmpeg if Path(args.ffmpeg).is_file() else None)
    if ffmpeg:
        rate = Fraction(1 / args.seconds).limit_denominator(100)
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-framerate", f"{rate.numerator}/{rate.denominator}",
                        "-i", str(frames_dir / "%04d.png"), "-r", "30", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                        str(out / "RGB-D_시연.mp4")], check=True)
        summary["video"] = "RGB-D_시연.mp4"
    else:
        print("ffmpeg not found: frames saved, video skipped", flush=True)
    (out / "요약.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
