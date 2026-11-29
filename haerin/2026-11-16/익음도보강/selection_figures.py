"""Figures for select_model.py: candidate comparison and cases of the chosen model with their place in the photo."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import locate
from train_compare import three_way_thresholds  # noqa: F401  (documents where the thresholds come from)

HERE = Path(__file__).resolve().parent
FONT, BOLD = "C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf"
KO = {"ripe": "익음", "unripe": "미숙", "hold": "보류"}
COLOR = {"ripe": "#e34948", "unripe": "#0ca30c", "hold": "#8a8984"}
LABEL = {"red_share": "빨간 비율\n(학습 없음)", "color_logistic": "색 특징\n로지스틱", "color_boosting": "색 특징\n부스팅",
         "earlier_aug": "기존\nResNet", "expanded_probe_aug": "데이터\n확장", "finetune_seed1": "미세조정"}


def chart(rep):
    for f in (FONT, BOLD):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "figure.facecolor": "#fcfcfb",
                         "axes.facecolor": "#fcfcfb", "font.size": 11})
    names = list(LABEL)
    panels = [("검증 AP (모델 선택에 사용)", [rep["validation_ap"][n] for n in names]),
              ("평가 AP · 가림 없음", [rep["test"][n]["ap"]["0"] for n in names]),
              ("평가 AP · 합성 잎 50%", [rep["test"][n]["ap"]["50"] for n in names]),
              ("평가 AP · 학습·검증에 없던 프레임", [rep["test"][n]["unseen_frames"]["ap"] for n in names])]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), sharey=True)
    for ax, (title, vals) in zip(axes, panels):
        colors = ["#eb6834" if n == rep["chosen"] else "#a9a8a2" for n in names]
        bars = ax.bar(range(len(names)), vals, color=colors)
        ax.bar_label(bars, fmt="%.2f", fontsize=9)
        ax.set_xticks(range(len(names)), [LABEL[n] for n in names], fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(0, 1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    v = rep["validation_ap"]
    fig.suptitle(f"익음도 기준 모델 다시 고르기 · 검증 AP로 선택: {LABEL[rep['chosen']].replace(chr(10), ' ')}", x=0.01, ha="left",
                 fontsize=14, fontweight="bold")
    fig.text(0.01, 0.885, "주황 = 선택한 모델. 기존 ResNet의 검증 AP는 그 모델이 학습한 사과가 섞여 있어 유리하게 나온다. "
             "평가 3,023영역(익음 460), 사과 115개.", fontsize=9.5, color="#52514e")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(HERE / "figures/모델_다시고르기.png", dpi=150)


def cases(rep):
    name = rep["chosen"]
    rows = [r for r in csv.DictReader((HERE / "results/model_selection_scores.csv").open(encoding="utf-8-sig")) if r["cover_percent"] == "0"]
    hi, lo = rep["thresholds"][name]
    strict = json.loads((HERE / "results/error_types.json").read_text(encoding="utf-8"))["strict_ripe_threshold"]
    hi = strict.get(name, hi)  # stricter ripe threshold, also set on validation (error_types.py)
    decide = lambda s: "ripe" if s >= hi else "unripe" if s < lo else "hold"
    key = lambda r: hashlib.sha256(f"20261123|{r['filename']}|{r['region_index']}".encode()).digest()
    rows.sort(key=key)
    kinds = [("미숙을 익음으로 (오탐)", "unripe", "ripe"), ("익음을 미숙으로 (놓침)", "ripe", "unripe"),
             ("미숙을 미숙으로 (정답)", "unripe", "unripe"), ("익음을 익음으로 (정답)", "ripe", "ripe"), ("보류", None, "hold")]
    picks, used = [], set()
    for title, truth, pred in kinds:
        for r in rows:
            photo, box, _ = locate.region(r["filename"], r["region_index"])
            if r["apple_id"] in used or max(box[2] - box[0], box[3] - box[1]) < 90:
                continue
            if (truth is None or r["label"] == truth) and decide(float(r[name])) == pred:
                picks.append((title, r)); used.add(r["apple_id"]); break
    tile = 210
    title_f, body_f, small_f = (ImageFont.truetype(FONT, s) for s in (26, 17, 14))
    share = {}
    for r in rows:
        share.setdefault(r["apple_id"], []).append(r["label"] == "ripe")
    sheet = Image.new("RGB", (30 + len(picks) * (tile + 24), 640), "#fcfcfb")
    d = ImageDraw.Draw(sheet)
    d.text((20, 14), f"선택한 익음도 모델의 판정 사례 · {LABEL[name].replace(chr(10), ' ')}", font=title_f, fill="#0b0b0b")
    d.text((20, 52), f"익음 ≥ {hi:.3g}, 미숙 < {lo:.3g}, 사이는 보류 (문턱은 검증 자료로 정함) · 평가 분할 · 유형마다 고정 해시 순서로 1건",
           font=small_f, fill="#52514e")
    for i, (title, r) in enumerate(picks):
        x = 20 + i * (tile + 24)
        photo, box, pts = locate.region(r["filename"], r["region_index"])
        pred = decide(float(r[name]))
        zoom = photo.crop((box[0] - 6, box[1] - 6, box[2] + 6, box[3] + 6))
        ImageDraw.Draw(zoom).line([(px - box[0] + 6, py - box[1] + 6) for px, py in pts + pts[:1]], fill="#00c8ff", width=2)
        zoom.thumbnail((tile, tile))
        framed = Image.new("RGB", (tile + 6, tile + 6), COLOR[pred])
        framed.paste(zoom, (3 + (tile - zoom.width) // 2, 3 + (tile - zoom.height) // 2))
        d.text((x, 86), title, font=body_f, fill="#0b0b0b")
        sheet.paste(framed, (x, 114))
        sheet.paste(locate.locator(photo, box, 120), (x, 338))
        s = share[r["apple_id"]]
        lines = [f"라벨 {KO[r['label']]} · 예측 {KO[pred]}", f"점수 {float(r[name]):.3g}",
                 f"이 사과 사진 {len(s)}장 중 익음 {sum(s)}장", f"{r['filename'].replace('.png', '')} · 사과 {r['apple_id']}"]
        for j, t in enumerate(lines):
            d.text((x, 464 + 22 * j), t, font=small_f, fill="#0b0b0b" if j < 2 else "#52514e")
    d.text((20, 566), "테두리 색 = 예측(빨강 익음, 초록 미숙, 회색 보류), 하늘색 선 = 보이는 윤곽, 작은 사진 = 원본 속 위치",
           font=small_f, fill="#52514e")
    d.text((20, 610), "이미지 Gené-Mola et al., AmodalAppleSize_RGB-D (CC BY 4.0) · 라벨 Zhu et al., Fuji-Ripeness-Size · 잘라서 확대",
           font=small_f, fill="#52514e")
    sheet.save(HERE / "figures/선택모델_사례.png", optimize=True)
    return [(t, r["filename"], r["apple_id"]) for t, r in picks]


def main():
    rep = json.loads((HERE / "results/model_selection.json").read_text(encoding="utf-8"))
    chart(rep)
    print(cases(rep))


if __name__ == "__main__":
    main()
