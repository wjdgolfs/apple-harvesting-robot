"""Compare five detectors on three orchard clips: per-frame counts, track stability, same-frame pictures.

No ground truth exists for these clips, so nothing here is an accuracy. Inputs: 모델비교/<clip>_<model>.{mp4,csv,json}
written by track_apples.py (README.md). Outputs: 영상_모델비교_요약.json here; the count-over-time chart, one
same-frame sheet and one zoomed sheet per clip in the folder given as the first argument (default outside Git).
"""
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
DATA = Path(os.environ.get("APPLE_DATA_ROOT", "D:/Apple-harvest-data"))
D = DATA / "13주차_실험/움직이는사과"  # internet clips, source and licence not recorded: kept outside Git
FIGS = DATA / "13주차_실험/영상확인"  # pictures and videos that show video frames: kept outside Git
RUN = D / "모델비교"  # track_apples.py output of every clip and model
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else FIGS
OUT.mkdir(parents=True, exist_ok=True)

CLIPS = [("나뭇가지", "나뭇가지_사과.mp4", "나뭇가지 사이 사과 (가까이)"),
         ("붉은사과", "붉은사과_과수원.mp4", "붉은 사과 과수원 (세로 영상)"),
         ("드론", "과수원_드론_A_6초부터.mp4", "드론 과수원 (멀리)")]
MODELS = [("v3", "v3 (최종)", "#2a78d6"), ("v1", "v1", "#eb6834"), ("v2", "v2", "#1baf7a"),
          ("best", "best.pt 원본", "#eda100"), ("coco", "COCO x-seg", "#e87ba4")]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"


def load(clip, model):
    base = RUN / f"{clip}_{model}"
    summary = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(base.with_suffix(".csv"), encoding="utf-8-sig")))
    return summary, rows


report = {}
series = {}
for clip, _, _ in CLIPS:
    for model, _, _ in MODELS:
        s, rows = load(clip, model)
        fps, n = s["fps"], s["frames"]
        counts = np.zeros(n, int)
        length = defaultdict(int)
        for r in rows:
            counts[int(r["source_frame_0based"]) - s["source_start_frame"]] += 1
            length[int(r["track_id"])] += 1
        one_second = [k for k, v in length.items() if v >= fps]
        dets = len(rows)
        report[f"{clip}_{model}"] = dict(
            frames=n, median_per_frame=float(np.median(counts)), mean_per_frame=round(float(counts.mean()), 2),
            frames_without_detection=int((counts == 0).sum()),
            mean_abs_change_per_frame=round(float(np.abs(np.diff(counts)).mean()), 2),
            track_ids=len(length), tracks_lasting_1s=len(one_second),
            share_of_detections_in_1s_tracks=round(sum(length[k] for k in one_second) / max(dets, 1), 3),
            longest_track_frames=max(length.values(), default=0), median_red_per_frame=s["median_red_per_frame"])
        series[(clip, model)] = (np.arange(n) / fps, counts)
(HERE / "영상_모델비교_요약.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
for k, v in report.items():
    print(k, v)

# --- count over time, one panel per clip -------------------------------------------------------------------
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11})
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=150)
fig.subplots_adjust(top=0.78, bottom=0.2, left=0.05, right=0.9, wspace=0.42)
fig.text(0.05, 0.95, "프레임마다 찾은 사과 수 (0.3초 이동 중앙값)", fontsize=16, fontweight="bold", color=INK)
fig.text(0.05, 0.895, "정답이 없는 인터넷 과수원 영상입니다. 많이 찾는다고 정확한 것은 아니며, 같은 프레임 그림으로 함께 봐야 합니다.",
         fontsize=11, color=INK2)
for ax, (clip, _, title) in zip(axes, CLIPS):
    ends = []
    for model, label, color in MODELS:
        t, c = series[(clip, model)]
        k = 9
        smooth = np.array([np.median(c[max(0, i - k // 2): i + k // 2 + 1]) for i in range(len(c))])
        ax.plot(t, smooth, color=color, lw=2, solid_capstyle="round", solid_joinstyle="round")
        ends.append((smooth[-1], label, color, t[-1]))
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=10)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("영상 시간 (초)")
    top = max(e[0] for e in ends)
    ax.set_ylim(0, max(top, max(series[(clip, m)][1].max() for m, _, _ in MODELS) * 0.9) * 1.12 + 1)
    # end labels with simple de-collision
    placed = []
    span = ax.get_ylim()[1]
    for y, label, color, x in sorted(ends, key=lambda e: e[0]):
        yy = y
        for p in placed:
            if abs(yy - p) < span * 0.07:
                yy = p + span * 0.07
        placed.append(yy)
        ax.plot([x], [y], "o", ms=6, color=color, mec=SURFACE, mew=1.5, clip_on=False)
        ax.annotate(label, (x, y), xytext=(x + (x * 0.04), yy), fontsize=9.5, color=INK, va="center",
                    annotation_clip=False, arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8) if yy != y else None)
axes[0].set_ylabel("찾은 사과 수")
handles = [plt.Line2D([], [], color=c, lw=2.5) for _, _, c in MODELS]
fig.legend(handles, [l for _, l, _ in MODELS], loc="upper right", ncol=5, frameon=False, bbox_to_anchor=(0.9, 0.99), fontsize=10.5)
fig.text(0.05, 0.03, "모든 모델 입력 640, 신뢰도 0.25, 같은 추적 규칙(track_apples.py) · 영상 출처·라이선스 기록 없음, 공유 금지",
         fontsize=9.5, color="#8a8984")
fig.savefig(OUT / "영상_프레임별_검출수.png")
plt.close(fig)

# --- same frame from every model --------------------------------------------------------------------------
font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 24)
small = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 19)


def grab(path, i, size=None):
    cap = cv2.VideoCapture(str(path)); cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read(); cap.release()
    if size is not None:
        f = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))


for clip, source, title in CLIPS:
    n = report[f"{clip}_v3"]["frames"]
    i = n // 2
    first = grab(RUN / f"{clip}_v3.mp4", i)
    size = first.size
    panels = [("원본 프레임", "", grab(D / source, i, size))]
    for model, label, _ in MODELS:
        r = report[f"{clip}_{model}"]
        panels.append((label, f"프레임당 중앙값 {r['median_per_frame']:.0f}개 · 1초 이상 추적 {r['tracks_lasting_1s']}개",
                       grab(RUN / f"{clip}_{model}.mp4", i)))
    portrait = size[1] > size[0]
    cols = 6 if portrait else 3
    scale = (330 / size[0]) if portrait else (620 / size[0])
    tw, th = int(size[0] * scale), int(size[1] * scale)
    rows_n = int(np.ceil(len(panels) / cols))
    gap, top, cap_h = 18, 70, 52 if not portrait else 74
    W = gap + cols * (tw + gap)
    H = top + rows_n * (th + cap_h + gap) + 30
    canvas = Image.new("RGB", (W, H), (250, 249, 245)); d = ImageDraw.Draw(canvas)
    d.text((gap, 18), f"{title} · {i}번째 프레임 ({i / report[f'{clip}_v3']['frames'] * 100:.0f}% 지점)에서 모델별 윤곽", font=font, fill=(20, 20, 20))
    bold19 = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 19)
    note_font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 15 if portrait else 16)
    for j, (name, note, im) in enumerate(panels):
        r_, c_ = divmod(j, cols)
        x, y = gap + c_ * (tw + gap), top + r_ * (th + cap_h + gap)
        canvas.paste(im.resize((tw, th), Image.LANCZOS), (x, y))
        d.text((x, y + th + 6), name, font=bold19, fill=(30, 30, 30))
        if note:
            d.multiline_text((x, y + th + 30), note.replace(" · ", "\n") if portrait else note, font=note_font,
                             fill=(90, 90, 90), spacing=2)
    d.text((gap, H - 26), "인터넷 과수원 영상(출처·라이선스 기록 없음, 공유 금지) · 입력 640 · 신뢰도 0.25 · 선 안의 짧은 선은 최근 15프레임 이동 자취",
           font=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 15), fill=(120, 120, 120))
    canvas.save(OUT / f"영상_같은프레임_{clip}.png")
    print("saved", clip, canvas.size)

# --- zoomed crops of the same frame, to judge by eye whether outlines are apples ---------------------------
ZOOM_CASES = [("드론", "과수원_드론_A_6초부터.mp4", 180, (860, 60, 1280, 300), 2, "드론 과수원 오른쪽 위 확대"),
              ("붉은사과", "붉은사과_과수원.mp4", 120, (0, 0, 360, 270), 2.4, "붉은 사과 과수원 위쪽 확대"),
              ("나뭇가지", "나뭇가지_사과.mp4", 169, (820, 120, 1280, 420), 1.8, "나뭇가지 영상 오른쪽 확대")]
ZOOM_MODELS = [("v3", "v3 (최종)"), ("v2", "v2"), ("v1", "v1"), ("best", "best.pt 원본"), ("coco", "COCO x-seg")]

for clip, source, i, box, zoom, title in ZOOM_CASES:
    ref = grab(RUN / f"{clip}_v3.mp4", i)
    panels = [("원본 프레임", grab(D / source, i, ref.size))] + [(label, grab(RUN / f"{clip}_{m}.mp4", i)) for m, label in ZOOM_MODELS]
    x0, y0, x1, y1 = box
    tw, th = int((x1 - x0) * zoom), int((y1 - y0) * zoom)
    cols, gap, top, cap_h = 3, 16, 66, 34
    W = gap + cols * (tw + gap); H = top + 2 * (th + cap_h + gap) + 26
    canvas = Image.new("RGB", (W, H), (250, 249, 245)); d = ImageDraw.Draw(canvas)
    d.text((gap, 16), f"{title} · {i}번째 프레임 · ×{zoom}", font=ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 24), fill=(20, 20, 20))
    for j, (label, im) in enumerate(panels):
        r, c = divmod(j, cols)
        x, y = gap + c * (tw + gap), top + r * (th + cap_h + gap)
        canvas.paste(im.crop(box).resize((tw, th), Image.LANCZOS), (x, y))
        d.text((x, y + th + 5), label, font=ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 19), fill=(30, 30, 30))
    d.text((gap, H - 24), "인터넷 과수원 영상(출처·라이선스 기록 없음, 공유 금지) · 정답 없음", font=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 15), fill=(120, 120, 120))
    canvas.save(OUT / f"영상_확대_{clip}.png")
    print("saved", clip, canvas.size)
