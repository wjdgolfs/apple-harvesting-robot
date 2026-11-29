"""Stage 2 (analysis venv): ripeness decisions from the saved colour features, per-track stability, review videos
and still pictures.

Model and thresholds are the demo's (통합데모_개선본/demo.py, policy week13): colour-feature boosting
(익음도보강/weights/ripeness_color_boosting.pkl), ripe >= strict threshold of error_types.json, unripe < 0.54, hold in
between. It was trained on AmodalAppleSize Fuji photos; these internet clips have other cameras and light, so the
decisions are not validated here. Weight is not computed: it needs a diameter in mm, i.e. depth and focal length.
"""
import json
import os
import pickle
import subprocess
import sys
from collections import Counter, defaultdict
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
RUN = D / "v3_익음도"  # track_ripeness.py output; the review videos are written here too
BASE = WEEK.parent / "2026-11-16"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else FIGS
OUT.mkdir(parents=True, exist_ok=True)
CLIPS = [("나뭇가지", "나뭇가지_사과.mp4", "나뭇가지 사이 사과", (820, 120, 1280, 420)),
         ("붉은사과", "붉은사과_과수원.mp4", "붉은 사과 과수원", (0, 0, 360, 270)),
         ("드론", "과수원_드론_A_6초부터.mp4", "드론 과수원", (860, 60, 1280, 300))]
SIZES = [1280, 640]
saved = pickle.load((BASE / "익음도보강/weights/ripeness_color_boosting.pkl").open("rb"))
assert saved["version"] == 1, "colour feature version"
MODEL = saved["model"]
T_RIPE = json.loads((BASE / "익음도보강/results/error_types.json").read_text(encoding="utf-8"))["strict_ripe_threshold"]["color_boosting"]
T_UNRIPE = 0.54
KO = {"ripe": "익음", "hold": "보류", "unripe": "미숙"}
RGB = {"ripe": (227, 73, 72), "hold": (170, 168, 160), "unripe": (12, 163, 12)}
BOLD, REG = "C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf"


def decide(s):
    return "ripe" if s >= T_RIPE else "unripe" if s < T_UNRIPE else "hold"


def load(clip, size):
    meta = json.loads((RUN / f"{clip}_{size}.meta.json").read_text(encoding="utf-8"))
    recs = [json.loads(line) for line in (RUN / f"{clip}_{size}.jsonl").open(encoding="utf-8")]
    if recs:
        scores = MODEL.predict_proba(np.array([r["features"] for r in recs]))[:, 1]
        for r, s in zip(recs, scores):
            r["score"], r["decision"] = float(s), decide(s)
    return meta, recs


def summarize(meta, recs):
    fps, n = meta["fps"], meta["frames"]
    per_frame = Counter(r["frame"] for r in recs)
    counts = np.array([per_frame.get(i, 0) for i in range(n)])
    by_track = defaultdict(list)
    for r in sorted(recs, key=lambda r: r["frame"]):
        by_track[r["track"]].append(r["decision"])
    long = {k: v for k, v in by_track.items() if len(v) >= fps}
    agree = [Counter(v).most_common(1)[0][1] / len(v) for v in long.values()]
    changes = [sum(a != b for a, b in zip(v, v[1:])) for v in long.values()]
    dec = Counter(r["decision"] for r in recs)
    total = max(len(recs), 1)
    return dict(
        frames=n, detections=len(recs), median_per_frame=float(np.median(counts)),
        decisions={k: dec.get(k, 0) for k in ("ripe", "hold", "unripe")},
        share={k: round(dec.get(k, 0) / total, 3) for k in ("ripe", "hold", "unripe")},
        edge_share=round(sum(r["edge"] for r in recs) / total, 3),
        tracks=len(by_track), tracks_lasting_1s=len(long),
        long_track_majority=dict(Counter(Counter(v).most_common(1)[0][0] for v in long.values())),
        long_track_mean_agreement_with_majority=round(float(np.mean(agree)), 3) if agree else None,
        long_tracks_with_any_change=round(float(np.mean([c > 0 for c in changes])), 3) if changes else None,
        long_track_changes_per_second=round(float(sum(changes) / (sum(len(v) for v in long.values()) / fps)), 3) if long else None)


def draw_frame(rgb, rs, size, t, font, head):
    for r in rs:
        for c in r["contours"]:
            cv2.polylines(rgb, [np.array(c, np.int32).reshape(-1, 1, 2)], True, RGB[r["decision"]], 2, cv2.LINE_AA)
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    for r in rs:
        x1, y1 = r["box"][:2]
        txt = f"{KO[r['decision']]} {r['score']:.2f}"
        tw = d.textlength(txt, font=font)
        ty = max(0, y1 - 21)
        d.rectangle([x1, ty, x1 + tw + 22, ty + 19], fill=(20, 24, 22))
        d.rectangle([x1 + 4, ty + 5, x1 + 13, ty + 14], fill=RGB[r["decision"]])
        d.text((x1 + 17, ty), txt, font=font, fill=(240, 240, 236))
    c = Counter(r["decision"] for r in rs)
    lines = [f"v3 · 입력 {size} · {t:05.2f}초 · 사과 {len(rs)}",
             f"익음 {c['ripe']} · 보류 {c['hold']} · 미숙 {c['unripe']} · 무게: 깊이 정보 없어 계산 안 함"]
    width = max(d.textlength(s, font=head) for s in lines) + 20
    d.rectangle([0, 0, width, 52], fill=(17, 32, 24))
    for k, s in enumerate(lines):
        d.text((10, 3 + 24 * k), s, font=head, fill=(229, 246, 233))
    return im


def render(clip, source, meta, recs, size):
    w, h, fps, n = meta["width"], meta["height"], meta["fps"], meta["frames"]
    by_frame = defaultdict(list)
    for r in recs:
        by_frame[r["frame"]].append(r)
    out = RUN / f"{clip}_{size}_익음도.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out)]
    font, head = ImageFont.truetype(BOLD, 14), ImageFont.truetype(REG, 17)
    cap = cv2.VideoCapture(str(D / source))
    mid = None
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for i in range(n):
            ok, f = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            im = draw_frame(rgb, by_frame.get(i, []), size, i / fps, font, head)
            if i == n // 2:
                mid = im.copy()
            enc.stdin.write(np.asarray(im).tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg failed")
    cap.release()
    return out, mid


report = dict(model="ripeness_color_boosting.pkl (색 특징 부스팅, 데모와 같음)", ripe_at_or_above=T_RIPE, unripe_below=T_UNRIPE,
              detector="minneapple_epoch08_joint_ft_v3.pt, retina masks, conf 0.25",
              weight="not computed: needs depth and focal length (diameter in mm)", clips={})
mids = {}
for clip, source, title, crop in CLIPS:
    for size in SIZES:
        meta, recs = load(clip, size)
        report["clips"][f"{clip}_{size}"] = summarize(meta, recs)
        print(clip, size, report["clips"][f"{clip}_{size}"])
        if size == 1280:
            video, mid = render(clip, source, meta, recs, size)
            mids[clip] = mid
            print("video", video)
(HERE / "영상_익음도_요약.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

# --- still sheet per clip: whole middle frame + zoom ----------------------------------------------------------
title_font, note_font, cap_font = ImageFont.truetype(BOLD, 24), ImageFont.truetype(REG, 17), ImageFont.truetype(REG, 15)
for clip, source, title, crop in CLIPS:
    mid = mids[clip]
    s = report["clips"][f"{clip}_1280"]
    H0 = 560
    whole = mid.resize((int(mid.width * H0 / mid.height), H0), Image.LANCZOS)
    x0, y0, x1, y1 = crop
    z = mid.crop(crop)
    zoom = z.resize((int(z.width * H0 / z.height), H0), Image.LANCZOS)
    gap, top = 20, 104
    W = gap * 3 + whole.width + zoom.width
    H = top + H0 + 70
    c = Image.new("RGB", (W, H), (250, 249, 245)); d = ImageDraw.Draw(c)
    d.text((gap, 14), f"{title} · v3(입력 1280) 윤곽에 익음도 모델 적용 · 가운데 프레임", font=title_font, fill=(20, 20, 20))
    x = gap
    for k in ("ripe", "hold", "unripe"):
        d.rectangle([x, 62, x + 16, 78], fill=RGB[k]); x += 22
        lab = {"ripe": f"익음 (점수 ≥ {T_RIPE:.2f})", "hold": "보류 (사이)", "unripe": f"미숙 (점수 < {T_UNRIPE:.2f})"}[k]
        d.text((x, 57), lab, font=note_font, fill=(40, 40, 40)); x += d.textlength(lab, font=note_font) + 26
    d.text((x, 57), f"· 영상 전체 판정: 익음 {s['share']['ripe']:.0%} · 보류 {s['share']['hold']:.0%} · 미숙 {s['share']['unripe']:.0%}",
           font=note_font, fill=(40, 40, 40))
    c.paste(whole, (gap, top)); c.paste(zoom, (gap * 2 + whole.width, top))
    d.rectangle([gap + x0 * H0 / mid.height, top + y0 * H0 / mid.height, gap + x1 * H0 / mid.height, top + y1 * H0 / mid.height],
                outline=(255, 255, 255), width=2)
    d.text((gap, top + H0 + 8), "흰 사각형 = 오른쪽 확대 영역 · 무게는 깊이 정보가 없어 계산하지 않음 · 익음도 모델은 다른 카메라(AmodalAppleSize 후지)로 학습, 이 영상에서는 검증 안 됨",
           font=cap_font, fill=(80, 80, 80))
    d.text((gap, top + H0 + 34), "인터넷 과수원 영상(출처·라이선스 기록 없음, 공유 금지) · 정답 없음", font=cap_font, fill=(120, 120, 120))
    c.save(OUT / f"영상_익음도_{clip}.png")
    print("saved", clip, c.size)
