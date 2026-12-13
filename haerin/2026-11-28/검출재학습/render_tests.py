"""Side-by-side review video of the TEST segments for several detectors (analysis venv).

Each panel: the detector's outlines coloured by the demo's ripeness decision (red ripe, grey hold, green unripe) with
the score, the ground-truth outline as a thin white line, and a header with the model, frame counts and the
segment's F1 from 영상시험_결과.json. Weight is not shown: these clips have no depth (see README).
Usage: python render_tests.py v3 v4n [v4s ...]  -> D:/.../검출재학습/영상/시험_<models>.mp4 (all four segments in a row)
"""
import json
import subprocess
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import score_video as sv

LABEL = {"v3": "v3 (현재)", "multistage_only": "Multi-Stage 전용", "v4n": "v4 nano (재학습)", "v4s": "v4 small (재학습)", "v4x": "v4 x (재학습)"}
COL = {"ripe": (227, 73, 72), "hold": (170, 168, 160), "unripe": (12, 163, 12)}
KO = {"ripe": "익음", "hold": "보류", "unripe": "미숙"}
F_LAB = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 15)
F_HEAD = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 19)


def panel(rgb, preds, gts, model, seg_name, k, f1):
    im = rgb.copy()
    for a in gts:
        for c in a["contours"]:
            cv2.polylines(im, [np.array(c, np.int32).reshape(-1, 1, 2)], True, (255, 255, 255), 1, cv2.LINE_AA)
    decs = []
    for p in preds:
        s = float(sv.RIPE.predict_proba(np.array([p["features"]]))[0, 1])
        d = sv.decide(s); decs.append((p, d, s))
        for c in p["contours"]:
            cv2.polylines(im, [np.array(c, np.int32).reshape(-1, 1, 2)], True, COL[d], 3, cv2.LINE_AA)
    pil = Image.fromarray(im); dr = ImageDraw.Draw(pil)
    for p, d, s in decs:
        x, y = p["box"][:2]; t = f"{KO[d]} {s:.2f}"; tw = dr.textlength(t, font=F_LAB); y = max(0, y - 21)
        dr.rectangle([x, y, x + tw + 8, y + 19], fill=(20, 24, 22)); dr.text((x + 4, y), t, font=F_LAB, fill=COL[d])
    c = Counter(d for _, d, _ in decs)
    lines = [f"{LABEL.get(model, model)} · {seg_name} · #{k} · 윤곽 {len(preds)} (정답 사과 {len(gts)})",
             f"익음 {c['ripe']} · 보류 {c['hold']} · 미숙 {c['unripe']} · 이 구간 F1 {f1:.2f} · 무게: 깊이 없어 계산 안 함"]
    w = max(dr.textlength(s, font=F_HEAD) for s in lines) + 16
    dr.rectangle([0, 0, w, 54], fill=(17, 32, 24))
    for i, s in enumerate(lines):
        dr.text((8, 3 + 25 * i), s, font=F_HEAD, fill=(229, 246, 233))
    return pil


def main():
    models = sys.argv[1:]
    res = json.loads((sv.HERE / "영상시험_결과.json").read_text(encoding="utf-8"))["models"]
    out = sv.WORK / "영상" / f"시험_{'_'.join(models)}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = 2 if len(models) > 1 else 1
    rows_n = (len(models) + cols - 1) // cols
    PW, PH = 960, 540
    W, H = PW * cols, PH * rows_n
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "24",
           "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for t in sv.TESTS:
            gt = [json.loads(l) for l in (sv.WORK / "labels" / f"{t}.jsonl").open(encoding="utf-8")][:sv.LAST_FRAME.get(t, 10 ** 6)]
            preds = {}
            for m in models:
                d = defaultdict(list)
                for l in (sv.WORK / "preds" / m / f"{t}.jsonl").open(encoding="utf-8"):
                    r = json.loads(l); d[r["frame"]].append(r)
                preds[m] = d
            for row in gt:
                k = row["frame"]
                rgb = np.ascontiguousarray(sv.frame_rgb(t, k))
                canvas = Image.new("RGB", (W, H))
                for i, m in enumerate(models):
                    f1 = res[m]["segments"][t]["f1"]
                    p = panel(rgb, preds[m].get(k, []), row["apples"], m, t, k, f1).resize((PW, PH), Image.LANCZOS)
                    canvas.paste(p, ((i % cols) * PW, (i // cols) * PH))
                enc.stdin.write(np.asarray(canvas).tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg failed")
    print(out, round(out.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
