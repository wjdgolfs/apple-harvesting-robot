"""Render all four untrimmed 3 s orchard segments, resampling their timestamps to 30 fps."""
import pickle
import subprocess
from collections import deque, defaultdict
from contextlib import ExitStack, contextmanager

import cv2
import numpy as np
from PIL import Image, ImageDraw

from orchard_demo import OUT, TEAM, TEST, SCENES, WORK, choose, font, load, polys, prepare, records


@contextmanager
def encoder(name, width, height):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{width}x{height}", "-r", "30", "-i", "-", "-an", "-c:v", "libx264", "-preset",
           "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / name)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        try:
            yield process.stdin
        finally:
            process.stdin.close()
            if process.wait():
                raise RuntimeError(f"Video encoding failed: {name}")


MODEL_DIR = TEAM.parent / "2026-11-16/익음도보강"
COLOR = pickle.loads((MODEL_DIR / "weights/ripeness_color_boosting.pkl").read_bytes())["model"]
RIPE = load(MODEL_DIR / "results/error_types.json")["strict_ripe_threshold"]["color_boosting"]
BG = (20, 34, 29)
WHITE = (245, 247, 238)
MINT = (159, 230, 188)
PALETTE = {"익음": (255, 115, 103), "미숙": (118, 235, 150), "보류": (255, 206, 99)}
TITLE, SMALL, TAG = font(27), font(17), font(15)


def color_labels(frames, selected):
    history = defaultdict(lambda: deque(maxlen=5))
    items = [(k, i) for k in sorted(selected) for i in selected[k]]
    if not items:
        return {}
    scores = COLOR.predict_proba([frames[k][i]["features"] for k, i in items])[:, 1]
    decisions = {}
    for (k,i), score in zip(items, scores):
        h = history[frames[k][i]["track"]]
        h.append((k, score))
        median = np.median([s for t,s in h if k-t < 5])
        decisions[k,i] = "익음" if median >= RIPE else "미숙" if median < .54 else "보류"
    return decisions


def draw(image, frame, chosen, mode, decisions=None):
    rgb = image.copy()
    labels = []
    for idx in chosen:
        p = frame[idx]
        state = decisions[idx] if decisions else None
        col = PALETTE[state] if state else (255, 222, 119)
        cv2.polylines(rgb, p[mode], True, col, 2, cv2.LINE_AA)
        if state:
            x, y = (int(v) for v in p["box"][:2])
            labels.append((min(max(x, 0), image.shape[1]-94), max(0, y-23), f"#{p['track']} {state}", col))
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    for x, y, label, col in labels:
        width = int(d.textlength(label, font=TAG)) + 12
        d.rounded_rectangle((x,y,x+width,y+21), 4, fill=BG)
        d.text((x+5,y+1), label, fill=col, font=TAG)
    return im


def main():
    preset = load(OUT / "validation.json")["display_preset"]["params"]
    panels = ("v3  ·  기존 출력", "v4 small  ·  기존 출력", "v4 small  ·  후처리 적용")
    with ExitStack() as stack:
        full = stack.enter_context(encoder("사과_검출_시연.mp4", 1280, 824))
        compare = stack.enter_context(encoder("사과_검출_모델비교.mp4", 1536, 424))
        for name, scene in zip(TEST, SCENES):
            meta = load(WORK / "segments" / f"{name}.json")
            data = prepare(records(name, "v4s"))
            v3 = records(name, "v3")
            chosen = choose(data, preset)
            decisions = color_labels(data, chosen)
            cap = cv2.VideoCapture(str(WORK / "segments" / f"{name}_hq.mp4"))
            count = meta["frames"]
            fps = meta["fps"]
            timeline = np.minimum(np.floor(np.arange(round(count*30/fps))*fps/30 + 1e-7).astype(int), count-1)
            repeats = np.bincount(timeline, minlength=count)
            for k in range(count):
                ok, bgr = cap.read()
                if not ok:
                    raise IOError(f"{name} missing frame {k}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                assert rgb.shape[:2] == (meta["height"], meta["width"])
                indices = chosen.get(k, [])
                display = draw(rgb, data[k], indices, "smooth", {i:decisions[k,i] for i in indices})
                main_frame = Image.new("RGB", (1280,824), BG)
                main_frame.paste(display, (0,61))
                d = ImageDraw.Draw(main_frame)
                d.text((17,11), scene, font=TITLE, fill=WHITE)
                d.text((937,21), f"v4 small  ·  후처리 적용  |  사과 {len(indices)}개", font=SMALL, fill=MINT)
                d.text((17,789), f"Pixabay {name.split('_')[0]}   ·   {meta['start_s']+k/fps:.1f}초     |     번호는 장면별 추적 ID   ·   익음도는 색상 기반 추정", font=SMALL, fill=WHITE)
                for r in v3[k]:
                    r["raw"] = polys(r)
                tri = Image.new("RGB", (1536,424), BG)
                t = ImageDraw.Draw(tri)
                t.text((17,8), scene, font=TITLE, fill=WHITE)
                for j,(f,ids,mode) in enumerate([(v3[k],range(len(v3[k])),"raw"), (data[k],range(len(data[k])),"raw"), (data[k],indices,"smooth")]):
                    tile = draw(rgb, f, ids, mode).resize((512,288), Image.Resampling.LANCZOS)
                    tri.paste(tile,(j*512,92))
                    t.text((j*512+16,58), panels[j], font=SMALL, fill=MINT if j==2 else WHITE)
                t.text((17,391), "같은 프레임의 예측 윤곽  ·  같은 색으로 표시  ·  재생 속도 1배", font=SMALL, fill=WHITE)
                if name==TEST[0] and k==count//2:
                    main_frame.save(OUT / "시연_미리보기.jpg", quality=90)
                for stream, frame in ((full,main_frame),(compare,tri)):
                    if repeats[k]:
                        payload = frame.tobytes()
                        for _ in range(repeats[k]):
                            stream.write(payload)
            cap.release()


if __name__ == "__main__":
    main()
