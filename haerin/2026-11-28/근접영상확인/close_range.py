"""Stage 2 for the close-range clips (analysis venv): ripeness decisions, close-range statistics, review videos and
side-by-side pictures for the Pexels/Pixabay clips of apples on trees (13주차_실험/근접영상, sources in 출처.csv).

Stage 1 is 영상확인/track_ripeness.py (YOLO venv, unchanged) at input 640, run once per clip and detector into 근접영상_결과/<run>:
  v3_640               minneapple_epoch08_joint_ft_v3.pt (best.pt fine-tuned on MinneApple + AmodalAppleSize + Multi-Stage)
  multistage_only_640  multistage_only_best.pt (team, 11/29: COCO yolov8n-seg trained on Multi-Stage only, no augmentation)
Ripeness model, thresholds, per-track stability and drawing are copied from 영상확인/ripeness_video.py (the demo's
week13 policy) so that committed file stays untouched.
The clips have no ground truth and no depth: counts and apple sizes describe what each detector drew, not accuracy,
and weight is not computed. The Pexels and Pixabay licences forbid redistributing the clips as they are, so the clips,
review videos and pictures stay outside Git; only the numeric summary (영상_근접_요약.json) is written here.

Usage: python close_range.py [picture_dir]   (default: 13주차_실험/근접영상_결과)
"""
import csv
import json
import os
import pickle
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
BASE = WEEK.parent / "2026-11-16"
DATA = Path(os.environ.get("APPLE_DATA_ROOT", "D:/Apple-harvest-data"))
CLIPS = DATA / "13주차_실험/근접영상"  # downloaded clips + 출처.csv, outside Git
RESULTS = DATA / "13주차_실험/근접영상_결과"
MODELS = {  # key: (stage-1 folder, label drawn on frames, weights)
    "v3": ("v3_640", "v3", "minneapple_epoch08_joint_ft_v3.pt"),
    "multistage_only": ("multistage_only_640", "Multi-Stage 전용", "multistage_only_best.pt"),
}
SIZE = 640
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
OUT.mkdir(parents=True, exist_ok=True)
CLOSE = 0.25  # same cut as 근접검증: apple box at least a quarter of the frame width

# --- ripeness rules, copied unchanged from 영상확인/ripeness_video.py (the demo's week13 policy) ------------------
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


def draw_frame(rgb, rs, size, t, font, head, model):
    """ripeness_video.draw_frame with the detector's name in the header instead of a fixed "v3"."""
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
    lines = [f"{model} · 입력 {size} · {t:05.2f}초 · 사과 {len(rs)}",
             f"익음 {c['ripe']} · 보류 {c['hold']} · 미숙 {c['unripe']} · 무게: 깊이 정보 없어 계산 안 함"]
    width = max(d.textlength(s, font=head) for s in lines) + 20
    d.rectangle([0, 0, width, 52], fill=(17, 32, 24))
    for k, s in enumerate(lines):
        d.text((10, 3 + 24 * k), s, font=head, fill=(229, 246, 233))
    return im


def load(run, name):
    meta = json.loads((RESULTS / run / f"{name}.meta.json").read_text(encoding="utf-8"))
    recs = [json.loads(line) for line in (RESULTS / run / f"{name}.jsonl").open(encoding="utf-8")]
    if recs:
        scores = MODEL.predict_proba(np.array([r["features"] for r in recs]))[:, 1]
        for r, s in zip(recs, scores):
            r["score"], r["decision"] = float(s), decide(s)
    return meta, recs


def overlapping(a, b):
    """Two outlines on one apple: boxes that overlap a lot, or a small box mostly inside a bigger one."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    area_a, area_b = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return (union > 0 and inter / union > 0.3) or (min(area_a, area_b) > 0 and inter / min(area_a, area_b) > 0.8)


def close_stats(meta, recs):
    w, n = meta["width"], meta["frames"]
    frac = np.array([(r["box"][2] - r["box"][0]) / w for r in recs]) if recs else np.zeros(0)
    by_frame = defaultdict(list)
    for r in recs:
        by_frame[r["frame"]].append(r["box"])
    pairs = sum(overlapping(bs[i], bs[j]) for bs in by_frame.values() for i in range(len(bs)) for j in range(i + 1, len(bs)))
    return dict(
        frames_with_apple=round(len(by_frame) / max(n, 1), 3),
        width_share_median=round(float(np.median(frac)), 3) if len(frac) else None,
        width_share_p90=round(float(np.percentile(frac, 90)), 3) if len(frac) else None,
        detections_at_least_quarter_width=int((frac >= CLOSE).sum()),
        overlapping_pairs_per_frame=round(pairs / max(n, 1), 3))


def render(name, key, meta, recs):
    run, label, _ = MODELS[key]
    w, h, fps, n = meta["width"], meta["height"], meta["fps"], meta["frames"]
    by_frame = defaultdict(list)
    for r in recs:
        by_frame[r["frame"]].append(r)
    out = OUT / "영상" / f"{name}_{run}_익음도.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out)]
    font, head = ImageFont.truetype(BOLD, 14), ImageFont.truetype(REG, 17)
    cap = cv2.VideoCapture(str(CLIPS / f"{name}.mp4"))
    mid = None
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for i in range(n):
            ok, f = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            im = draw_frame(rgb, by_frame.get(i, []), SIZE, i / fps, font, head, label)
            if i == n // 2:
                mid = im.copy()
            enc.stdin.write(np.asarray(im).tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg failed")
    cap.release()
    return out, mid


def caption(s):
    sh = s["share"]
    return (f"프레임당 {s['median_per_frame']:.0f} · 겹침 {s['overlapping_pairs_per_frame']:.1f} · 폭 {s['width_share_median'] or 0:.0%}",
            f"익음 {sh['ripe']:.0%} · 보류 {sh['hold']:.0%} · 미숙 {sh['unripe']:.0%}")


def sheet(rows, path, title):
    """rows: (name, source row, {key: (middle frame, summary)}); two clips per line, each as v3 | Multi-Stage only."""
    tile, gap, pair_gap, cap_h, top, per_line = 360, 8, 26, 68, 118, 2
    keys = list(MODELS)
    lines = (len(rows) + per_line - 1) // per_line
    W = gap + per_line * (len(keys) * (tile + gap) + pair_gap)
    H = top + lines * (tile + cap_h + 30 + gap)
    c = Image.new("RGB", (W, H), (250, 249, 245))
    d = ImageDraw.Draw(c)
    tf, nf, cf, hf = (ImageFont.truetype(BOLD, 24), ImageFont.truetype(REG, 16), ImageFont.truetype(REG, 14),
                      ImageFont.truetype(BOLD, 15))
    d.text((gap, 12), title, font=tf, fill=(20, 20, 20))
    x = gap
    for k in ("ripe", "hold", "unripe"):
        d.rectangle([x, 56, x + 16, 72], fill=RGB[k]); x += 22
        lab = {"ripe": f"익음 (점수 ≥ {T_RIPE:.2f})", "hold": "보류", "unripe": f"미숙 (점수 < {T_UNRIPE:.2f})"}[k]
        d.text((x, 52), lab, font=nf, fill=(40, 40, 40)); x += d.textlength(lab, font=nf) + 26
    d.text((gap, 80), "각 영상의 가운데 프레임 · 왼쪽 v3, 오른쪽 Multi-Stage 전용 · 둘 다 입력 640 · 겹침 = 프레임당 한 사과에 겹쳐 그린 윤곽 쌍 · "
           "폭 = 사과 폭/화면 폭 중앙값 · 정답·깊이 없음", font=cf, fill=(90, 90, 90))
    for i, (name, src, by_key) in enumerate(rows):
        line, slot = divmod(i, per_line)
        x0 = gap + slot * (len(keys) * (tile + gap) + pair_gap)
        y0 = top + line * (tile + cap_h + 30 + gap)
        d.text((x0, y0), f"{src['사이트']} {src['번호']} · {float(src['길이(초)']):.0f}초", font=hf, fill=(20, 20, 20))
        for j, key in enumerate(keys):
            mid, s = by_key[key]
            xx, yy = x0 + j * (tile + gap), y0 + 24
            d.rectangle([xx, yy, xx + tile, yy + tile], fill=(32, 34, 33))
            im = mid.copy(); im.thumbnail((tile, tile), Image.LANCZOS)
            c.paste(im, (xx + (tile - im.width) // 2, yy + (tile - im.height) // 2))
            a, b = caption(s)
            d.text((xx, yy + tile + 4), MODELS[key][1], font=hf, fill=(20, 20, 20))
            d.text((xx, yy + tile + 24), a, font=cf, fill=(60, 60, 60))
            d.text((xx, yy + tile + 44), b, font=cf, fill=(60, 60, 60))
    c.save(path)
    return c.size


def totals(clips):
    every = list(clips.values())
    frames = sum(s["frames"] for s in every)
    det = sum(s["detections"] for s in every)
    return dict(
        clips=len(every), frames=frames, detections=det, detections_per_frame=round(det / max(frames, 1), 2),
        frames_with_apple=round(sum(s["frames_with_apple"] * s["frames"] for s in every) / max(frames, 1), 3),
        clips_with_no_apple=sum(s["detections"] == 0 for s in every),
        share={k: round(sum(s["decisions"][k] for s in every) / max(det, 1), 3) for k in ("ripe", "hold", "unripe")},
        detections_at_least_quarter_width=sum(s["detections_at_least_quarter_width"] for s in every),
        overlapping_pairs_per_frame=round(sum(s["overlapping_pairs_per_frame"] * s["frames"] for s in every) / max(frames, 1), 3),
        long_tracks_with_any_change=round(float(np.mean([s["long_tracks_with_any_change"] for s in every
                                                         if s["long_tracks_with_any_change"] is not None])), 3))


def main():
    sources = list(csv.DictReader((CLIPS / "출처.csv").open(encoding="utf-8-sig")))
    report = dict(ripeness="ripeness_color_boosting.pkl (색 특징 부스팅, 데모와 같음)", ripe_at_or_above=T_RIPE,
                  unripe_below=T_UNRIPE, input=SIZE, retina_masks=True, conf=0.25,
                  weight="not computed: needs depth and focal length (diameter in mm)", ground_truth=None,
                  width_share="apple box width / frame width (근접검증 counts >= 0.25 as close)",
                  overlap="pairs of boxes in one frame with IoU > 0.3 or > 80% of the smaller inside the larger",
                  sources={Path(s["파일"]).stem: dict(site=s["사이트"], id=s["번호"], author=s["촬영자"], licence=s["라이선스"],
                                                    url=s["페이지"]) for s in sources},
                  models={k: dict(weights=v[2], clips={}) for k, v in MODELS.items()})
    rows = []
    for src in sources:
        name = Path(src["파일"]).stem
        by_key = {}
        for key, (run, label, _) in MODELS.items():
            meta, recs = load(run, name)
            s = dict(fps=meta["fps"], **summarize(meta, recs), **close_stats(meta, recs))
            report["models"][key]["clips"][name] = s
            video, mid = render(name, key, meta, recs)
            by_key[key] = (mid, s)
            print(f"{name:22s} {label:16s} per-frame {s['median_per_frame']:4.0f}  width {s['width_share_median']}  "
                  f"overlap {s['overlapping_pairs_per_frame']}  {s['share']}")
        rows.append((name, src, by_key))
    for key in MODELS:
        report["models"][key]["all"] = totals(report["models"][key]["clips"])
        print(key, json.dumps(report["models"][key]["all"], ensure_ascii=False))
    (HERE / "영상_근접_요약.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    rows.sort(key=lambda r: -max(r[2][k][1]["width_share_median"] or 0 for k in MODELS))
    for k in range(0, len(rows), 8):
        part = rows[k:k + 8]
        path = OUT / f"근접영상_비교_{k // 8 + 1}.png"
        print("saved", path.name, sheet(part, path, f"근접 영상 {k + 1}~{k + len(part)} (사과가 큰 순) · v3 대 Multi-Stage 전용 · 윤곽 + 익음도"))


if __name__ == "__main__":
    main()
