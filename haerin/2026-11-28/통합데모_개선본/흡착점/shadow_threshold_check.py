"""Shadow-gate scores by split, to re-pick the operating point (YOLO venv, 12/6).

Same records as train_shadow_gate.py (model points on hand-checked crops; team-video shadow_reviews rows), scored
with the saved shadow_gate.json. Prints score ranges of valid / invalid points per split and, for candidate
thresholds, how many valid points are kept and invalid points accepted.
"""
import argparse, json
from pathlib import Path
import cv2, numpy as np, torch
from calyx_data import review_crops
from calyx_model import image_tensor, read_peaks
from shadow_gate import ShadowGate
from train_shadow_gate import input_review

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--root", type=Path, required=True); args = ap.parse_args()
with (HERE / "calyx_locator.pt").open("rb") as f:
    extra = {"threshold.json": ""}
    model = torch.jit.load(f, map_location="cpu", _extra_files=extra).eval()
base = json.loads(extra["threshold.json"])
gate = ShadowGate(HERE / "shadow_gate.json")
rec = []
for fname, split in [("calyx_fresh_validation", "calibration"), ("calyx_fresh_test", "fresh_test"), ("calyx_video_review", "old_video")]:
    rows, imgs = review_crops(args.root, HERE / (fname + ".jsonl"))
    with torch.inference_mode():
        peaks = np.concatenate([read_peaks(model(image_tensor(imgs[i:i + 32], "cpu"))) for i in range(0, len(imgs), 32)])
    for r, im, p in zip(rows, imgs, peaks):
        if r["visible"] == "uncertain" or p[2] < base:
            continue
        ok = r["visible"] == "yes" and np.linalg.norm(np.asarray(r["xy_crop"]) - p[:2]) <= .1
        rec.append((split, "FRESH" if split != "old_video" else "video", ok, gate.score(im, p[:2])))
for r in map(json.loads, (HERE / "shadow_reviews.jsonl").read_text(encoding="utf8").splitlines()):
    if r["label"] != "?" and r["split"] in ("calibration", "test") and r["score"] >= base:
        rec.append((r["split"], "team", r["label"] == "y", gate.score(input_review(args.root, r), r["uv"])))
for split in ("calibration", "fresh_test", "old_video", "test"):
    v = np.array([s for g, _, ok, s in rec if g == split and ok]); n = np.array([s for g, _, ok, s in rec if g == split and not ok])
    print(f"{split:12s} valid n={len(v):2d} p10/p50 {np.percentile(v,[10,50]).round(3) if len(v) else '-'} | invalid n={len(n):2d} max/p90 {[round(float(n.max()),3), round(float(np.percentile(n,90)),3)] if len(n) else '-'}")
cal_inv = np.array([s for g, _, ok, s in rec if g == "calibration" and not ok])
t_zero = float(cal_inv.max()) + 1e-6 if len(cal_inv) else 0.0
print("lowest threshold with zero invalid accepted on calibration:", round(t_zero, 3), "(current", round(gate.threshold, 3), ")")
for t in (t_zero, gate.threshold):
    out = []
    for split in ("calibration", "fresh_test", "old_video", "test"):
        v = [s for g, _, ok, s in rec if g == split and ok]; n = [s for g, _, ok, s in rec if g == split and not ok]
        out.append(f"{split}: valid kept {sum(s >= t for s in v)}/{len(v)}, invalid accepted {sum(s >= t for s in n)}/{len(n)}")
    print(f"t={t:.3f} | " + " | ".join(out))

# --- operating-point table (12/6): per-frame threshold vs per-apple running median of the last 9 gate scores
dec = [json.loads(l) for l in open(args.root / "13주차_실험/과수원_후처리/흡착점_프레임판정_순서_그림자판정.jsonl", encoding="utf-8")]
fr = sorted([d for d in dec if d["scene"] == "friend_t1"], key=lambda d: d["frame"])
marked = {f["source_frame"]: f["apple_id"] for f in json.load(open(HERE / "영상결과/팀영상_표시한흡착중심.json", encoding="utf-8"))["frames"]}
from collections import defaultdict, deque
hist = defaultdict(lambda: deque(maxlen=9)); med = {}
for d in fr:
    if d["appearance"] is not None:
        hist[d["track"]].append(d["appearance"]); med[(d["frame"], d["track"])] = float(np.median(hist[d["track"]]))
sh = [(d["appearance"], med[(d["frame"], d["track"])]) for d in fr if d["track"] == 8 and d["appearance"] is not None]
ho = [(d["appearance"], med[(d["frame"], d["track"])]) for d in fr if d["frame"] in marked and d["id"] == marked[d["frame"]] and d["appearance"] is not None]
def kept(split, t, ok):
    v = [s for g, _, o, s in rec if g == split and o == ok]; return f"{sum(s >= t for s in v)}/{len(v)}"
print("\nthreshold | FRESH test valid kept | team test shadows accepted | user shadow frames (frame / 9-median) | user hollow frames (frame / 9-median)")
for t in (0.4, 0.45, 0.5, 0.55, 0.6, gate.threshold):
    print(f"{t:.3f} | {kept('fresh_test', t, True)} | {kept('test', t, False)} | "
          f"{np.mean([a >= t for a, _ in sh]):.0%} / {np.mean([m >= t for _, m in sh]):.0%} | "
          f"{np.mean([a >= t for a, _ in ho]):.0%} / {np.mean([m >= t for _, m in ho]):.0%}")
