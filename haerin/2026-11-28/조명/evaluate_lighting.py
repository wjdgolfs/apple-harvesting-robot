"""Evaluate single-frame colour correction for the existing Fuji ripeness model.

The calibration target uses training tiles only. The correction never sees the
unperturbed version of a test frame, its condition name, the apple label, or the
test-set colour distribution. No model weights or decision thresholds are fitted.
"""

import argparse
import csv
import hashlib
import json
import os
import pickle
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
CONDITIONS = {
    "원본": (1, 1, (1, 1, 1)),
    "밝기 0.6배": (0.6, 1, (1, 1, 1)),
    "밝기 0.8배": (0.8, 1, (1, 1, 1)),
    "밝기 1.25배": (1.25, 1, (1, 1, 1)),
    "밝기 1.5배": (1.5, 1, (1, 1, 1)),
    "대비 70%": (1, 0.7, (1, 1, 1)),
    "따뜻한 색온도": (1, 1, (1.12, 1, 0.85)),
    "차가운 색온도": (1, 1, (0.88, 1, 1.15)),
}
METHODS = ("원본 입력", "노출 보정", "채널별 절반 보정", "채널별 보정")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def clipped(x):
    return np.rint(np.clip(x, 0, 255)).astype(np.uint8)


def scene_sample(rgb):
    """Ignore uniform black padding. A 16-pixel stride is sufficient for scene colour statistics."""
    sample = rgb[::16, ::16].reshape(-1, 3)
    sample = sample[np.any(sample != 0, axis=1)]
    if len(sample) == 0:
        raise ValueError("No valid scene pixels")
    return sample


def observe(pixels, condition, scene_mean):
    exposure, contrast, wb = CONDITIONS[condition]
    if condition == "원본":
        return pixels
    return clipped(((pixels.astype(np.float32) - scene_mean) * contrast + scene_mean) * exposure * wb)


def correction_gains(observed_scene, target, method):
    if method == "원본 입력":
        return np.ones(3)
    if method not in METHODS:
        raise ValueError(f"Unknown correction: {method}")
    level = np.percentile(observed_scene, 60, axis=0)
    ratio = target / np.maximum(level, 1)
    if method == "노출 보정":
        ratio = np.full(3, np.median(ratio))
    elif method == "채널별 절반 보정":
        ratio = np.sqrt(ratio)
    return np.clip(ratio, 0.5, 2)


def correct_rgb_image(rgb, reference_rgb, method):
    """Single-frame application. Pass the selected method and training reference from the result JSON."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an H × W × 3 RGB uint8 photo")
    reference_rgb = np.asarray(reference_rgb, dtype=float)
    if reference_rgb.shape != (3,) or not np.isfinite(reference_rgb).all() or np.any(reference_rgb <= 0):
        raise ValueError("Expected three positive finite training reference intensities")
    return clipped(rgb * correction_gains(scene_sample(rgb), reference_rgb, method))


def visible_pixels(photo, attributes):
    if attributes["name"] == "rect":
        x, y = attributes["x"], attributes["y"]
        crop = photo.crop((x, y, x + attributes["width"], y + attributes["height"]))
        return np.asarray(crop).reshape(-1, 3)
    xs, ys = attributes["all_points_x"], attributes["all_points_y"]
    x, y = min(xs), min(ys)
    crop = photo.crop((x, y, max(xs) + 1, max(ys) + 1))
    mask = Image.new("L", crop.size)
    ImageDraw.Draw(mask).polygon([(a - x, b - y) for a, b in zip(xs, ys)], fill=255)
    return np.asarray(crop)[np.asarray(mask) != 0]


def score_split(rows, paths, annotations, methods, target, features, model, workers, max_pixels):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["filename"]].append((i, row))
    result = np.empty((len(methods), len(CONDITIONS), len(rows), model.n_features_in_))

    def score_frame(item):
        filename, views = item
        with Image.open(paths[filename]) as source:
            photo = source.convert("RGB")
        scene = scene_sample(np.asarray(photo))
        mean = scene.mean(axis=0)
        regions = []
        for i, row in views:
            shape = annotations[filename][int(row["region_index"])]["shape_attributes"]
            pixels = visible_pixels(photo, shape)
            if len(pixels) > max_pixels:
                pixels = pixels[np.linspace(0, len(pixels) - 1, max_pixels, dtype=int)]
            regions.append((i, pixels))
        for j, condition in enumerate(CONDITIONS):
            observed = observe(scene, condition, mean)
            gains = [correction_gains(observed, target, method) for method in methods]
            for i, pixels in regions:
                changed = observe(pixels, condition, mean)
                for k, method in enumerate(methods):
                    corrected = changed if method == "원본 입력" else clipped(changed * gains[k])
                    result[k, j, i] = features(corrected)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, _ in enumerate(pool.map(score_frame, groups.items()), 1):
            if n % 300 == 0:
                print(f"{n}/{len(groups)} tiles", flush=True)
    return model.predict_proba(result.reshape(-1, model.n_features_in_))[:, 1].reshape(result.shape[:-1])


def summarize(rows, scores, methods, lo, hi):
    y = np.array([r["label"] == "ripe" for r in rows])
    records = []
    for method, method_scores in zip(methods, scores):
        d = np.where(method_scores >= hi, 1, np.where(method_scores < lo, -1, 0))
        for condition, s, calls in zip(CONDITIONS, method_scores, d):
            ripe, unripe, decided = calls == 1, calls == -1, calls != 0
            wrong = (ripe & ~y) | (unripe & y)
            records.append(dict(method=method, condition=condition, views=len(y), positive=int(y.sum()),
                                ap=float(average_precision_score(y, s)), coverage=float(decided.mean()),
                                hold_count=int((~decided).sum()), wrong_calls=int(wrong.sum()),
                                error_among_calls=float(wrong.sum() / max(1, decided.sum())),
                                ripe_calls=int(ripe.sum()), ripe_precision=float(y[ripe].mean()) if ripe.any() else None,
                                changed_count=int((calls != d[0]).sum()), changed_rate=float((calls != d[0]).mean())))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(os.environ.get("APPLE_VISION_ROOT", Path(__file__).resolve().parents[3])))
    parser.add_argument("--data", type=Path, default=Path("D:/Apple-harvest-data/ripeness"))
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-pixels", type=int, default=4096)
    parser.add_argument("--unripe", type=float, default=0.54, help="rounded operating point in the supplied slide")
    args = parser.parse_args()
    if args.workers < 1 or args.max_pixels < 5:
        parser.error("--workers must be positive and --max-pixels must be at least 5")
    base = args.repo / "haerin/2026-11-16/익음도보강"
    sys.path.insert(0, str(base))
    from color_features import VERSION, features
    with (base / "weights/ripeness_color_boosting.pkl").open("rb") as stream:
        artifact = pickle.load(stream)
    if artifact["version"] != VERSION:
        raise ValueError("Incompatible feature version")
    model = artifact["model"]
    high = json.loads((base / "results/error_types.json").read_text(encoding="utf-8"))["strict_ripe_threshold"]["color_boosting"]
    if not 0 <= args.unripe < high <= 1:
        raise ValueError("Invalid thresholds")
    common = [r for r in read_csv(base / "cache/index.csv") if r["cover_percent"] == "0"]
    rows = {split: [r for r in common if r["split"] == split] for split in ("train", "val", "test")}
    known, paths = {}, {}
    for split in ("train", "val", "test"):
        meta = json.loads((args.data / split / f"{split}_via_final.json").read_bytes())
        for rec in meta.get("_via_img_metadata", meta).values():
            f = rec["filename"]
            if f in paths:
                raise ValueError(f"Duplicate tile: {f}")
            known[f] = rec["regions"]
            paths[f] = args.data / split / "images" / f
    train_tiles = sorted({r["filename"] for r in rows["train"]}, key=lambda f: hashlib.sha256(f.encode()).digest())[:160]
    def calibration_level(f):
        with Image.open(paths[f]) as im:
            return np.percentile(scene_sample(np.asarray(im.convert("RGB"))), 60, axis=0)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        target = np.median(list(pool.map(calibration_level, train_tiles)), axis=0)
    print("training reference ready", target, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        val_scores = score_split(rows["val"], paths, known, METHODS, target, features, model, args.workers, args.max_pixels)
        val = summarize(rows["val"], val_scores, METHODS, args.unripe, high)
        metrics = {}
        for method in METHODS:
            records = [r for r in val if r["method"] == method]
            metrics[method] = {"clean_ap": records[0]["ap"], "mean_perturbed_ap": float(np.mean([r["ap"] for r in records[1:]])),
                               "mean_change": float(np.mean([r["changed_rate"] for r in records[1:]]))}
        eligible = [m for m in METHODS if metrics[m]["clean_ap"] >= metrics[METHODS[0]]["clean_ap"] - 0.02]
        best_ap = max(metrics[m]["mean_perturbed_ap"] for m in eligible)
        chosen = min((m for m in eligible if metrics[m]["mean_perturbed_ap"] >= best_ap - 0.01),
                     key=lambda m: (metrics[m]["mean_change"], METHODS.index(m)))
        # Always test one correction against baseline. If baseline wins selection, mark the other one experimental.
        compare = chosen if chosen != METHODS[0] else max(METHODS[1:], key=lambda m: metrics[m]["mean_perturbed_ap"])
        methods = [METHODS[0], compare]
        print("validation selection", chosen, "comparison", compare, flush=True)
        test_scores = score_split(rows["test"], paths, known, methods, target, features, model, args.workers, args.max_pixels)
        test = summarize(rows["test"], test_scores, methods, args.unripe, high)
        frame = lambda r: r["filename"].rsplit("_", 1)[0]
        seen = {frame(r) for r in rows["train"] + rows["val"]}
        fresh = np.array([frame(r) not in seen for r in rows["test"]])
        fresh_records = summarize([r for r, k in zip(rows["test"], fresh) if k], test_scores[:, :, fresh], methods, args.unripe, high)
    full = dict(model="ripeness_color_boosting.pkl", reference_stat="60th percentile per-channel, median across training reference frames",
                reference_train_tiles=len(train_tiles), reference_rgb=target.tolist(), max_pixels_per_mask=args.max_pixels,
                unripe_below=args.unripe, ripe_at_or_above=high, perturbations=CONDITIONS,
                contrast_center="scene RGB mean, valid pixels at 16-pixel spacing; simulated lighting covers apple and context",
                threshold_source="unripe is the supplied operating point; ripe is frozen from error_types.json",
                selection_rule="clean val AP within .02 of uncorrected, perturbed mean AP within .01 of best eligible, then lowest change rate",
                selected=chosen, compared=compare, validation_candidates=metrics,
                counts={s: {"views": len(rs), "apples": len({r["apple_id"] for r in rs}),
                            "source_frames": len({frame(r) for r in rs})} for s,rs in rows.items()},
                unseen_test_frames=len({frame(r) for r,keep in zip(rows["test"], fresh) if keep}),
                validation=val, test=test, unseen_frame_test=fresh_records,
                note="AP uses sklearn grouped ties. Error is disagreement with view label among non-hold decisions. Change compares to clean within the same method.")
    (args.out / "조명_검증결과.json").write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.out / "조명_7조건_비교.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(test[0]))
        writer.writeheader()
        writer.writerows(test)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
