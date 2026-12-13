"""Train a geometric proxy for near-frontal apple contact using privileged amodal labels."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from suction import CUP_MM, FEATURES, FRONT_LIMIT, HERE, patches


SEED = 20261201
DEMO = {"_MG_2669_18.png", "_MG_2724_16.png", "_MG_2744_16.png",
        "_MG_2765_14.png", "_MG_2800_19.png", "_MG_2756_08.png"}


def measurement_helpers():
    relative = Path("haerin/2026-11-16/지름추정/measure_instances.py")
    for root in [*HERE.parents, Path(os.environ.get("APPLE_VISION_ROOT", "C:/apple-harvest-vision"))]:
        path = root / relative
        if path.is_file():
            spec = importlib.util.spec_from_file_location("measure_instances", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError(f"Set APPLE_VISION_ROOT to the repository containing {relative}")


def source_frame(filename):
    return Path(filename).stem.rsplit("_", 1)[0]


def assign(key, reserved):
    if key in reserved:
        return "test"
    bucket = int.from_bytes(hashlib.sha256(f"{SEED}:{key}".encode()).digest()[:4], "big") % 100
    return "train" if bucket < 65 else "val" if bucket < 82 else "test"


def select_views(images):
    # Reserve the entire camera frames and all known fruit in the demonstration crops.
    reserved_ids = {key for name in DEMO for key, _ in images.get(name, [])}
    reserved_frames = {source_frame(name) for name in DEMO}
    names = sorted(images)
    np.random.default_rng(SEED).shuffle(names)
    counts = Counter()
    selected = {}
    for name in sorted(names, key=lambda n: n not in DEMO):
        split = assign(source_frame(name), reserved_frames)
        rows = []
        for key, polys in images[name]:
            if assign(key, reserved_ids) == split and counts[key] < 7:
                rows.append((key, polys))
                counts[key] += 1
        if rows:
            selected[name] = (split, rows)
    return selected


@dataclass
class View:
    image: str
    apple: str
    features: np.ndarray
    radial: np.ndarray
    reason: str


def collect(archive, helpers):
    images = defaultdict(list)
    for official in ("train", "val", "test"):
        for (name, apple), polys in helpers.read_pairs(archive, official).items():
            images[name].append((apple, polys))
    selected = select_views(images)
    focal = helpers.table(archive, "focal_length.txt")
    groups = defaultdict(list)
    for index, (name, (split, rows)) in enumerate(sorted(selected.items())):
        depth = np.load(io.BytesIO(archive.read(f"{helpers.ROOT}/depth_maps/{Path(name).stem}.npy")))
        for apple, polys in rows:
            mask, (left, top) = helpers.rasterize(polys["modal"], depth.shape)
            amo = np.asarray(polys["amodal"], dtype=float)
            lower, upper = amo.min(axis=0), amo.max(axis=0)
            extent = upper - lower
            if (extent < 2).any() or (lower <= 0).any() or (upper >= np.array(depth.shape[::-1]) - 1).any():
                groups[split].append(View(name, apple, None, None, "incomplete_reference"))
                continue
            window = depth[top:top + mask.shape[0], left:left + mask.shape[1]]
            points, reason = patches(mask, window, focal[name])
            if points is None:
                groups[split].append(View(name, apple, None, None, reason))
                continue
            # Normalized elliptical radius on the independently annotated projected full fruit.
            xy = points.xy + (left, top)
            radial = np.linalg.norm((xy - (upper + lower) / 2) / (extent / 2), axis=1)
            groups[split].append(View(name, apple, points.features.astype("float32"), radial, ""))
        if (index + 1) % 200 == 0:
            print(f"Prepared {index + 1}/{len(selected)} images", flush=True)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert {v.apple for v in groups[a]}.isdisjoint(v.apple for v in groups[b])
        assert {source_frame(v.image) for v in groups[a]}.isdisjoint(source_frame(v.image) for v in groups[b])
    return groups


def summarize(views):
    return dict(images=len({v.image for v in views}), source_frames=len({source_frame(v.image) for v in views}),
                apples=len({v.apple for v in views}), views=len(views),
                candidate_points=sum(len(v.radial) for v in views if v.radial is not None),
                exclusions=dict(Counter(v.reason for v in views if v.reason)))


def ranked_views(model, views):
    scored = []
    for v in views:
        if v.radial is None:
            continue
        estimated = model.predict(v.features)
        best = int(np.argmin(estimated))
        baseline = int(np.argmax(v.features[:, 3]))  # safest visible clearance, before learned ranking
        scored.append([estimated[best], v.radial[best], v.radial[baseline], v.radial.min()])
    if not scored:
        raise ValueError("No evaluable views in split")
    return np.asarray(scored)


def operating_point(scores, threshold):
    returns = scores[:, 0] <= threshold
    good = int((returns & (scores[:, 1] <= FRONT_LIMIT)).sum())
    feasible = int((scores[:, 3] <= FRONT_LIMIT).sum())
    issued = int(returns.sum())
    return dict(issued=issued, proxy_hits=good, possible=feasible, precision=good / max(1, issued),
                recall=good / max(1, feasible), f1=2 * good / max(1, issued + feasible))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=Path("D:/Apple-harvest-data/02-annotated_data_fuji.zip"))
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    helpers = measurement_helpers()
    with ZipFile(args.zip) as archive:
        groups = collect(archive, helpers)
    usable = [v for v in groups["train"] if v.radial is not None]
    x = np.concatenate([v.features for v in usable])
    y = np.concatenate([v.radial for v in usable])
    # Equal weight per view, including small partly occluded apples with few points.
    weights = np.concatenate([np.full(len(v.radial), 1 / len(v.radial)) for v in usable])
    weights *= len(weights) / weights.sum()
    model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=19, min_samples_leaf=40,
                                          random_state=SEED, early_stopping=False)
    with threadpool_limits(limits=3):
        model.fit(x, y, sample_weight=weights)
        validation = ranked_views(model, groups["val"])
        thresholds = np.linspace(.25, .80, 56)
        threshold = float(max(thresholds, key=lambda t: operating_point(validation, t)["f1"]))
        test = ranked_views(model, groups["test"])
    bundle = dict(features=FEATURES, cup_mm=CUP_MM, threshold=threshold, model=model)
    metrics = dict(seed=SEED, cup_mm=CUP_MM, proxy_front_angle_deg=35, threshold=threshold,
                   splits={s: summarize(v) for s, v in groups.items()})
    for split, scores in (("validation", validation), ("test", test)):
        metrics[split] = dict(evaluable_with_footprint=len(scores), **operating_point(scores, threshold),
                              learned_top1_hits_before_hold=int(sum(scores[:, 1] <= FRONT_LIMIT)),
                              clearance_baseline_hits_before_hold=int(sum(scores[:, 2] <= FRONT_LIMIT)),
                              mean_selected_radial_fraction=float(scores[:, 1].mean()),
                              baseline_mean_radial_fraction=float(scores[:, 2].mean()))
    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out / "point_ranker.joblib", compress=3)
    assignments = {s: dict(apples=sorted({v.apple for v in vs}),
                           source_frames=sorted({source_frame(v.image) for v in vs}))
                   for s, vs in groups.items()}
    (args.out / "split_ids.json").write_text(json.dumps(assignments, indent=2), encoding="utf-8")
    report = json.dumps(metrics, indent=2, allow_nan=False)
    (args.out / "metrics.json").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
