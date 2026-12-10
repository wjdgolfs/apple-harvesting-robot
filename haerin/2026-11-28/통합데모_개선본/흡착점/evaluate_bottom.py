"""Score the bottom (calyx-side) cup point against the AmodalAppleSize amodal outlines.

The dataset's amodal outline of each apple is the projection of a sphere fitted to the apple in the 3-D
reconstruction, so its lowest point is where a vertical stem axis would put the calyx. The bottom point from
bottom_approach.plan (visible outline + depth) is compared with it, in millimetres at the apple's depth.
The corridor's "another apple below" decision is compared with the same spheres.

Views: the validation and test apples and camera frames of split_ids.json (the suction-point split), at most 7
views per apple. Settings are chosen on validation; test is scored once with them.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import demo  # noqa: E402  (size model and settings of the RGB-D demo)
from bottom_approach import DEFAULT, plan, plan_all_rgb  # noqa: E402

ROOT = "02-annotated_data_fuji"
LO, HI = demo.INNER_MIN, demo.INNER_MAX


def source_frame(name):
    return Path(name).stem.rsplit("_", 1)[0]


def load_depth(archive, name):
    return np.load(io.BytesIO(archive.read(f"{ROOT}/depth_maps/{Path(name).stem}.npy"))).astype(np.float32)


def photo_valid(shape):
    valid = np.zeros(shape, bool)
    valid[LO:HI + 1, LO:HI + 1] = True
    return valid


def load_rgb(archive, name):
    path = next(n for n in archive.namelist() if n.endswith("/" + name) and "/images/" in n)
    return np.asarray(Image.open(io.BytesIO(archive.read(path))).convert("RGB"))


def with_depth(archive, views):
    """Yield views with their photo's depth, colour and valid area attached, one photo in memory at a time."""
    name, depth, valid, rgb = None, None, None, None
    for v in views:
        if v["name"] != name:
            name, depth = v["name"], load_depth(archive, v["name"])
            valid, rgb = photo_valid(depth.shape), load_rgb(archive, v["name"])
        yield dict(v, depth=depth, valid=valid, rgb=rgb)


def circle_of(points):
    p = np.asarray(points, float)
    p = p[(p > 1).all(axis=1) & (p < demo.PADDED_SHAPE[0] - 2).all(axis=1)]
    if len(p) < 8:
        return None
    a = np.column_stack((2 * p, np.ones(len(p))))
    (cx, cy, k), *_ = np.linalg.lstsq(a, (p ** 2).sum(axis=1), rcond=None)
    return cx, cy, float(np.sqrt(k + cx * cx + cy * cy))


def load_views(archive, split_ids, split, cap=7):
    apples, frames = set(split_ids[split]["apples"]), set(split_ids[split]["source_frames"])
    per_image = defaultdict(dict)
    for official in ("train", "val", "test"):
        for (name, apple), polys in demo.measure.read_pairs(archive, official).items():
            if source_frame(name) in frames:
                per_image[name][apple] = polys
    counts = Counter()
    views = []
    for name in sorted(per_image):
        for apple in sorted(per_image[name]):
            if apple in apples and counts[apple] < cap:
                counts[apple] += 1
                views.append((name, apple))
    return per_image, views


def prepare(archive, per_image, views, settings, gt_diameter):
    """Everything per view that does not depend on the bottom-approach settings."""
    focal = demo.measure.table(archive, "focal_length.txt")
    out = []
    by_image = defaultdict(list)
    for name, apple in views:
        by_image[name].append(apple)
    for name, chosen in by_image.items():
        depth = load_depth(archive, name)
        regions, spheres = {}, {}
        for apple, polys in per_image[name].items():
            mask, (left, top) = demo.measure.rasterize(polys["modal"], depth.shape)
            regions[apple] = ((left, top), mask)
            circle = circle_of(polys["amodal"])
            window = depth[top:top + mask.shape[0], left:left + mask.shape[1]]
            core = window[mask & (window > 0)]
            if circle is None or not core.size:
                continue
            radius_mm = gt_diameter.get(apple, 0) / 2 or circle[2] * np.median(core) * 1000 / focal[name]
            spheres[apple] = dict(cx=circle[0], cy=circle[1], r=circle[2],
                                  z_mm=float(np.median(core) * 1000 + .707 * radius_mm), radius_mm=radius_mm)
        diameters = {}
        for apple, ((left, top), mask) in regions.items():
            window = depth[top:top + mask.shape[0], left:left + mask.shape[1]]
            diameters[apple] = demo.measure_region(mask, left, top, window, depth.shape, focal[name], settings)["diameter_mm"]
        for apple in chosen:
            if apple not in spheres:
                continue
            (left, top), mask = regions[apple]
            out.append(dict(name=name, apple=apple, focal=focal[name], image_regions=regions, image_diameters=diameters,
                            other_ids=[a for a in regions if a != apple],
                            target=regions[apple], others=[r for a, r in regions.items() if a != apple],
                            sphere=spheres[apple], spheres={a: s for a, s in spheres.items() if a != apple},
                            diameter_mm=diameters[apple], gt_diameter_mm=gt_diameter.get(apple),
                            visible_fraction=float(mask.sum() / (np.pi * spheres[apple]["r"] ** 2))))
    return out


def truth_fruit_below(view, s):
    """Whether another apple's sphere enters the corridor under the true sphere (orthographic near the apple)."""
    t = view["sphere"]
    mm_per_px = t["z_mm"] / view["focal"]
    top, bottom = t["radius_mm"], t["radius_mm"] + s.corridor_length_mm
    for o in view["spheres"].values():
        x = (o["cx"] - t["cx"]) * mm_per_px
        y = (o["cy"] - t["cy"]) * mm_per_px
        z = o["z_mm"] - t["z_mm"]
        if np.hypot(x, z) < s.corridor_mm / 2 + o["radius_mm"] and y + o["radius_mm"] > top and y - o["radius_mm"] < bottom:
            return True
    return False


def baselines(view):
    (left, top), mask = view["target"]
    ys, xs = np.nonzero(mask)
    low = ys.max()
    lowest = (xs[ys == low].mean() + left, low + top)
    out = dict(lowest_visible=lowest)
    if view["diameter_mm"]:
        window = view["depth"][top:top + mask.shape[0], left:left + mask.shape[1]] * 1000
        front = np.median(window[mask & (window > 0)])
        r_px = view["diameter_mm"] / 2 * view["focal"] / (front + .707 * view["diameter_mm"] / 2)
        out["centroid_plus_radius"] = (xs.mean() + left, ys.mean() + top + r_px)
    return out


def rgb_scales(v, s):
    """px/mm of every apple in the photo from the RGB-only planner (first pass of plan_all_rgb)."""
    ids = list(v["image_regions"])
    planned = plan_all_rgb([v["image_regions"][a] for a in ids], v["depth"].shape,
                           [v["image_diameters"][a] for a in ids], v["valid"], s)
    return {a: (r or {}).get("px_per_mm") for a, r in zip(ids, planned)}


def run(archive, views, s, methods=("rgb_fit", "rgbd_fit", "rgbd_fit_diameter")):
    rows = []
    scales = {}
    for v in with_depth(archive, views):
        if "rgb_fit" in methods and v["name"] not in scales:
            scales = {v["name"]: rgb_scales(v, s)}
        t = v["sphere"]
        truth = np.array([t["cx"], t["cy"] + t["r"]])
        mm_per_px = t["z_mm"] / v["focal"]
        row = dict(name=v["name"], apple=v["apple"], visible_fraction=v["visible_fraction"],
                   truth_fruit_below=truth_fruit_below(v, s), errors={}, results={})
        points = dict(baselines(v))
        shape = v["depth"].shape
        for method in methods:
            if method == "rgb_fit":
                result = plan(v["target"], v["others"], shape, valid=v["valid"], diameter_mm=v["diameter_mm"], s=s,
                              other_scales=[scales[v["name"]][a] for a in v["other_ids"]])
            elif method == "rgbd_fit":
                result = plan(v["target"], v["others"], shape, v["depth"], v["focal"], v["diameter_mm"], v["valid"],
                              replace(s, use_diameter=False), rgb=v["rgb"])
            elif method == "rgbd_fit_diameter":
                result = plan(v["target"], v["others"], shape, v["depth"], v["focal"], v["diameter_mm"], v["valid"],
                              replace(s, use_diameter=True), rgb=v["rgb"])
            elif method == "rgbd_fit_gt_diameter":
                result = plan(v["target"], v["others"], shape, v["depth"], v["focal"], v["gt_diameter_mm"], v["valid"],
                              replace(s, use_diameter=True), rgb=v["rgb"])
            row["results"][method] = {k: result.get(k) for k in ("status", "reason", "bottom_seen", "corridor")}
            if result["xy_px"] is not None:
                points[method] = result["xy_px"]
        for method, xy in points.items():
            d = (np.asarray(xy, float) - truth) * mm_per_px
            row["errors"][method] = dict(dx=float(d[0]), dy=float(d[1]), total=float(np.hypot(*d)))
        rows.append(row)
    return rows


def stats(values):
    v = np.asarray(values, float)
    if not v.size:
        return None
    return dict(n=int(v.size), median_mm=float(np.median(v)), p90_mm=float(np.percentile(v, 90)),
                within_10mm=float((v <= 10).mean()), within_16_5mm=float((v <= 16.5).mean()))


def summarize(rows, methods):
    out = dict(views=len(rows), apples=len({r["apple"] for r in rows}), methods={})
    groups = dict(all=lambda r: True, mostly_visible=lambda r: r["visible_fraction"] >= .8,
                  partly_hidden=lambda r: .5 <= r["visible_fraction"] < .8, mostly_hidden=lambda r: r["visible_fraction"] < .5)
    for m in methods:
        entry = dict(answered=sum(m in r["errors"] for r in rows))
        for g, keep in groups.items():
            sel = [r["errors"][m] for r in rows if m in r["errors"] and keep(r)]
            entry[g] = stats([e["total"] for e in sel])
        sel = [r["errors"][m] for r in rows if m in r["errors"]]
        entry["median_abs_dx_mm"] = float(np.median([abs(e["dx"]) for e in sel])) if sel else None
        entry["median_dy_mm"] = float(np.median([e["dy"] for e in sel])) if sel else None
        if m in rows[0]["results"]:
            res = [r["results"][m] for r in rows]
            entry["status"] = dict(Counter(f"{x['status']}:{x['reason']}" for x in res))
            seen = [r for r in rows if m in r["errors"] and r["results"][m]["bottom_seen"]]
            unseen = [r for r in rows if m in r["errors"] and not r["results"][m]["bottom_seen"]]
            entry["bottom_seen"] = stats([r["errors"][m]["total"] for r in seen])
            entry["bottom_not_seen"] = stats([r["errors"][m]["total"] for r in unseen])
            truth = np.array([r["truth_fruit_below"] for r in rows])
            pred = np.array([x["reason"] == "fruit_below" or ((x["corridor"] or {}).get("fruit_fraction", 0) >= DEFAULT.blocked_fraction)
                             for x in res])
            entry["fruit_below"] = dict(truth=int(truth.sum()), predicted=int(pred.sum()), both=int((truth & pred).sum()))
        out["methods"][m] = entry
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=Path("D:/Apple-harvest-data/02-annotated_data_fuji.zip"))
    parser.add_argument("--out", type=Path, default=HERE / "bottom_metrics.json")
    parser.add_argument("--occluder-mm", type=float, help="skip tuning and use these settings")
    parser.add_argument("--trim", type=float)
    args = parser.parse_args()
    split_ids = json.loads((HERE / "split_ids.json").read_text(encoding="utf-8"))
    settings = demo.load_settings()
    report = dict(defaults=None, tuning=[], validation=None, test=None)
    archive = ZipFile(args.zip)
    gt = demo.measure.table(archive, "GT_diameter.txt")
    prepared = {}
    for split in ("val", "test"):
        per_image, views = load_views(archive, split_ids, split)
        prepared[split] = prepare(archive, per_image, views, settings, gt)
        print(split, len(prepared[split]), "views", flush=True)
    methods = ("lowest_visible", "centroid_plus_radius", "rgb_fit", "rgbd_fit", "rgbd_fit_diameter", "rgbd_fit_gt_diameter")
    # Tune the two geometric settings on validation only.
    best = {}
    grid = [(o, tr) for o in (10.0, 15.0, 25.0) for tr in (.02, .04, .08)]
    if args.occluder_mm is not None:
        previous = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
        report["tuning"] = previous.get("tuning", [])
        grid = []
    for occluder, trim in grid:
        if True:
            s = replace(DEFAULT, occluder_mm=occluder, trim=trim, trim_rgb=trim)
            rows = run(archive, prepared["val"], s, ("rgb_fit", "rgbd_fit", "rgbd_fit_diameter"))
            entry = dict(occluder_mm=occluder, trim=trim)
            for m in ("rgb_fit", "rgbd_fit", "rgbd_fit_diameter"):
                e = [r["errors"][m]["total"] for r in rows if m in r["errors"]]
                entry[m] = dict(answered=len(e), median_mm=float(np.median(e)), p90_mm=float(np.percentile(e, 90)))
            report["tuning"].append(entry)
            print(json.dumps(entry), flush=True)
    for m in ("rgb_fit", "rgbd_fit", "rgbd_fit_diameter"):
        # Prefer coverage first (answered within 2 % of the most), then the median error.
        most = max(e[m]["answered"] for e in report["tuning"])
        pool = [e for e in report["tuning"] if e[m]["answered"] >= .98 * most]
        best[m] = min(pool, key=lambda e: e[m]["median_mm"])
    # One setting for the module: the RGB-D choice (trim also used for RGB if it ties).
    chosen = best["rgbd_fit"]
    if args.occluder_mm is not None:
        chosen = dict(occluder_mm=args.occluder_mm, trim=args.trim)
    s = replace(DEFAULT, occluder_mm=chosen["occluder_mm"], trim=chosen["trim"])
    report["chosen"] = dict(occluder_mm=s.occluder_mm, trim=s.trim, best_per_method=best)
    report["validation"] = summarize(run(archive, prepared["val"], s, methods[2:]), methods)
    test_rows = run(archive, prepared["test"], s, methods[2:])
    report["test"] = summarize(test_rows, methods)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out.with_name("bottom_test_rows.jsonl")).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows), encoding="utf-8")
    print(json.dumps(report["test"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
