"""Choose the ripeness model again, with the colour baselines as candidates.

Rule (fixed before looking at any result):
  1. Candidates: red-pixel share (no training), colour features + logistic regression, colour features + small
     gradient boosting, and the three ResNet18 models already trained in train_compare.py.
  2. Colour candidates read only the pixels of the visible outline (what a segmentation mask gives the robot) and use
     no size, position or date: those could separate the 2018 (mostly ripe) and 2020 (mostly unripe) photos.
  3. Fitting uses train only (hyper-parameters by 5-fold CV grouped by apple). The model is chosen by validation AP;
     a candidate within 0.02 of the best is preferred when it is simpler (no training < small model < neural network).
  4. Test (3,023 views), synthetic leaves, lighting, test frames never seen in train/val, and several photos per apple
     are reported for every candidate after the choice and are not used to choose.
"""

import csv
import json
import pickle
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import locate
from color_features import features
from lighting import CONDITIONS
from prepare_data import SEED, leaf
from train_compare import average_precision as ap, three_way_thresholds

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache/color_features.npz"
SIMPLICITY = {"red_share": 0, "color_logistic": 1, "color_boosting": 1,
              "earlier_aug": 2, "expanded_probe_aug": 2, "finetune_seed1": 2}
MARGIN = 0.02
BOOT = 2000


def region_pixels(row, level, key, light=None):
    photo, box, points = locate.region(row["filename"], row["region_index"])
    crop = photo.crop(box)
    mask = Image.new("L", crop.size)
    ImageDraw.Draw(mask).polygon([(x - box[0], y - box[1]) for x, y in points], fill=255)
    keep = np.asarray(mask) > 0
    shown = crop
    if level:
        shown, _ = leaf.apply_leaf(crop, mask, level / 100, key, SEED)
        keep &= ~np.any(np.asarray(crop) != np.asarray(shown), axis=2)  # the mask of a segmenter excludes the leaf
    x = np.asarray(shown)
    if light:
        x = x.astype(np.float32)
        mean = x[keep].mean(0)
        x = (mean + (x - mean) * light.get("contrast", 1.0)) * light.get("gain", 1.0) * np.array(light.get("wb", (1, 1, 1)))
        x = np.clip(np.round(x), 0, 255).astype(np.uint8)
    return x[keep]


def build_cache(rows):
    """Features for every cached view: train/val/test clean, train leaf (one level each), test leaf and lighting."""
    out = {}
    for i, r in enumerate(sorted(rows, key=lambda r: (r["filename"], int(r["row"])))):  # photos stay cached
        lv = int(r["cover_percent"])
        key = f"{r['split']}/{r['filename']}/" + (r["region_index"] if r["split"] == "train" else r["apple_id"])
        out[f"{r['row']}"] = features(region_pixels(r, lv, key))
        if r["split"] == "test" and lv == 0:
            for name, params in CONDITIONS.items():
                if name != "원본":
                    out[f"{r['row']}|{name}"] = features(region_pixels(r, 0, key, params))
        if (i + 1) % 2000 == 0:
            print(f"features {i + 1}/{len(rows)}", flush=True)
    np.savez_compressed(CACHE, keys=np.array(list(out)), values=np.stack(list(out.values())))


def bootstrap(y, s1, s2, ids, seed=20261123):
    groups = [np.flatnonzero(ids == u) for u in np.unique(ids)]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(BOOT):
        i = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        if y[i].any():
            d.append(ap(y[i], s1[i]) - ap(y[i], s2[i]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def at_recall(y, s, recall):
    order = np.argsort(-s, kind="stable")
    hits = np.cumsum(y[order])
    k = int(np.searchsorted(hits, np.ceil(recall * y.sum())))
    return float(hits[k] / (k + 1))


def main():
    rows = list(csv.DictReader((HERE / "cache/index.csv").open(encoding="utf-8")))
    if not CACHE.exists():
        build_cache(rows)
    z = np.load(CACHE)
    F = dict(zip(z["keys"], z["values"]))
    by = defaultdict(list)
    for r in rows:
        by[r["split"], int(r["cover_percent"])].append(r)
    X = lambda rs, sfx="": np.stack([F[r["row"] + sfx] for r in rs])
    Y = lambda rs: np.array([r["label"] == "ripe" for r in rs])
    train = by["train", 0] + by["train", 15] + by["train", 30] + by["train", 50]
    val, test = by["val", 0], {lv: by["test", lv] for lv in (0, 15, 30, 50)}
    xtr, ytr, gtr = X(train), Y(train), np.array([r["apple_id"] for r in train])

    # ---- fit colour models on train only; hyper-parameters by apple-grouped CV
    cv = GroupKFold(n_splits=5)

    def cv_ap(make):
        s = np.zeros(len(ytr))
        for a, b in cv.split(xtr, ytr, gtr):
            s[b] = make().fit(xtr[a], ytr[a]).predict_proba(xtr[b])[:, 1]
        return ap(ytr, s)

    grids = {"color_logistic": {c: (lambda c=c: make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000)))
                                for c in (0.01, 0.1, 1.0, 10.0)},
             "color_boosting": {d: (lambda d=d: HistGradientBoostingClassifier(max_depth=d, learning_rate=0.05, max_iter=200,
                                                                               class_weight="balanced", random_state=SEED))
                                for d in (2, 3)}}
    fitted, tuning = {}, {}
    for name, grid in grids.items():
        scores = {k: cv_ap(m) for k, m in grid.items()}
        best = max(scores, key=scores.get)
        tuning[name] = dict(train_grouped_cv_ap={str(k): v for k, v in scores.items()}, chosen=best)
        fitted[name] = grid[best]().fit(xtr, ytr)
    with (HERE / "weights/ripeness_color_boosting.pkl").open("wb") as stream:  # used by 통합데모/demo.py
        import sklearn
        pickle.dump(dict(model=fitted["color_boosting"], features="color_features.features", version=1,
                         sklearn=sklearn.__version__, trained_on="train split, clean + synthetic leaf"), stream)
    score = {"red_share": lambda x: x[:, 0], **{n: (lambda x, m=m: m.predict_proba(x)[:, 1]) for n, m in fitted.items()}}

    # ---- the network scores: validation from the saved models is in metrics.json; arrays come from test_scores.csv
    metrics = json.loads((HERE / "results/metrics.json").read_text(encoding="utf-8"))
    nn_val = {n: metrics["models"][n]["validation"]["ap"] for n in ("earlier_aug", "expanded_probe_aug", "finetune_seed1")}
    ts = {(r["filename"], r["region_index"], r["cover_percent"]): r for r in csv.DictReader((HERE / "results/test_scores.csv").open(encoding="utf-8-sig"))}

    yval = Y(val)
    val_ap = {n: ap(yval, f(X(val))) for n, f in score.items()} | nn_val
    best = max(val_ap.values())
    near = [n for n, v in val_ap.items() if v >= best - MARGIN]
    chosen = min(near, key=lambda n: (SIMPLICITY[n], -val_ap[n]))
    thresholds = {n: three_way_thresholds(yval, f(X(val)), 0.80, 0.95) for n, f in score.items()}
    thresholds["finetune_seed1"] = (metrics["models"]["finetune_seed1"]["thresholds"]["ripe"],
                                    metrics["models"]["finetune_seed1"]["thresholds"]["unripe"])

    # ---- report on test for every candidate
    def test_scores(name, lv, light=""):
        rs = test[lv]
        if name in score:
            return score[name](X(rs, light))
        return np.array([float(ts[r["filename"], r["region_index"], str(lv)][name]) for r in rs])

    y0 = Y(test[0])
    ids = np.array([r["apple_id"] for r in test[0]])
    frames = lambda split: {re.match(r"(_MG_\d+)_", r["filename"])[1] for r in by[split, 0]}
    seen = frames("train") | frames("val")
    unseen = np.array([re.match(r"(_MG_\d+)_", r["filename"])[1] not in seen for r in test[0]])
    names = ["red_share", "color_logistic", "color_boosting", "earlier_aug", "expanded_probe_aug", "finetune_seed1"]
    report = dict(rule=__doc__.split("Rule (fixed before looking at any result):")[1].strip(), tuning=tuning,
                  validation_ap=val_ap, chosen=chosen, near_best=near,
                  thresholds={n: list(v) for n, v in thresholds.items()}, test={})
    for n in names:
        s0 = test_scores(n, 0)
        e = dict(ap={str(lv): ap(Y(test[lv]), test_scores(n, lv)) for lv in (0, 15, 30, 50)},
                 precision_at_recall={"0.73": at_recall(y0, s0, .73), "0.90": at_recall(y0, s0, .90)},
                 unseen_frames=dict(views=int(unseen.sum()), ripe=int(y0[unseen].sum()), ap=ap(y0[unseen], s0[unseen])))
        if n in score:
            e["lighting_ap"] = {c: ap(y0, score[n](X(test[0], "" if c == "원본" else "|" + c))) for c in CONDITIONS}
        if n in thresholds:
            hi, lo = thresholds[n]
            d = np.where(s0 >= hi, "ripe", np.where(s0 < lo, "unripe", "hold"))
            called = d == "ripe"
            e["three_way"] = dict(ripe_call_precision=float(y0[called].mean()), ripe_found=float((called & y0).sum() / y0.sum()),
                                  hold=float((d == "hold").mean()), unripe_called_ripe=int((called & ~y0).sum()),
                                  ripe_called_unripe=int(((d == "unripe") & y0).sum()))
            if n in score:
                base = d
                e["lighting_decision_changed"] = {}
                for c in CONDITIONS:
                    if c == "원본":
                        continue
                    s = score[n](X(test[0], "|" + c))
                    e["lighting_decision_changed"][c] = float((np.where(s >= hi, "ripe", np.where(s < lo, "unripe", "hold")) != base).mean())
        report["test"][n] = e
    s_choice = test_scores(chosen, 0)
    report["paired_test_ap_difference_vs_chosen"] = {n: dict(diff=ap(y0, test_scores(n, 0)) - ap(y0, s_choice),
                                                             ci95=bootstrap(y0, test_scores(n, 0), s_choice, ids))
                                                     for n in names if n != chosen}
    out = HERE / "results/model_selection.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (HERE / "results/model_selection_scores.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["filename", "region_index", "apple_id", "label", "cover_percent", *names])
        for lv in (0, 15, 30, 50):
            cols = [test_scores(n, lv) for n in names]
            for k, r in enumerate(test[lv]):
                w.writerow([r["filename"], r["region_index"], r["apple_id"], r["label"], lv, *[float(c[k]) for c in cols]])
    with (HERE / "results/model_selection_val_scores.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["filename", "region_index", "apple_id", "label", *score])
        cols = [f(X(val)) for f in score.values()]
        for k, r in enumerate(val):
            w.writerow([r["filename"], r["region_index"], r["apple_id"], r["label"], *[float(c[k]) for c in cols]])
    print(json.dumps({k: report[k] for k in ("tuning", "validation_ap", "chosen", "near_best")}, indent=1, ensure_ascii=False))
    for n in names:
        t = report["test"][n]
        print(f"{n:20s} test AP {t['ap']['0']:.3f} leaf50 {t['ap']['50']:.3f} P@.73 {t['precision_at_recall']['0.73']:.3f} "
              f"unseen {t['unseen_frames']['ap']:.3f}", t.get("three_way", ""))
    print(json.dumps(report["paired_test_ap_difference_vs_chosen"], indent=1))


if __name__ == "__main__":
    main()
