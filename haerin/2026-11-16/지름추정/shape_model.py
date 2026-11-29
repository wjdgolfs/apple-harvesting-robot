"""Give every visible apple a diameter: learn the full size from the shape of the visible mask.

The pinhole rule (긴 변 × 깊이 ÷ 초점거리) under-measures occluded apples, so it was held below a fill ratio of 0.75.
Here a small gradient-boosting model predicts the calliper diameter from shape features of the visible mask
(shape_features.py) and the eroded median depth. Evaluation: 5-fold CV grouped by apple ID over all annotations with
depth and a calliper value; error ranges (90 % of absolute errors) are read per confidence group from the CV errors.
Apples whose visible outline touches the photo edge are left out of training and evaluation: in video the same apple
is seen whole in another frame, and the demo holds them. Reference estimates (not part of the score above): apples cut by the photo edge get a second model trained with an
edge flag, and apples with under 50 % valid depth use the depth that remains. Both are scored the same way and
reported separately ('supplement'), with their own error ranges. The model saved for the demo is fitted on all apples except those in the five demo photos, so the demo's comparison
with the calliper value is not seen in training.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import pickle
import sys
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

import evaluate_diameter as ev
import measure_instances as measure
import shape_features as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "통합데모"))
import demo  # noqa: E402

DEMO_IMAGES = ("_MG_2669_18.png", "_MG_2724_16.png", "_MG_2756_08.png", "_MG_2765_14.png", "_MG_2800_19.png")
GROUPS = ("높음", "중간", "낮음")


def make():
    return HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, random_state=0)


def fold(apple_id):
    return int(hashlib.sha256(apple_id.encode()).hexdigest(), 16) % 5


edge_cut = [0]


def build(zip_path, rows):
    """Features from the rasterised visible polygons; depth statistics from instance_measurements.csv."""
    by = {(r["filename"], r["apple_id"]): r for r in rows}
    out = []
    with ZipFile(zip_path) as z:
        for split in ("train", "val", "test"):
            for rec in json.loads(z.read(f"{measure.ROOT}/gt_json/{split}/via_region_data_modal.json")).values():
                for reg in rec["regions"].values():
                    r = by[rec["filename"], reg["region_attributes"]["apple_ID"]]
                    zd = r["depth_eroded_median_m"]
                    if math.isnan(zd) or math.isnan(r["gt_diameter_mm"]):
                        continue
                    s = reg["shape_attributes"]
                    pts = list(zip(s["all_points_x"], s["all_points_y"]))
                    mask, (left, top) = measure.rasterize(pts, (1300, 1300))
                    ys, xs = np.nonzero(mask)
                    edge = demo.touches_edge(left + xs.min(), top + ys.min(), left + xs.max(), top + ys.max(), (1300, 1300))
                    f = sf.features(mask, zd, r["focal_px"])
                    out.append(dict(file=rec["filename"], id=r["apple_id"], gt=r["gt_diameter_mm"], x=f, group=sf.confidence(f[6]),
                                    edge=bool(edge), low=r["depth_valid_fraction"] < ev.MIN_DEPTH_VALID))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=Path("D:/Apple-harvest-data/02-annotated_data_fuji.zip"))
    args = parser.parse_args()
    rows = ev.load(HERE / "results/instance_measurements.csv")
    everything = build(args.zip, rows)
    data = [d for d in everything if not d["edge"] and not d["low"]]
    edge_cut[0] = sum(d["edge"] and not d["low"] for d in everything)
    X = np.array([d["x"] for d in data]); y = np.array([d["gt"] for d in data])
    ids = np.array([d["id"] for d in data]); group = np.array([d["group"] for d in data])
    folds = np.array([fold(a) for a in ids])
    pred, rule = np.zeros(len(y)), np.zeros(len(y))
    for f in range(5):
        tr = folds != f
        pred[~tr] = make().fit(X[tr], y[tr]).predict(X[~tr])
        ok = tr & (group == "높음")  # the old rule's scale was fitted on the views it keeps
        s = (X[ok, 0] * y[ok]).sum() / (X[ok, 0] ** 2).sum()
        rule[~tr] = X[~tr, 0] * s
    err, rerr = pred - y, rule - y
    weight = lambda d: 0.0036987 * d ** 2.5245
    summary = lambda m, e, p: summary_y(m, e, p, y)
    summary_y = lambda m, e, p, y: dict(n=int(m.sum()), mae_mm=float(np.abs(e[m]).mean()), bias_mm=float(e[m].mean()),
                                   within_5mm=float((np.abs(e[m]) <= 5).mean()), abs_error_p90_mm=float(np.percentile(np.abs(e[m]), 90)),
                                   weight_error_median_pct=float(100 * np.median(np.abs(weight(p[m]) / weight(y[m]) - 1))))
    report = dict(annotations=len(rows), edge_cut_with_depth_held=edge_cut[0], inside_photo_with_depth_and_calliper=len(y),
                  share_of_annotations=len(y) / len(rows),
                  features=list(sf.NAMES), folds="5, grouped by apple ID",
                  model=dict(all=summary(np.ones(len(y), bool), err, pred), **{g: summary(group == g, err, pred) for g in GROUPS}),
                  old_rule_scaled_longer_side=dict(all=summary(np.ones(len(y), bool), rerr, rule), **{g: summary(group == g, rerr, rule) for g in GROUPS}))
    report["range_mm"] = {g: report["model"][g]["abs_error_p90_mm"] for g in GROUPS}

    # reference estimates: edge-cut apples (model with an edge flag) and apples with little valid depth
    XA = np.array([d["x"] + [float(d["edge"])] for d in everything]); yA = np.array([d["gt"] for d in everything])
    edgeA = np.array([d["edge"] for d in everything]); lowA = np.array([d["low"] for d in everything])
    foldsA = np.array([fold(d["id"]) for d in everything]); predA = np.zeros(len(yA))
    for f in range(5):
        tr, te = (foldsA != f) & ~lowA, foldsA == f
        inside_model = make().fit(XA[tr & ~edgeA, :-1], yA[tr & ~edgeA])
        edge_model = make().fit(XA[tr], yA[tr])
        predA[te & ~edgeA] = inside_model.predict(XA[te & ~edgeA, :-1])
        predA[te & edgeA] = edge_model.predict(XA[te & edgeA])
    eA = predA - yA
    report["supplement"] = dict(note="reference estimates, not part of the main score",
                                edge_cut=summary_y(edgeA & ~lowA, eA, predA, yA), low_depth=summary_y(lowA, eA, predA, yA))
    report["supplement_range_mm"] = dict(경계=report["supplement"]["edge_cut"]["abs_error_p90_mm"],
                                         깊이=report["supplement"]["low_depth"]["abs_error_p90_mm"])

    # final model for the demo: apples of the demo photos left out
    with ZipFile(args.zip) as z:
        demo_ids = {d["id"] for name in DEMO_IMAGES for d in demo.dataset_detections(z, name)}
    keep = ~np.isin(ids, list(demo_ids))
    final = make().fit(X[keep], y[keep])
    keepA = ~np.isin([d["id"] for d in everything], list(demo_ids)) & ~lowA
    final_edge = make().fit(XA[keepA], yA[keepA])
    report["demo_model"] = dict(fitted_views=int(keep.sum()), left_out_apples=sorted(demo_ids))
    (HERE / "weights").mkdir(exist_ok=True)
    with (HERE / "weights/shape_model.pkl").open("wb") as stream:
        import sklearn
        pickle.dump(dict(model=final, edge_model=final_edge, version=sf.VERSION, names=sf.NAMES, range_mm=report["range_mm"],
                         supplement_range_mm=report["supplement_range_mm"], sklearn=sklearn.__version__), stream)
    (HERE / "results/shape_model.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (HERE / "results/shape_model_cv.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["filename", "apple_id", "gt_diameter_mm", "model_mm", "old_rule_mm", "fill", "confidence"])
        for d, p, r in zip(data, pred, rule):
            w.writerow([d["file"], d["id"], d["gt"], p, r, d["x"][6], d["group"]])

    # chart: error by confidence group, old rule vs model
    for f in ("C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf"):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    fig, ax = plt.subplots(figsize=(10, 4.4))
    labels = [f"{g}\n({report['model'][g]['n']:,}건)" for g in GROUPS]
    xs = np.arange(len(GROUPS))
    for off, key, color, name in ((-0.2, "old_rule_scaled_longer_side", "#a9a8a2", "긴 변 × 보정 (이전 방식)"), (0.2, "model", "#2a78d6", "모양 특징 학습")):
        b = ax.bar(xs + off, [report[key][g]["mae_mm"] for g in GROUPS], 0.38, color=color, label=name)
        ax.bar_label(b, fmt="%.1f", fontsize=9)
    ax.set_xticks(xs, labels)
    ax.set_ylabel("평균 절대오차 (mm)")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("화면 안의 가려진 사과도 지름을 낸다 · 사과 단위 5겹 교차검증", loc="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.01, "신뢰도: 높음 = 채움 ≥ 0.75, 중간 = 0.5~0.75, 낮음 < 0.5. 사진 경계에서 잘린 사과는 보류(영상의 다른 프레임에서 잰다). "
             "AmodalAppleSize 후지, 깊이와 캘리퍼 값이 있는 주석.", fontsize=8.5, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(HERE / "figures/모양모델_신뢰도별_오차.png", dpi=150)
    print(json.dumps(report["supplement"], ensure_ascii=False))
    print(json.dumps({k: report[k] for k in ("inside_photo_with_depth_and_calliper", "edge_cut_with_depth_held", "share_of_annotations", "range_mm", "demo_model")}, ensure_ascii=False))
    for key in ("model", "old_rule_scaled_longer_side"):
        print(key, {g: (v["n"], round(v["mae_mm"], 2), round(v["bias_mm"], 2), round(v["abs_error_p90_mm"], 1), round(v["weight_error_median_pct"], 1))
                    for g, v in report[key].items()})


if __name__ == "__main__":
    main()
