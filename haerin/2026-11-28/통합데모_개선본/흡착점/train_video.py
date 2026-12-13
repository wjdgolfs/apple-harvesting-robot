"""Fit the RGB-video ranker on apple videos with separate sources for each split."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from video_model import FEATURES, HERE, MARGIN, crop_mask, match_regions, reference_margins, rows_by_frame, samples


def fit_model(views):
    counts = Counter(c for c,_,_ in views)
    x = np.concatenate([x for _,x,_ in views])
    y = np.concatenate([y for _,_,y in views])
    weights = np.concatenate([np.full(len(y), 1/(len(y)*counts[c])) for c,_,y in views])
    model = HistGradientBoostingRegressor(max_iter=85, max_leaf_nodes=15, min_samples_leaf=35,
                                          early_stopping=False, random_state=17)
    return model.fit(x, y, sample_weight=weights/weights.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("D:/Apple-harvest-data"))
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    week = args.data_root / "13주차_실험"
    work = week / "검출재학습"
    views = []
    for path in sorted((work / "labels").glob("*.jsonl")):
        name = path.stem
        meta = json.loads((work / "segments" / f"{name}.json").read_text(encoding="utf-8"))
        if meta["role"] not in ("train","val"):
            continue
        preds = rows_by_frame(week / "근접영상_결과/v3_640" / f"{meta['clip']}.jsonl",
                              meta["first_frame"], meta["first_frame"] + meta["frames"])
        with path.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                k = row["frame"]
                if k % 3 or not preds.get(k):
                    continue
                data = np.fromfile(work / "frames" / name / f"{k:04}.png", np.uint8)
                frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
                pred = [crop_mask(p["contours"], frame.shape) for p in preds[k]]
                truth = [crop_mask(a["contours"], frame.shape) for a in row["apples"]]
                pred = [p for p in pred if p is not None]
                truth = [g for g in truth if g is not None]
                for i,j in match_regions(pred,truth).items():
                    proposed = samples(frame, pred[i])
                    if proposed is not None:
                        xy, feat = proposed
                        views.append((meta["clip"], feat, reference_margins(xy, truth[j])))
    clips = sorted({c for c, _, _ in views})
    if len(clips) < 2:
        raise ValueError("Multiple source videos with matched masks required")
    with threadpool_limits(limits=2):
        vals = []
        for clip in clips:
            fold = fit_model([v for v in views if v[0] != clip])
            for _,features,ref in (v for v in views if v[0] == clip):
                scores = fold.predict(features)
                i = int(scores.argmax())
                vals.append((scores[i],ref[i],ref.max()))
        model = fit_model(views)
    score, quality, possible = np.array(vals).T
    def f1(t):
        ok = (score >= t) & (quality >= MARGIN)
        return 2*sum(ok)/max(1,sum(score >= t)+sum(possible >= MARGIN))
    threshold = float(max(np.arange(.08,.251,.01), key=lambda t: (f1(t), -abs(t - MARGIN))))
    bundle = dict(features=FEATURES, threshold=threshold, model=model)
    report = dict(source_clips=clips, validation="leave_one_source_video_out", views=len(views),
                  views_by_source=dict(Counter(c for c,_,_ in views)), points=sum(len(v[2]) for v in views))
    report.update(accept_threshold=threshold, reference_margin_fraction=MARGIN,
                  validation_hit=int(sum((score>=threshold) & (quality>=MARGIN))),
                  validation_issued=int(sum(score>=threshold)), validation_f1=float(f1(threshold)))
    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out / "video_ranker.joblib", compress=3)
    (args.out / "video_training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
