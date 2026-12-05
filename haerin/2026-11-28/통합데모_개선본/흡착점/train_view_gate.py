"""Train on source-disjoint reviewed apple views; retain the five test clips for evaluation."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut

from video_model import HERE, crop_mask, rescale_contours, rows_by_frame
from view_gate import ACTION, FEATURES, classify, frame_features


def read_examples(root, labels):
    week = root / "13주차_실험"
    by_clip = defaultdict(list)
    for row in labels:
        by_clip[row["clip"]].append(row)
    x = {}
    for clip, requests in by_clip.items():
        split, = {r["split"] for r in requests}
        if split == "train":
            video = week / "근접영상" / (clip+".mp4")
            tracks = week / "근접영상_결과/v3_640" / (clip+".jsonl")
        elif split == "test":
            work = week / "검출재학습"
            video = work / "segments" / (clip+"_hq.mp4")
            tracks = work / "preds/v4s" / (clip+".jsonl")
        else:
            raise ValueError(f"Invalid split {split}")
        batches = rows_by_frame(tracks)
        meta = json.loads(tracks.with_suffix(".meta.json").read_text(encoding="utf-8-sig"))
        cap = cv2.VideoCapture(str(video))
        try:
            for k in sorted({r["frame"] for r in requests}):
                cap.set(cv2.CAP_PROP_POS_FRAMES,k)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Cannot read {video}, frame {k}")
                h,w = frame.shape[:2]
                batch = batches[k]
                if (w,h) != (meta["width"],meta["height"]):
                    rescale_contours(batch,np.array([w/meta["width"],h/meta["height"]]))
                regions = [crop_mask(row["contours"],frame.shape) for row in batch]
                for row, vector in zip(batch,frame_features(frame,batch,regions)):
                    x[clip,k,row["track"]] = vector
        finally:
            cap.release()
    keys = [(r["clip"],r["frame"],r["track"]) for r in labels]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate review label")
    return np.asarray([x[k] for k in keys],dtype=float)


def estimator():
    return ExtraTreesClassifier(n_estimators=120,min_samples_leaf=2,max_features=.8,
                                class_weight="balanced",random_state=47,n_jobs=1)


def summary(truth, pred):
    order = ["propose","blocked","reobserve"]
    return dict(order=order,rows_actual_cols_predicted=confusion_matrix(truth,pred,labels=order).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=Path("D:/Apple-harvest-data"))
    parser.add_argument("--out",type=Path,default=HERE)
    args = parser.parse_args()
    labels = [json.loads(line) for line in (HERE/"view_labels.jsonl").read_text(encoding="utf-8").splitlines()]
    x = read_examples(args.data_root,labels)
    y = np.array([ACTION[r["label"]] for r in labels])
    groups = np.array([r["clip"].removeprefix("pixabay_").removesuffix("_t1") for r in labels])
    train = np.array([r["split"] == "train" for r in labels])
    if set(groups[train]) & set(groups[~train]):
        raise ValueError("Shared source between train and test")
    xfit,yfit,source = x[train],y[train],groups[train]
    open_scores = np.zeros(len(xfit))
    for a,b in LeaveOneGroupOut().split(xfit,yfit,source):
        fold = estimator().fit(xfit[a],yfit[a])
        open_scores[b] = fold.predict_proba(xfit[b])[:,list(fold.classes_).index("propose")]
    # Prefer recall of clear faces subject to at most 15% blocked views being proposed
    # on the training-source validation folds. 1.01 permits explicit total abstention.
    threshold = next(t for t in [*np.arange(.5,1.001,.025),1.01]
                     if np.mean(open_scores[yfit=="blocked"] >= t) <= .15)
    model = estimator().fit(xfit,yfit)
    bundle = dict(features=FEATURES,propose_threshold=float(threshold),model=model)
    decisions = classify(bundle,x[~train])
    test_labels = [r for r in labels if r["split"]=="test"]
    predictions = [dict(**r,predicted=d["action"]) for r,d in zip(test_labels,decisions)]
    report = dict(training_labels=dict(Counter(yfit)),train_sources=sorted(set(source)),
                  validation="leave one training source out",propose_threshold=threshold,
                  validation_blocked_proposed=int(sum((yfit=="blocked")&(open_scores>=threshold))),
                  validation_clear_proposed=int(sum((yfit=="propose")&(open_scores>=threshold))),
                  test_sources=sorted(set(groups[~train])),test=summary(y[~train],[d["action"] for d in decisions]),
                  test_predictions=predictions)
    args.out.mkdir(parents=True,exist_ok=True)
    joblib.dump(bundle,args.out/"view_gate.joblib",compress=3)
    (args.out/"view_evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="test_predictions"},indent=2))


if __name__ == "__main__":
    main()
