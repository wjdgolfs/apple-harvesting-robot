"""Fit and evaluate a preliminary RGB corridor check from visually reviewed projections."""
import argparse
from collections import Counter
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut

from train_view_gate import estimator
from bottom_video_gate import corridor_decision
from video_model import HERE


CLASSES = dict(open="candidate",leaves_only="candidate",fruit_in_lane="blocked",
               wood_in_lane="blocked",uncertain="hold")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples",type=Path,required=True,help="samples.json from review_bottom_video.py")
    args=p.parse_args()
    rows=json.loads(args.samples.read_text(encoding="utf-8"))
    def key(r):
        return r["split"],r["clip"],r["frame"],r["track"]
    labels={key(r):r["label"] for r in map(json.loads,(HERE/"bottom_video_labels.jsonl").read_text().splitlines())}
    if set(labels)!={key(r) for r in rows} or len(labels)!=len(rows):
        raise ValueError("Review samples do not match the labeled observations")
    train=[r for r in rows if r["split"]=="train"]
    test=[r for r in rows if r["split"]=="test"]
    groups=np.array([r["clip"].removeprefix("pixabay_") for r in train])
    if set(groups)&{r["clip"].removesuffix("_t1") for r in test}:
        raise ValueError("Shared video source")
    x=np.array([r["features"] for r in train])
    y=np.array([CLASSES[labels[key(r)]] for r in train])
    scores=np.zeros(len(x))
    for a,b in LeaveOneGroupOut().split(x,y,groups):
        model=estimator().fit(x[a],y[a])
        scores[b]=model.predict_proba(x[b])[:,list(model.classes_).index("candidate")]
    threshold=next(t for t in [*np.arange(.5,1.001,.025),1.01]
                   if np.mean(scores[y=="blocked"]>=t)<=.15)
    model=estimator().fit(x,y)
    joblib.dump(dict(model=model,threshold=threshold),HERE/"bottom_video_gate.joblib",compress=3)
    counts={};details=[]
    for r,probs in zip(test,model.predict_proba([r["features"] for r in test])):
        after=r["geometry"]
        if after=="candidate":
            after,_=corridor_decision(model.classes_,probs,threshold)
        label=labels[key(r)]
        for name in {CLASSES[label],label}:
            counts.setdefault(name,Counter()).update(total=1,
                geometry_candidate=int(r["geometry"]=="candidate"),screened_candidate=int(after=="candidate"))
        details.append(dict(clip=r["clip"],frame=r["frame"],track=r["track"],label=label,
                            geometry=r["geometry"],screened=after))
    report=dict(training=len(train),training_sources=len(set(groups)),training_labels=dict(Counter(y)),
                threshold=threshold,test_sources=sorted({r["clip"] for r in test}),test=counts,observations=details)
    (HERE/"bottom_video_evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(counts))


if __name__=="__main__":
    main()
