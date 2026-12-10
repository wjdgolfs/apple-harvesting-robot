"""Fit the shadow veto and calibrate its operating point before evaluating held-out sources."""
import argparse
from collections import Counter
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from calyx_data import apple_crop, review_crops
from calyx_model import image_tensor, read_peaks
from shadow_gate import appearance

HERE = Path(__file__).resolve().parent


def add_shadow(image, rng):
    c = rng.uniform(42, 86, 2)
    angle = rng.uniform(-np.pi, np.pi)
    axis = np.array([np.cos(angle), np.sin(angle)])
    across = np.array([-axis[1], axis[0]])
    length, width = rng.uniform(15, 38), rng.uniform(6, 19)
    t = np.linspace(-1, 1, 26)
    centreline = c + t[:, None] * length * axis
    bulge = (1 - t*t)[:, None] * width * across
    polygon = np.rint(np.vstack([centreline + bulge, (centreline - bulge)[::-1]])).astype(np.int32)
    mask = np.zeros(image.shape[:2], np.float32)
    cv2.fillPoly(mask, [polygon], 1)
    shade = cv2.GaussianBlur(mask, (0, 0), rng.uniform(1, 4))
    tinted = image.astype(float) * (1-shade[:, :, None]*rng.uniform(.4, .78))
    xy = c + rng.uniform(-.95, .95) * length * axis + rng.uniform(-.3, .3) * width * across
    return tinted.clip(0, 255).astype(np.uint8), xy / image.shape[0]


def input_review(root, row):
    if "image" in row:
        frame = cv2.imdecode(np.fromfile(root/row["image"], np.uint8), 1)
    else:
        work = root/"13주차_실험/검출재학습"
        cap = cv2.VideoCapture(str(work/"segments"/(row["scene"]+"_hq.mp4")))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES,row["frame"])
            ok, frame = cap.read()
            if not ok: raise OSError(row)
        finally:
            cap.release()
        meta=json.loads((work/"preds/v4s"/(row["scene"]+".meta.json")).read_text())
        frame=cv2.resize(frame,(meta["width"],meta["height"]))
    return apple_crop(frame, row["box"])


def metrics(y, mask):
    return dict(valid=int(y.sum()), accepted_valid=int((mask & y).sum()), invalid=int((~y).sum()),
                accepted_invalid=int((mask & ~y).sum()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    rng=np.random.default_rng(614)
    with (HERE/"calyx_locator.pt").open("rb") as f:
        extra={"threshold.json":""}
        model=torch.jit.load(f,map_location="cpu",_extra_files=extra).eval()
    base_threshold=json.loads(extra["threshold.json"])
    records=[]
    seen=set()
    for filename,split in [("calyx_fresh_review2","train"),("calyx_fresh_review1","train"),
                           ("calyx_fresh_validation","calibration"),("calyx_fresh_test","fresh_test"),
                           ("calyx_video_review","old_video")]:
        rows, imgs=review_crops(args.root,HERE/(filename+".jsonl"))
        with torch.inference_mode():
            peaks=np.concatenate([read_peaks(model(image_tensor(imgs[i:i+32],"cpu"))) for i in range(0,len(imgs),32)])
        for r,im,p in zip(rows,imgs,peaks):
            if r["visible"]=="uncertain" or r["id"] in seen:continue
            seen.add(r["id"])
            positive=r["visible"]=="yes" and np.linalg.norm(np.asarray(r["xy_crop"])-p[:2])<=.1
            records.append((split,im,p[:2],positive,p[2],"FRESH" if split!="old_video" else r["source"]))
            if split=="train" and r["visible"]=="no":
                for _ in range(3):
                    aug,uv=add_shadow(im,rng)
                    records.append(("train",aug,uv,False,1.0,"synthetic_shadow"))
    for r in map(json.loads,(HERE/"shadow_reviews.jsonl").read_text(encoding="utf8").splitlines()):
        if r["label"]!="?":
            records.append((r["split"],input_review(args.root,r),r["uv"],r["label"]=="y",r["score"],r["label"]))
    X,y,split,base=[],[],[],[]
    for group,im,uv,positive,s,source in records:
        X.append(appearance(im,uv));y.append(positive);split.append(group);base.append(s>=base_threshold)
        if group=="train" and source!="synthetic_shadow":
            # Train against the resolution and small center offsets seen in tracked video.
            for _ in range(2):
                side=int(rng.integers(52,118))
                aug=cv2.resize(cv2.resize(im,(side,side),interpolation=cv2.INTER_AREA),(128,128))
                X.append(appearance(aug,np.asarray(uv)+rng.normal(0,.012,2)))
                y.append(positive);split.append(group);base.append(s>=base_threshold)
    X=np.array(X);y=np.array(y);split=np.array(split);base=np.array(base)
    train=split=="train";cal=(split=="calibration")&base
    mean,scale=X[train].mean(0),X[train].std(0)
    scale[scale<1e-8]=1
    normalized=(X-mean)/scale
    a,b=normalized[train],y[train].astype(float)
    weights=np.where(b==1,.5/b.mean(),.5/(1-b.mean()))
    def objective(params):
        w,bias=params[:-1],params[-1]
        z=a@w+bias
        residual=weights*(expit(z)-b)
        loss=weights@(np.logaddexp(0,z)-b*z)+(w@w)/(2*.14)
        return loss,np.r_[a.T@residual+w/.14,residual.sum()]
    fit=minimize(objective,np.zeros(X.shape[1]+1),jac=True,method="L-BFGS-B",options={"maxiter":800})
    if not fit.success:raise RuntimeError(fit.message)
    w,bias=fit.x[:-1],fit.x[-1]
    scores=expit(normalized@w+bias)
    # Select the most selective cutoff retaining at least 95% of already correct validation points.
    candidates=np.unique(np.r_[0.,scores[cal]])
    threshold=max(t for t in candidates if np.mean(scores[cal&y]>=t)>=.95)
    data=dict(mean=mean.tolist(),scale=scale.tolist(),weights=w.tolist(),
              intercept=float(bias),threshold=float(threshold))
    (HERE/"shadow_gate.json").write_text(json.dumps(data,indent=1),encoding="utf8")
    report=dict(training_counts=dict(Counter(r[-1] for r in records if r[0]=="train")),threshold=threshold)
    for tag in ("calibration","fresh_test","old_video","test"):
        chosen=split==tag
        report[tag]=dict(baseline=metrics(y[chosen],base[chosen]),guarded=metrics(y[chosen],base[chosen]&(scores[chosen]>=threshold)))
    (HERE/"shadow_evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report))


if __name__=="__main__":
    main()
