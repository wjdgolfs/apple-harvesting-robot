"""Assess a scale-free Fuji diameter predictor against the training median.

All views of a fruit stay in its existing split. Validation residuals specify
an empirical error band for a single view. No pixel width, depth or focal length
is used as a surrogate for the unknown scale of the orchard videos.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from orchard_demo import TEAM

BASE = TEAM.parent / "2026-11-16"


def shape(w,h,area):
    return [min(w,h)/max(w,h,1),min(1,area/max(1,w*h))]


@lru_cache(maxsize=1)
def fit_reference():
    cache = BASE / "익음도보강/cache"
    index = pd.read_csv(cache/"index.csv",dtype={"apple_id":str})
    measures = pd.read_csv(BASE/"지름추정/results/instance_measurements.csv",dtype={"apple_id":str})
    index = index[index.cover_percent==0].merge(
        measures[["filename","apple_id","gt_diameter_mm","vis_px","vis_width_px","vis_height_px"]].drop_duplicates(["filename","apple_id"]),
        on=["filename","apple_id"], validate="many_to_one").dropna()
    with np.load(cache/"color_features.npz") as z:
        colors = dict(zip(z["keys"],z["values"]))
    X = np.asarray([list(colors[str(r.row)])+shape(r.vis_width_px,r.vis_height_px,r.vis_px) for r in index.itertuples()])
    truth = index.gt_diameter_mm.to_numpy()
    split = index.split.to_numpy()
    ids = index.apple_id.to_numpy()
    for a,b in (("train","val"),("train","test"),("val","test")):
        assert not set(ids[split==a]) & set(ids[split==b])
    train = split=="train"
    weight = 1/index.groupby(["split","apple_id"]).row.transform("count").to_numpy()
    weight = weight / weight[train].mean()
    model = ExtraTreesRegressor(n_estimators=100,min_samples_leaf=12,max_features=.6,random_state=42,n_jobs=2)
    model.fit(X[train],truth[train],sample_weight=weight[train])
    median = float(index[train].groupby("apple_id").gt_diameter_mm.median().median())
    pred = model.predict(X)
    def mae(s, values):
        return float(np.average(np.abs(values[split==s]-truth[split==s]),weights=weight[split==s]))
    baseline = np.full_like(truth,median)
    use_model = mae("val",pred)<mae("val",baseline)
    estimates = pred if use_model else baseline
    error = np.abs(estimates-truth)
    val = split=="val"
    order = np.argsort(error[val])
    cumulative = np.cumsum(weight[val][order])
    band = float(error[val][order][np.searchsorted(cumulative,.90*cumulative[-1])])
    report = dict(selected="shape_colour" if use_model else "population_median", median_mm=median,
                  val_band_mm=band, splits={})
    for s in ("train","val","test"):
        ss = split==s
        report["splits"][s] = dict(fruit=len(set(ids[ss])), views=int(ss.sum()),
            median_mae_mm=mae(s,baseline), model_mae_mm=mae(s,pred),
            band_coverage=float(np.average(error[ss]<=band,weights=weight[ss])))
    return model,report


if __name__=="__main__":
    print(fit_reference()[1])
