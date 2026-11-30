"""Check the RGB video estimator on actual v4s masks of held-out Fuji fruit."""
import importlib.util
import json
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from check_photo_edges import ROOT,decode_rle
from orchard_demo import OUT,inspect_shape,intersection,load,save
from refine_foreground import local_mask,refine
from rgb_size_reference import BASE,fit_reference,shape


def main():
    model,report=fit_reference()
    module=importlib.util.spec_from_file_location("fruit_colour",BASE/"익음도보강/color_features.py")
    color=importlib.util.module_from_spec(module)
    module.loader.exec_module(color)
    split=pd.read_csv(BASE/"익음도보강/cache/index.csv",dtype={"apple_id":str})
    held=set(split[split.split=="test"].apple_id)
    diam=pd.read_csv(BASE/"지름추정/results/instance_measurements.csv",dtype={"apple_id":str}).groupby("apple_id").gt_diameter_mm.median()
    with ZipFile(ROOT/"02-annotated_data_fuji.zip") as source:
        annotations=json.loads(source.read("02-annotated_data_fuji/gt_json/test/via_region_data_modal.json"))
    gt={r["filename"]:r["regions"] for r in annotations.values()}
    checks=[]
    for p in sorted((OUT/"cache/fuji24").glob("*.json")):
        rows=load(p)
        name=rows["image"]
        path=next(ROOT/"ripeness"/s/"images"/name for s in ("test","val","train") if (ROOT/"ripeness"/s/"images"/name).exists())
        image=cv2.imdecode(np.fromfile(path,np.uint8),1)
        h,w=image.shape[:2]
        targets=[]
        ids=[]
        for r in gt[name].values():
            xy=r["shape_attributes"]
            ids.append(str(r["region_attributes"]["apple_ID"]).zfill(4))
            targets.append(inspect_shape([np.column_stack((xy["all_points_x"],xy["all_points_y"])).astype(np.int32)],h,w))
        polygons=[]
        for r in rows["instances"]:
            mask=decode_rle(r["segmentation"],(h,w)).astype(np.uint8)
            cc,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            polygons.append([c.reshape(-1,2) for c in cc if len(c)>=3])
        iou=np.zeros((len(targets),len(polygons)))
        for j,cs in enumerate(polygons):
            m=inspect_shape(cs,h,w)
            for i,g in enumerate(targets):
                n=intersection(g,m)
                iou[i,j]=n/max(g[2]+m[2]-n,1)
        gi,pj=linear_sum_assignment(-iou)
        for i,j in zip(gi,pj):
            if ids[i] not in held or iou[i,j]<.5:
                continue
            (x,y),m=local_mask(refine(image,polygons[j]),image.shape,0)
            bh,bw=m.shape
            features=list(color.features(image[y:y+bh,x:x+bw][m>0,::-1]))+shape(bw,bh,int(m.sum()))
            d=float(model.predict([features])[0]) if report["selected"]=="shape_colour" else report["median_mm"]
            checks.append(dict(id=ids[i],image=name,absolute_error=abs(d-diam.loc[ids[i]])))
    checks=pd.DataFrame(checks)
    result=dict(matched_views=len(checks),fruit=checks.id.nunique(),photos=checks.image.nunique(),
                fruit_balanced_mae_mm=checks.groupby("id").absolute_error.mean().mean())
    save("rgb_size_detector_check.json",result)
    print(result)


if __name__=="__main__":
    main()
