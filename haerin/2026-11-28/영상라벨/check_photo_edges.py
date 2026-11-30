"""Compare visible boundaries to the original Fuji polygons on the same detections."""
import json
import sys
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from orchard_demo import OUT, inspect_shape, intersection, load, save
from refine_foreground import boundary_f1, refine

ROOT = OUT.parents[1]
sys.path.insert(0,str(ROOT / "통합데모_개선본"))
from detection_input import decode_rle


def main():
    manifest = load(OUT.parent / "외곽선/추가사진_실제추론_검증.json")["files"]
    with ZipFile(ROOT / "02-annotated_data_fuji.zip") as archive:
        annotations = json.loads(archive.read("02-annotated_data_fuji/gt_json/test/via_region_data_modal.json"))
    gt = {row["filename"]:row["regions"] for row in annotations.values()}
    scores = []
    for name in manifest:
        candidates = [ROOT/"ripeness"/s/"images"/name for s in ("test","val","train")]
        image = cv2.imdecode(np.fromfile(next(p for p in candidates if p.exists()),np.uint8),1)
        height,width=image.shape[:2]
        preds = []
        for row in load(OUT/"cache/fuji24"/(name[:-4]+".json"))["instances"]:
            m = decode_rle(row["segmentation"],(height,width)).astype(np.uint8)
            cc,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            p = [c.reshape(-1,2) for c in cc if len(c)>=3]
            if p:
                preds.append(p)
        targets = []
        regions = gt[name]
        for region in (regions.values() if isinstance(regions,dict) else regions):
            s=region["shape_attributes"]
            targets.append([np.column_stack((s["all_points_x"],s["all_points_y"])).astype(np.int32)])
        masks=[inspect_shape(p,height,width) for p in preds]
        iou=np.zeros((len(targets),len(preds)))
        for i,target in enumerate(targets):
            g=inspect_shape(target,height,width)
            for j,m in enumerate(masks):
                n=intersection(g,m)
                iou[i,j]=n/max(1,g[2]+m[2]-n)
        gi,pj=linear_sum_assignment(-iou)
        for i,j in zip(gi,pj):
            if iou[i,j]>=.5:
                scores.append([boundary_f1(preds[j],targets[i]),boundary_f1(refine(image,preds[j]),targets[i])])
    result={"photos":len(manifest),"matched_instances":len(scores),"tolerance_px":3,
            "mean_boundary_f1_before_after":np.mean(scores,axis=0).tolist()}
    save("fuji_boundary_results.json",result)
    print(result)


if __name__=="__main__":
    main()
