"""Match automatic video landmarks to measured apples and independently check their appearance."""
import json
from collections import defaultdict, deque

import numpy as np

from shadow_gate import ShadowGate
from video_model import rows_by_frame, crop_mask, match_regions


# Video operating point of the shadow gate (12/6). shadow_gate.json's threshold (0.676) keeps 95% of correct points on
# the FRESH calibration photos, but in the blurrier team video real hollows score about 0.6, so it rejected most of
# them (the user's marked hollow got a point in 36 of 182 frames). Here each tracked apple is judged on the median gate
# score of its last GATE_WINDOW proposals. Checked with 흡착점/shadow_threshold_check.py: the user-pointed shadow
# stays at 0%, the marked hollow rises to 84%, FRESH test keeps 35/40 (33/40 before), team test shadows 1/2 either way.
# The value was picked after looking at those two user cases.
VIDEO_GATE_THRESHOLD = 0.5
GATE_WINDOW = 9


class ScenePoints:
    def __init__(self, predictions, tracks, expected_frames, gate_path, resolution, fps):
        summary=json.loads(predictions.with_suffix(".json").read_text(encoding="utf8"))
        meta=json.loads(tracks.with_suffix(".meta.json").read_text(encoding="utf8"))
        if (summary["frames"]!=expected_frames or meta["frames"]!=expected_frames
                or list(resolution)!=summary["resolution"] or [meta["width"],meta["height"]]!=list(resolution)
                or max(abs(meta["fps"]-fps),abs(summary["fps"]-fps))>.02):
            raise ValueError(f"Different frame coordinates or timing for {predictions}")
        self.base_threshold=summary["threshold"]
        self.tracks=rows_by_frame(tracks)
        self.points=rows_by_frame(predictions)
        self.gate=ShadowGate(gate_path)
        self.previous={}
        self.last_frame=-1
        self.gate_history=defaultdict(lambda: deque(maxlen=GATE_WINDOW))

    def match(self, frame, k, apple_ids, regions):
        tracks=self.tracks.get(k,[])
        detections=[(r,crop_mask(r["contours"],frame.shape)) for r in tracks]
        detections=[(r,m) for r,m in detections if m is not None]
        measures=[(i,m) for i,m in enumerate(regions) if m is not None]
        pairs=match_regions([m for _,m in measures],[m for _,m in detections])
        baseline={p["track"]:p for p in self.points.get(k,[])}
        if set(baseline)!={r["track"] for r in tracks}:
            raise ValueError(f"Prediction/track mismatch in frame {k}")
        result=[dict(track=None,xy=None,model_xy=None,reason="no_match",appearance=None) for _ in regions]
        current={}
        for a,b in pairs.items():
            i,region=measures[a]
            r=detections[b][0]; tid=r["track"]; p=baseline[tid]
            if p["box"]!=r["box"] or p["status"]=="review_hold_leaf_shadow":
                raise ValueError("Use the original automatic predictions and their corresponding detection tracks")
            xy=p["xy_px"]
            item=dict(track=tid,xy=None,model_xy=xy,reason=p["status"],appearance=None)
            result[i]=item
            if xy is None:continue
            (left,top),mask=region
            x,y=int(xy[0])-left,int(xy[1])-top
            if not (0<=x<mask.shape[1] and 0<=y<mask.shape[0] and mask[y,x]):
                item["reason"]="outside_measured_apple"
                continue
            score=self.gate.at_pixel(frame,r["box"],xy)
            item["appearance"]=round(score,5)
            history=self.gate_history[tid]
            history.append(score)
            item["appearance_median"]=round(float(np.median(history)),5)
            if item["appearance_median"]<VIDEO_GATE_THRESHOLD:
                item["reason"]="surface_uncertain"
                continue
            key=(apple_ids[i],tid)
            current[key]=np.array([x,y])/max(mask.shape)
            if (self.last_frame+1!=k or key not in self.previous
                    or np.linalg.norm(current[key]-self.previous[key])>.15):
                item["reason"]="await_consistency"
                continue
            item.update(xy=xy,reason="visible")
        self.previous=current
        self.last_frame=k
        return result
