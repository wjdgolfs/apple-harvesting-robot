"""Appearance of the projected corridor below a fruit, for RGB video only."""
import cv2
import numpy as np


def lane_features(frame, result):
    if not result or not result.get("corridor"):
        return None
    lane = result["corridor"]
    x,y,r,b = lane["box_px"]
    if r-x < 2 or b-y < 3:
        return None
    # Include nearby context and the lower part of the apple in the upper quarter.
    affine = np.array([[(r-x)/42,0,x-11*(r-x)/42],[0,(b-y)/48,y-16*(b-y)/48]])
    tile = cv2.warpAffine(frame,affine,(64,64),flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT)
    lab = cv2.cvtColor(tile,cv2.COLOR_BGR2LAB).astype(np.float32)/255
    gray = lab[:,:,0].copy()
    gx,gy = cv2.Sobel(gray,-1,1,0),cv2.Sobel(gray,-1,0,1)
    fine = np.abs(cv2.Laplacian(gray,-1))
    features = [result["bottom_seen_fraction"],lane["outside_fraction"],lane["fruit_fraction"],
                result["outline_kept_fraction"],result["arc_deg"]/360,(r-x)/max(frame.shape[:2])]
    for rows in (slice(0,16),slice(16,40),slice(40,64)):
        section = lab[rows,11:53]
        features.extend(np.mean(section,axis=(0,1)))
        features.extend(np.std(section,axis=(0,1)))
        features.extend([np.abs(gx[rows,11:53]).mean(),np.abs(gy[rows,11:53]).mean(),
                         fine[rows,11:53].mean(),np.mean(section[:,:,1]<.48)])
    return np.asarray(features,dtype=float)


def corridor_decision(classes, probabilities, threshold):
    scores = dict(zip(classes, probabilities))
    if scores["candidate"] >= threshold and scores["candidate"] == max(probabilities):
        return "candidate", None
    if scores["blocked"] >= .5:
        return "blocked", "visible_lane_obstacle"
    return "hold", "uncertain_bottom_view"


def apply_view_check(frame, plans, bundle):
    """Only update geometric candidates. A leaf-only corridor remains eligible."""
    ids, vectors = [], []
    for i,plan in enumerate(plans):
        if not plan or plan["status"] != "candidate":
            continue
        vector = lane_features(frame,plan)
        if vector is None:
            plan.update(status="hold",reason="uncertain_bottom_view")
        else:
            ids.append(i)
            vectors.append(vector)
    if not ids:
        return
    model = bundle["model"]
    for i,p in zip(ids,model.predict_proba(vectors)):
        status,reason = corridor_decision(model.classes_,p,bundle["threshold"])
        if status != "candidate":
            plans[i].update(status=status, reason=reason)
