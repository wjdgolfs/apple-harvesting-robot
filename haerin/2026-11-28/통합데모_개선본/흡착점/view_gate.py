"""Visual screening of a tracked apple from the current camera viewpoint."""
import cv2
import numpy as np

from video_model import clearance


FEATURES = (
    "confidence", "relative_size", "aspect", "mask_fill", "solidity", "roundness",
    "largest_clear_disk", "image_border", "neighbor_box_cover", "neighbor_inner_cover",
    "neighbor_distance", "neighbor_relative_area", "skin_lightness", "lightness_range",
    "color_range", "green_variation", "interior_edges", "center_edges",
    "fine_detail", "relative_surround_detail", "interior_color_transition",
)
ACTION = {"clear_face": "propose", "foreground_fruit": "blocked",
          "wood_crossing": "blocked", "foliage_crossing": "blocked",
          "insufficient_view": "reobserve", "unidentifiable_target": "reobserve"}


def geometry(region):
    (x,y), mask = region
    h,w = mask.shape
    return np.array([x,y,x+w,y+h], dtype=float)


def neighboring_fruit(index, boxes):
    box = boxes[index]
    other = np.delete(boxes,index,axis=0)
    other = other[np.isfinite(other).all(axis=1)]
    if not len(other):
        return 0., 0., 3., 0.
    w,h = box[2:] - box[:2]
    size = max(w,h)
    centers = .5 * (other[:,:2] + other[:,2:])
    distance = np.linalg.norm(centers - .5*(box[:2]+box[2:]),axis=1) / size
    nearest = np.argmin(distance)
    def cover(bounds):
        sizes = np.maximum(0,np.minimum(other[:,2:],bounds[2:])-np.maximum(other[:,:2],bounds[:2]))
        return np.max(np.prod(sizes,axis=1)) / np.prod(bounds[2:]-bounds[:2])
    inner = box + np.array([w,h,-w,-h]) * .2
    ratio = np.prod(other[nearest,2:]-other[nearest,:2]) / (w*h)
    return cover(box), cover(inner), min(3.,distance[nearest]), min(4.,ratio)


def features(frame, region, conf, neighbors):
    (x,y), mask = region
    h,w = mask.shape
    H,W = frame.shape[:2]
    side = max(h,w)
    touches = min(x,y,W-x-w,H-y-h) <= 1
    # Use a fixed object-relative scale, including a small ring of scene context.
    scale = 48 / side
    cx,cy = x+(w-1)/2, y+(h-1)/2
    transform = np.array([[scale,0,31.5-cx*scale],[0,scale,31.5-cy*scale]])
    patch = cv2.warpAffine(frame,transform,(64,64),borderMode=cv2.BORDER_REPLICATE)
    transform[:,2] += np.array([x,y]) * scale
    silhouette = cv2.warpAffine(mask,transform,(64,64),flags=cv2.INTER_NEAREST)
    inside = silhouette.astype(bool)
    # A sub-pixel-wide detection can disappear during resizing.
    if not inside.any():
        return None
    contours,_ = cv2.findContours(silhouette,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv2.arcLength(c,True) for c in contours)
    area = sum(cv2.contourArea(c) for c in contours)
    hull_area = cv2.contourArea(cv2.convexHull(np.concatenate(contours)))
    dist = clearance(silhouette)
    inner = dist >= max(.5, dist.max()*.52)
    lab = cv2.cvtColor(patch,cv2.COLOR_BGR2LAB).astype(np.float32)/255
    lum = lab[:,:,0].copy()
    gx = cv2.Sobel(lum,-1,1,0)
    gy = cv2.Sobel(lum,-1,0,1)
    gradient = cv2.magnitude(gx,gy)
    fine = np.abs(cv2.Laplacian(lum,-1))
    outside = ~inside
    color_step = cv2.magnitude(cv2.Sobel(lab[:,:,1],-1,1,0),cv2.Sobel(lab[:,:,1],-1,0,1))
    quantiles = np.percentile(lab[inside],[10,90],axis=0)
    spread = quantiles[1]-quantiles[0]
    return [float(conf),side/max(H,W),min(h,w)/side,float(mask.mean()),
            area/max(1.,hull_area),4*np.pi*area/max(1.,perimeter**2),dist.max()/48,
            float(touches),*neighbors,float(lum[inside].mean()),spread[0],
            np.linalg.norm(spread[1:]),lab[:,:,1][inner].std(),gradient[inside].mean(),
            gradient[inner].mean(),fine[inside].mean(),
            fine[inside].mean()/(.01+fine[outside].mean()),color_step[inner].mean()]


def frame_features(frame, rows, regions):
    boxes = np.array([geometry(r) if r is not None else [np.nan]*4 for r in regions])
    return [features(frame,r,row.get("conf",.5),neighboring_fruit(i,boxes)) if r is not None else None
            for i,(row,r) in enumerate(zip(rows,regions))]


def classify(bundle, matrix):
    if tuple(bundle["features"]) != FEATURES:
        raise ValueError("Incompatible viewpoint features")
    classes = list(bundle["model"].classes_)
    probs = bundle["model"].predict_proba(matrix)
    result = []
    for p in probs:
        scores = {name:float(p[i]) for i,name in enumerate(classes)}
        action = "reobserve"
        if scores["propose"] >= bundle["propose_threshold"] and scores["propose"] == max(p):
            action = "propose"
        elif scores["blocked"] >= .5:
            action = "blocked"
        result.append(dict(action=action,scores=scores))
    return result


def screen(frame, rows, regions, bundle):
    matrix = frame_features(frame,rows,regions)
    valid = [i for i,x in enumerate(matrix) if x is not None]
    decisions = [dict(action="reobserve",scores=None) for _ in matrix]
    if valid:
        for i,decision in zip(valid,classify(bundle,[matrix[j] for j in valid])):
            decisions[i] = decision
    return decisions
