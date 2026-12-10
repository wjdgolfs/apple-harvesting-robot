"""Screen-space contact proposals for video where camera depth is unavailable."""
from pathlib import Path
import json

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


HERE = Path(__file__).resolve().parent
FEATURES = ("outline_clearance", "centroid_distance", "box_center_distance", "fill",
            "aspect", "local_color_deviation", "intensity_gradient", "local_contrast")
MARGIN = .12  # Fraction of the larger visible bounding-box dimension, not a cup radius.


def rows_by_frame(path, start=0, stop=None):
    result = {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            k = row["frame"]
            if start <= k and (stop is None or k < stop):
                result.setdefault(k - start, []).append(row)
    return result


def rescale_contours(rows, scale):
    for row in rows:
        row["contours"] = [np.rint((np.asarray(c)+.5)*scale-.5).astype(np.int32).tolist()
                           for c in row["contours"] if len(c)>=3]


def crop_mask(contours, shape):
    parts = [np.asarray(c, dtype=np.int32).reshape(-1, 2) for c in contours if len(c) >= 3]
    if not parts:
        return None
    pts = np.concatenate(parts)
    left, top = np.maximum(pts.min(axis=0), 0)
    right, bottom = np.minimum(pts.max(axis=0) + 1, shape[:2][::-1])
    if right <= left or bottom <= top:
        return None
    mask = np.zeros((bottom - top, right - left), dtype=np.uint8)
    for p in parts:
        cv2.fillPoly(mask, [p - (left, top)], 1)
    return (int(left), int(top)), mask


def clearance(mask):
    return cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]


def samples(frame, region):
    (left, top), mask = region
    h, w = mask.shape
    if min(h, w) < 18 or w < 24:
        return None
    extent = max(h, w)
    dist = clearance(mask)
    step = max(2, int(np.ceil(extent / 17)))
    moments = cv2.moments(mask, binaryImage=True)
    if not moments["m00"]:
        return None
    cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
    grid = np.zeros_like(mask)
    grid[step // 2::step, step // 2::step] = 1
    grid[np.unravel_index(dist.argmax(), dist.shape)] = 1
    grid[round(cy), round(cx)] = 1
    y, x = np.nonzero(grid & (dist >= max(3, .06 * extent)))
    if not len(x):
        return None
    roi = frame[top:top+h, left:left+w]
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    stride = max(1, extent // 75)
    submask = mask[::stride, ::stride].astype(bool)
    color = np.median(lab[::stride, ::stride][submask], axis=0)
    dev = np.linalg.norm(lab[y, x].astype(float) - color, axis=1) / 255
    gray = lab[:, :, 0].astype(np.float32) / 255
    grad = cv2.magnitude(cv2.Sobel(gray, -1, 1, 0), cv2.Sobel(gray, -1, 0, 1))
    span = max(3, round(extent * .035) * 2 + 1)
    mean = cv2.blur(gray, (span, span))
    contrast = np.sqrt(np.maximum(0, cv2.blur(gray*gray, (span, span)) - mean*mean))
    features = np.column_stack((dist[y, x] / extent, np.hypot(x-cx, y-cy) / extent,
                                np.hypot(x-(w-1)/2, y-(h-1)/2) / extent,
                                np.full(len(x), mask.mean()), np.full(len(x), min(w,h)/extent),
                                dev, grad[y,x], contrast[y,x])).astype(np.float32)
    return np.column_stack((x+left, y+top)), features


def mask_iou(a, b):
    (ax, ay), ma = a
    (bx, by), mb = b
    x, y = max(ax,bx), max(ay,by)
    r, d = min(ax+ma.shape[1],bx+mb.shape[1]), min(ay+ma.shape[0],by+mb.shape[0])
    if r <= x or d <= y:
        return 0.
    n = np.count_nonzero(ma[y-ay:d-ay,x-ax:r-ax] & mb[y-by:d-by,x-bx:r-bx])
    return n / max(1, np.count_nonzero(ma) + np.count_nonzero(mb) - n)


def match_regions(pred, truth):
    if not pred or not truth:
        return {}
    ious = np.array([[mask_iou(a,b) for b in truth] for a in pred])
    # Prioritize valid matches before using IoU to break ties.
    rows, cols = linear_sum_assignment(-(ious + (ious >= .5) * (1 + min(ious.shape))))
    return {int(i): int(j) for i,j in zip(rows,cols) if ious[i,j] >= .5}


def reference_margins(xy, region):
    (left, top), mask = region
    x, y = (xy - (left,top)).T
    h,w = mask.shape
    inside = (x>=0) & (y>=0) & (x<w) & (y<h)
    values = np.zeros(len(x))
    values[inside] = clearance(mask)[y[inside],x[inside]] / max(h,w)
    return values
