"""Shape features of one visible apple mask, in millimetres at the apple's depth (used for training and by the demo).

Everything is computed from the visible (boolean) mask, so detector masks, synthetic-leaf masks and the dataset's
outlines are treated the same way. No ground truth is used. Apples cut by the photo edge are not measured: in video
the same apple is seen whole in another frame, so the demo holds them ("화면 경계").
"""

import math

import cv2
import numpy as np

VERSION = 2
NAMES = ("longer", "enclosing", "ellipse_major", "ellipse_minor", "circle_fit", "area_eq", "fill", "solidity", "hull_eq")


def features(mask, depth_m, focal_px):
    """mask: 2-D boolean array (any offset) of an apple inside the photo, depth_m: eroded median depth."""
    ys, xs = np.nonzero(mask)
    longer = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
    area = float(mask.sum())
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = np.concatenate([c.reshape(-1, 2) for c in contours]).astype(np.float32)
    (_, _), radius = cv2.minEnclosingCircle(pts)
    hull_area = max(cv2.contourArea(cv2.convexHull(pts)), 1.0)
    if len(pts) >= 5:
        (_, _), (a, b), _ = cv2.fitEllipse(pts)
        major, minor = max(a, b), min(a, b)
    else:
        major = minor = float(longer)
    design = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts))])  # algebraic circle fit
    c = np.linalg.lstsq(design, (pts.astype(np.float64) ** 2).sum(1), rcond=None)[0]
    fit_r = math.sqrt(max(c[2] + (c[0] / 2) ** 2 + (c[1] / 2) ** 2, 0.0))
    k = 1000 * depth_m / focal_px  # mm per pixel at the apple
    return [longer * k, 2 * radius * k, major * k, minor * k, min(2 * fit_r, 3 * longer) * k,
            2 * math.sqrt(area / math.pi) * k, area / (math.pi / 4 * longer ** 2), area / hull_area,
            2 * math.sqrt(hull_area / math.pi) * k]


def confidence(fill):
    return "높음" if fill >= 0.75 else "중간" if fill >= 0.5 else "낮음"
