"""Best-effort metric sizing from visible contours and aligned metric depth."""

from itertools import combinations

import cv2
import numpy as np
from scipy import ndimage


def _valid_depth(values):
    return values[np.isfinite(values) & (values > 0)]


def _depth_at_fruit(mask, left, top, window, bounds, depth_frame):
    core = ndimage.binary_erosion(mask, iterations=3)
    for region, source in ((core, "mask_core"), (mask, "mask")):
        values = _valid_depth(window[region])
        if values.size >= 5:
            return float(np.median(values)), source
    if depth_frame is None:
        return None

    # A narrow ring can supply scale when sensor depth drops out on the fruit.
    # Refuse widely separated depths, e.g. foliage against a distant background.
    xmin, ymin, xmax, ymax = bounds
    h, w = mask.shape
    radius = max(3, min(24, round(max(h, w) * 0.15)))
    x0, x1 = max(0, xmin, left - radius), min(depth_frame.shape[1], xmax + 1, left + w + radius)
    y0, y1 = max(0, ymin, top - radius), min(depth_frame.shape[0], ymax + 1, top + h + radius)
    yy, xx = np.nonzero(mask)
    xx, yy = xx + left - x0, yy + top - y0
    if x1 <= x0 or y1 <= y0:
        return None
    local_mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    keep = (xx >= 0) & (xx < x1 - x0) & (yy >= 0) & (yy < y1 - y0)
    local_mask[yy[keep], xx[keep]] = True
    if not local_mask.any():
        return None
    distance = ndimage.distance_transform_edt(~local_mask)
    ring = (distance > 0) & (distance <= radius)
    values = _valid_depth(depth_frame[y0:y1, x0:x1][ring])
    if values.size < max(12, 0.05 * ring.sum()):
        return None
    low, middle, high = np.percentile(values, [10, 50, 90])
    if high - low > 0.15 * middle:
        return None
    return float(middle), "local_neighbourhood"


def _circle_from_visible_arc(mask, left, top, bounds, span):
    """Fit a circle to supported outer arcs, excluding the straight image cut.

    Convex hull vertices exclude concave boundaries made by leaves. Candidate
    circles from three vertices compete on distinct supported angular sectors.
    A short arc cannot reliably distinguish a small circle from a large one.
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.concatenate(contours)).reshape(-1, 2).astype(float)
    xmin, ymin, xmax, ymax = bounds
    x, y = hull[:, 0] + left, hull[:, 1] + top
    # The data's annotated crop seam can lie a few pixels inside the real edge.
    margin = min(10, max(2, round(0.08 * span)))
    keep = (x > xmin + margin) & (x < xmax - margin) & (y > ymin + margin) & (y < ymax - margin)
    arc = hull[keep]
    if len(arc) < 6:
        return None

    anchors = arc[np.linspace(0, len(arc) - 1, min(16, len(arc)), dtype=int)]
    index = np.array(list(combinations(range(len(anchors)), 3)))
    a, b, c = (anchors[index[:, i]] for i in range(3))
    u, v = b - a, c - a
    det = 2 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    stable = np.abs(det) > 1
    if not stable.any():
        return None
    u, v, det = u[stable], v[stable], det[stable]
    uu, vv = (u * u).sum(axis=1), (v * v).sum(axis=1)
    offset = np.column_stack((uu * v[:, 1] - vv * u[:, 1], vv * u[:, 0] - uu * v[:, 0])) / det[:, None]
    centers = a[stable] + offset
    radii = np.linalg.norm(offset, axis=1)
    # Reject circles smaller than the visible span or unsupported long extrapolations.
    plausible = (2 * radii >= 0.95 * span) & (2 * radii <= 2.5 * span)
    centers, radii = centers[plausible], radii[plausible]
    if not len(radii):
        return None
    hull_distance = np.linalg.norm(hull[None, :, :] - centers[:, None, :], axis=2)
    tolerance = np.maximum(2.0, 0.07 * radii)
    inside = (hull_distance <= radii[:, None] + 2 * tolerance[:, None]).mean(axis=1)
    delta = arc[None, :, :] - centers[:, None, :]
    residual = np.abs(np.linalg.norm(delta, axis=2) - radii[:, None])
    near = residual <= tolerance[:, None]
    sectors = ((np.arctan2(delta[:, :, 1], delta[:, :, 0]) + np.pi) * 12 / np.pi).astype(int) % 24
    scores = np.zeros((len(radii), 24), dtype=bool)
    circle_idx, point_idx = np.nonzero(near)
    scores[circle_idx, sectors[circle_idx, point_idx]] = True
    occupied = scores.sum(axis=1)
    valid = (occupied >= 6) & (inside >= 0.90) & (near.sum(axis=1) >= 6)
    if not valid.any():
        return None
    score = occupied + near.mean(axis=1) - 0.1 * np.minimum(residual / tolerance[:, None], 1).mean(axis=1)
    best = np.argmax(np.where(valid, score, -np.inf))
    # Refine the winning three-point circle on all the vertices that supported it.
    points = arc[near[best]]
    origin = points.mean(axis=0)
    centered = points - origin
    design = np.column_stack((2 * centered, np.ones(len(points))))
    params, _, rank, _ = np.linalg.lstsq(design, (centered ** 2).sum(axis=1), rcond=None)
    if rank < 3:
        return None
    center = origin + params[:2]
    radius = np.sqrt(max(0.0, params[2] + params[:2] @ params[:2]))
    angles = np.sort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
    coverage = float(360 - np.rad2deg(np.diff(angles, append=angles[0] + 2 * np.pi).max()))
    if coverage < 100 or not 0.95 * span <= 2 * radius <= 2.5 * span:
        return None
    return float(max(span, 2 * radius)), coverage


def estimate_size(mask, left, top, depth_window, focal, bounds, shape_predict, *, depth_frame=None):
    """Return a provisional size and its source, or None without usable geometry/scale.

    bounds is the inclusive (xmin, ymin, xmax, ymax) physical photo rectangle.
    shape_predict(mask, depth_m, focal) is the existing visible-mask predictor.
    Neither annotations of the hidden shape nor physical fruit sizes are inputs.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or depth_window.shape != mask.shape or not np.isfinite(focal) or focal <= 0:
        return None
    ys, xs = np.nonzero(mask)
    if xs.size < 20:
        return None
    span = int(max(np.ptp(xs), np.ptp(ys)) + 1)
    if span < 8 or min(np.ptp(xs), np.ptp(ys)) < 2:
        return None
    z = _depth_at_fruit(mask, left, top, depth_window, bounds, depth_frame)
    if z is None:
        return None
    depth_m, depth_source = z
    xmin, ymin, xmax, ymax = bounds
    clipped = min(left + xs.min() - xmin, top + ys.min() - ymin,
                  xmax - (left + xs.max()), ymax - (top + ys.max())) <= 10
    arc = _circle_from_visible_arc(mask, left, top, bounds, span) if clipped else None
    if arc is None:
        diameter = float(shape_predict(mask, depth_m, focal))
        method, width, coverage = "shape_extrapolation", None, None
    else:
        width, coverage = arc
        diameter = float(width * depth_m * 1000 / focal)
        method = "arc_completion"
    if not np.isfinite(diameter) or diameter <= 0:
        return None
    return dict(diameter_mm=diameter, depth_m=depth_m, depth_source=depth_source, size_method=method,
                completed_diameter_px=width, arc_support_degrees=coverage)
