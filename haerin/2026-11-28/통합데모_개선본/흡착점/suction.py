"""Rank front-facing, cup-sized patches on a visible apple mask in aligned RGB-D data."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy import ndimage
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "point_ranker.joblib"
FEATURES = ("centroid_distance", "box_center_distance", "clearance_fraction", "clearance_mm",
            "central_depth_offset_mm", "rim_depth_span_mm", "rim_tilt", "rim_depth_coverage",
            "mask_fill", "box_aspect", "visible_width_mm", "visible_height_mm")
CUP_MM = 30.0  # Assumed footprint for this experiment; not a Tevel specification.
FRONT_LIMIT = float(np.sin(np.deg2rad(35.0)))


@dataclass
class Patches:
    xy: np.ndarray
    depth_m: np.ndarray
    radius_px: np.ndarray
    features: np.ndarray


def patches(mask, depth, focal_px, cup_mm=CUP_MM):
    """Work in crop pixels. Depth in metres, focal length in original-image pixels."""
    if mask.shape != depth.shape or mask.ndim != 2:
        raise ValueError("Aligned two-dimensional mask and depth required")
    if not np.isfinite(focal_px) or focal_px <= 0 or not np.isfinite(cup_mm) or cup_mm <= 0:
        raise ValueError("Positive finite focal length and cup diameter required")
    valid = mask & np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return None, "no_valid_depth"
    # A zero border also counts contact with the edge of the supplied crop.
    clearance = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    step = max(1, int(np.ceil(max(height, width) / 23)))
    grid = np.zeros_like(mask, dtype=bool)
    grid[step // 2::step, step // 2::step] = True
    grid[np.unravel_index(clearance.argmax(), mask.shape)] = True
    grid[int(round(cy)), int(round(cx))] = True
    y, x = np.nonzero(grid & valid)
    z = depth[y, x]
    radius = cup_mm * focal_px / (2000 * z)
    keep = (radius >= 2) & (clearance[y, x] > radius + 1)
    if not keep.any():
        return None, "no_visible_footprint"
    y, x, z, radius = (a[keep] for a in (y, x, z, radius))

    angles = np.arange(16) * (2 * np.pi / 16)
    ux, uy = np.cos(angles), np.sin(angles)
    rx = x[:, None] + np.rint(radius[:, None] * ux).astype(int)
    ry = y[:, None] + np.rint(radius[:, None] * uy).astype(int)
    rim = depth[ry, rx]
    good = np.isfinite(rim) & (rim > 0)
    coverage = good.mean(axis=1)
    has_rim = coverage >= .75
    if not has_rim.any():
        return None, "insufficient_rim_depth"
    y, x, z, radius, rim, good, coverage = (
        a[has_rim] for a in (y, x, z, radius, rim, good, coverage))
    rim = np.where(good, rim, np.nan)
    p10, p90 = np.nanpercentile(rim, (10, 90), axis=1)
    span = (p90 - p10) * 1000
    # Reject a foreground/background depth jump at the projected contact ring.
    continuous = (span <= cup_mm * .75) & (np.abs(np.nanmedian(rim, axis=1) - z) * 1000 <= cup_mm / 2)
    if not continuous.any():
        return None, "depth_discontinuity"
    offsets = (rim - np.nanmedian(rim, axis=1)[:, None]) * 1000
    tilt = np.hypot(np.nanmean(offsets * ux, axis=1), np.nanmean(offsets * uy, axis=1)) * 4 / cup_mm
    extent = max(height, width)
    mm_per_px = z * 1000 / focal_px
    features = np.column_stack((
        np.hypot(x - cx, y - cy) / extent,
        np.hypot(x - (width - 1) / 2, y - (height - 1) / 2) / extent,
        clearance[y, x] / extent, clearance[y, x] * mm_per_px,
        (z - np.median(depth[valid])) * 1000, span, tilt, coverage,
        np.full(len(x), mask.mean()), np.full(len(x), min(width, height) / extent),
        width * mm_per_px, height * mm_per_px))
    return Patches(np.column_stack((x, y))[continuous], z[continuous], radius[continuous],
                   features[continuous]), None


def load_ranker(path=MODEL_PATH):
    bundle = joblib.load(path)
    if tuple(bundle["features"]) != FEATURES or bundle["cup_mm"] != CUP_MM:
        raise ValueError("Model and suction patch configuration differ")
    return bundle


def pick(bundle, mask, depth, focal_px, left=0, top=0):
    candidates, reason = patches(mask, depth, focal_px, bundle["cup_mm"])
    result = dict(status="hold", reason=reason, xy_px=None, cup_mm=bundle["cup_mm"])
    if candidates is None:
        return result
    with threadpool_limits(limits=1):
        score = bundle["model"].predict(candidates.features)
    i = int(np.argmin(score))
    if score[i] > bundle["threshold"]:
        result["reason"] = "oblique_surface_estimate"
        return result
    x, y = candidates.xy[i]
    return dict(status="candidate", reason=None, xy_px=[left + int(x), top + int(y)],
                depth_m=float(candidates.depth_m[i]), radius_px=float(candidates.radius_px[i]),
                cup_mm=bundle["cup_mm"], edge_clearance_mm=float(candidates.features[i, 3]),
                predicted_radial_fraction=float(score[i]))
