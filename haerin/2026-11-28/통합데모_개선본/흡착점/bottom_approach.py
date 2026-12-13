"""Cup point for an approach from below, on the calyx side (team method: support -> twist -> pull).

The apple is assumed to hang from its stem, so the stem axis is vertical (image down = gravity) and the calyx is
the lowest point of the fruit. The fruit is treated as a sphere. Its full outline is a circle fitted only to the
parts of the visible outline that are the fruit's own silhouette, not to edges where a leaf, a branch, another
apple or the photo border cuts it. The cup point is the bottom of that circle. Below it, a vertical corridor
(the space the cup and its holder need) is checked for anything at the apple's depth.

RGB-D: an outline point is a covered edge when something just outside it is clearly closer than the apple just
inside it. Corridor pixels at the apple's depth are obstacles; pixels in front of the corridor or without depth
cannot be checked, except sky without depth, which is open space. With the colour photo, obstacles are split by colour: another apple (its mask, or red skin),
wood (not green and not overexposed) and leaves (green, or overexposed). Apples and wood block the corridor;
leaves alone do not, on the assumption that the cup pushes them aside (not tested).
RGB only (video): outline points next to another detected apple or the frame are dropped, and points left inside
the circle (cut edges) are trimmed. Only other apples can be checked in the corridor, not branches or leaves.

Not checked: whether the stem axis is really vertical (apples pushed sideways by branches or other fruit hang at
an angle), where exactly the calyx is, and the cup's seal on it.
"""
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares


@dataclass(frozen=True)
class Settings:
    corridor_mm: float = 60.0         # free width the cup and its holder need under the apple (assumption)
    corridor_length_mm: float = 100.0  # how far below the apple that space must be free (assumption)
    edge_px: int = 6                  # ring width for comparing depth just inside/outside each outline point
    occluder_mm: float = 10.0         # outside closer than inside by this much -> covered edge (chosen on validation)
    depth_tol_mm: float = 10.0        # depth noise allowance around the corridor
    trim: float = 0.08                # drop outline points this far inside the circle (fraction of radius), RGB-D
    trim_rgb: float = 0.04            # the same without depth (both chosen on validation, evaluate_bottom.py)
    rounds: int = 4
    min_points: int = 12
    min_arc_deg: float = 90.0
    use_diameter: bool = False        # RGB-D: fix the circle radius from the estimated diameter
    blocked_fraction: float = 0.02    # obstacle share of the corridor that blocks it (apples; any obstacle without colour)
    wood_fraction: float = 0.04       # share of not-green obstacle pixels that blocks it (with colour)
    leaf_exg: float = 0.03            # excess green (2g - r - b) / (r + g + b) above this = leaf
    bright: float = 0.85              # max channel above this = overexposed, counted with leaves
    red: float = 0.06                 # (r - g) / (r + g + b) above this = apple skin
    sky_light: float = 0.75           # no depth, mean channel above this and saturation below sky_saturation = sky
    sky_saturation: float = 0.25
    min_blob_mm2: float = 30.0        # smaller obstacle specks are depth noise
    hidden_fraction: float = 0.5      # corridor share that cannot be checked before holding
    outside_fraction: float = 0.5     # corridor share outside the photo before holding
    fruit_size_ratio: tuple = (0.67, 1.5)  # RGB: another apple with a similar px/mm scale is at a similar depth
    default_diameter_mm: float = 75.0      # RGB scale when no diameter estimate exists


DEFAULT = Settings()
KO = {"candidate": "아래 접근 후보", "blocked": "아래 막힘", "hold": "아래 보류"}
REASON_KO = {"fruit_below": "사과", "branch_below": "가지", "branch_or_leaf_below": "가지·잎", "leaves_below": "잎 있음",
             "corridor_hidden": "가려짐", "corridor_outside_photo": "화면 밖", "too_little_outline": "윤곽 부족"}


def paint(regions, box):
    """Union of ((left, top), mask) regions inside box = (x0, y0, x1, y1), as a bool array."""
    x0, y0, x1, y1 = box
    out = np.zeros((y1 - y0, x1 - x0), bool)
    for (left, top), mask in regions:
        h, w = mask.shape
        a, b = max(x0, left), max(y0, top)
        c, d = min(x1, left + w), min(y1, top + h)
        if c > a and d > b:
            out[b - y0:d - y0, a - x0:c - x0] |= mask[b - top:d - top, a - left:c - left].astype(bool)
    return out


def outline_points(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2), int)
    return np.unique(np.concatenate([c.reshape(-1, 2) for c in contours]), axis=0)


def classify_edges(pts, target, others, valid, depth_mm, s):
    """Keep outline points that are the fruit's own silhouette. Arrays share one window frame."""
    n = len(pts)
    edge = np.zeros(target.shape, bool)
    edge[pts[:, 1], pts[:, 0]] = True
    dist, (iy, ix) = ndimage.distance_transform_edt(~edge, return_indices=True)
    index = np.full(target.shape, -1)
    index[pts[:, 1], pts[:, 0]] = np.arange(n)
    owner = index[iy, ix] + 1  # 1-based label of the nearest outline point
    near = dist <= s.edge_px
    outside, inside = near & ~target, near & target
    labels = np.arange(1, n + 1)

    def touched(where):
        hit = np.zeros(n + 1, bool)
        hit[np.unique(owner[where])] = True
        return hit[1:]

    border = np.zeros(target.shape, bool)
    border[:s.edge_px], border[-s.edge_px:], border[:, :s.edge_px], border[:, -s.edge_px:] = True, True, True, True
    frame = touched(outside & ~valid) | touched(near & border)
    fruit = touched(outside & others)
    covered = np.zeros(n, bool)
    if depth_mm is not None:
        good = depth_mm > 0
        inner = ndimage.median(depth_mm, np.where(inside & good, owner, 0), labels)
        outer = ndimage.minimum(depth_mm, np.where(outside & good & valid & ~others, owner, 0), labels)
        inner, outer = np.asarray(inner, float), np.asarray(outer, float)
        # ndimage returns 0 for labels without pixels.
        covered = (inner > 0) & (outer > 0) & (outer < inner - s.occluder_mm)
    return ~(frame | fruit | covered)


def fit_circle(pts, radius=None, s=DEFAULT, trim=None):
    """Circle through the outermost outline points; points cut inside the fruit are trimmed each round."""
    p = pts.astype(float)
    if len(p) < s.min_points:
        return None
    a = np.column_stack((2 * p, np.ones(len(p))))
    (cx, cy, k), *_ = np.linalg.lstsq(a, (p ** 2).sum(axis=1), rcond=None)
    r = float(np.sqrt(max(k + cx * cx + cy * cy, 1.0)))
    if radius is not None or not np.isfinite(r) or r > 4 * np.ptp(p, axis=0).max():
        cx, cy = p.mean(axis=0)
        r = radius if radius is not None else .5 * np.ptp(p, axis=0).max()
    for _ in range(s.rounds):
        scale = max(1.0, .02 * r)
        if radius is None:
            q = least_squares(lambda v: np.hypot(p[:, 0] - v[0], p[:, 1] - v[1]) - v[2],
                              (cx, cy, r), loss="soft_l1", f_scale=scale).x
            cx, cy, r = q
        else:
            q = least_squares(lambda v: np.hypot(p[:, 0] - v[0], p[:, 1] - v[1]) - radius,
                              (cx, cy), loss="soft_l1", f_scale=scale).x
            (cx, cy), r = q, radius
        residual = np.hypot(p[:, 0] - cx, p[:, 1] - cy) - r
        inner = residual < -(s.trim if trim is None else trim) * r
        if not inner.any():
            break
        if (~inner).sum() < s.min_points:
            return None
        p = p[~inner]
    if not (np.isfinite([cx, cy, r]).all() and r > 1):
        return None
    angles = np.sort(np.arctan2(p[:, 1] - cy, p[:, 0] - cx))
    gaps = np.diff(np.concatenate((angles, angles[:1] + 2 * np.pi)))
    arc = 360 - np.degrees(gaps.max())
    near = np.abs(np.hypot(p[:, 0] - cx, p[:, 1] - cy) - r) <= .06 * r
    bins = np.floor((np.degrees(np.arctan2(p[near, 1] - cy, p[near, 0] - cx)) % 360) / 5)
    bottom_bins = np.arange(9, 27)  # 45-135 degrees, image y pointing down
    seen = np.isin(bottom_bins, bins).mean()
    return dict(cx=float(cx), cy=float(cy), r=float(r), points=int(len(p)), arc_deg=float(arc),
                bottom_seen_fraction=float(seen))


def corridor(circle, px_per_mm, photo_shape, target, others, valid, depth, center_mm, s, near_flags=None, rgb=None):
    """Check the vertical corridor below the circle. Returns shares of its area and the decision inputs."""
    cx, cy, r = circle["cx"], circle["cy"], circle["r"]
    half_w = s.corridor_mm / 2 * px_per_mm
    box_f = (cx - half_w, cy + r, cx + half_w, cy + r + s.corridor_length_mm * px_per_mm)
    total = max(1.0, (box_f[2] - box_f[0]) * (box_f[3] - box_f[1]))
    H, W = photo_shape
    box = (int(np.clip(np.floor(box_f[0]), 0, W)), int(np.clip(np.floor(box_f[1]), 0, H)),
           int(np.clip(np.ceil(box_f[2]), 0, W)), int(np.clip(np.ceil(box_f[3]), 0, H)))
    out = dict(box_px=[round(v, 1) for v in box_f], width_mm=s.corridor_mm, length_mm=s.corridor_length_mm,
               obstacle_fraction=0.0, fruit_fraction=0.0, wood_fraction=None, leaf_fraction=None,
               sky_fraction=None, hidden_fraction=0.0, outside_fraction=1.0, nearest_obstacle_mm=None)
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        return out
    inside_photo = valid[y0:y1, x0:x1]
    own = paint([target], box)
    area_in = float(inside_photo.sum())
    out["outside_fraction"] = float(1 - area_in / total)
    fruit_mask = paint(others, box) & inside_photo & ~own
    if depth is not None:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx = (xx + .5 - cx) / px_per_mm
        half = np.sqrt(np.maximum(0, (s.corridor_mm / 2) ** 2 - dx ** 2))
        d = depth[y0:y1, x0:x1] * 1000
        usable = inside_photo & ~own
        missing = usable & ~(d > 0)
        front = usable & (d > 0) & (d < center_mm - half - s.depth_tol_mm)
        obstacle = usable & (d > 0) & ~front & (d <= center_mm + half + s.depth_tol_mm)
        lab, count = ndimage.label(obstacle)
        if count:
            sizes = ndimage.sum(obstacle, lab, np.arange(1, count + 1))
            big = np.isin(lab, 1 + np.nonzero(sizes >= s.min_blob_mm2 * px_per_mm ** 2)[0])
        else:
            big = np.zeros_like(obstacle)
        out["obstacle_fraction"] = float(big.sum() / total)
        fruit = big & fruit_mask
        if rgb is not None:
            c = rgb[y0:y1, x0:x1].astype(np.float32) / 255
            total_c = c.sum(axis=2) + 1e-6
            exg = (2 * c[..., 1] - c[..., 0] - c[..., 2]) / total_c
            light = c.max(axis=2) >= s.bright
            leaf = (exg > s.leaf_exg) | light
            fruit |= big & ~leaf & ((c[..., 0] - c[..., 1]) / total_c > s.red)
            wood = big & ~leaf & ~fruit
            lab_w, count_w = ndimage.label(wood)
            if count_w:
                sizes_w = ndimage.sum(wood, lab_w, np.arange(1, count_w + 1))
                wood = np.isin(lab_w, 1 + np.nonzero(sizes_w >= s.min_blob_mm2 * px_per_mm ** 2)[0])
            out["wood_fraction"] = float(wood.sum() / total)
            out["leaf_fraction"] = float((big & ~fruit & ~wood).sum() / total)
            saturation = (c.max(axis=2) - c.min(axis=2)) / (c.max(axis=2) + 1e-6)
            sky = missing & (c.mean(axis=2) > s.sky_light) & (saturation < s.sky_saturation)
            out["sky_fraction"] = float(sky.sum() / total)
            missing &= ~sky
        out["fruit_fraction"] = float(fruit.sum() / total)
        out["hidden_fraction"] = float((missing.sum() + front.sum()) / total + out["outside_fraction"])
        if big.any():
            out["nearest_obstacle_mm"] = float((np.nonzero(big.any(axis=1))[0][0] + y0 - box_f[1]) / px_per_mm)
    else:
        similar = np.zeros_like(fruit_mask)
        for region, near in zip(others, near_flags or []):
            if near:
                similar |= paint([region], box)
        similar &= inside_photo & ~own
        out["fruit_fraction"] = out["obstacle_fraction"] = float(similar.sum() / total)
        out["hidden_fraction"] = out["outside_fraction"]
        if similar.any():
            out["nearest_obstacle_mm"] = float((np.nonzero(similar.any(axis=1))[0][0] + y0 - box_f[1]) / px_per_mm)
    return out


def plan(target, others, photo_shape, depth=None, focal_px=None, diameter_mm=None, valid=None, s=DEFAULT, rgb=None,
         other_scales=None, contact_x=None):
    """target / others: ((left, top), mask) in photo pixels. depth: full photo in metres (0 or NaN = none).

    valid: bool array of real photo content (False on padding); default all True.
    rgb: the colour photo (H, W, 3, RGB order), used with depth to tell leaves from wood and fruit.
    other_scales (RGB only): each other apple's px_per_mm from its own plan() (fitted radius / half its estimated
    diameter), a stand-in for depth; None for an apple without one. Without it, apparent sizes are compared.
    Returns the bottom contact point in photo pixels and the corridor decision.
    """
    H, W = photo_shape
    valid = np.ones(photo_shape, bool) if valid is None else valid
    depth = None if depth is None else np.nan_to_num(depth, nan=0.0)
    (left, top), mask = target
    h, w = mask.shape
    side = max(h, w)
    win = (max(0, left - side), max(0, top - side), min(W, left + w + side), min(H, top + h + side))
    tmask = paint([target], win)
    omask = paint(others, win)
    vwin = valid[win[1]:win[3], win[0]:win[2]]
    dwin = None if depth is None else depth[win[1]:win[3], win[0]:win[2]] * 1000
    pts = outline_points(tmask)
    result = dict(status="hold", reason="too_little_outline", xy_px=None, circle_px=None,
                  mode="rgbd" if depth is not None else "rgb", settings=asdict(s))
    if len(pts) < s.min_points:
        return result
    keep = classify_edges(pts, tmask, omask, vwin, dwin, s)
    result["outline_kept_fraction"] = float(keep.mean())
    radius = None
    center_mm = None
    if depth is not None:
        core = dwin[ndimage.binary_erosion(tmask, iterations=2) & (dwin > 0)]
        if not core.size:
            core = dwin[tmask & (dwin > 0)]
        if not core.size or not focal_px:
            result["mode"] = "rgb"
            depth = None
        else:
            front_mm = float(np.median(core))
            if s.use_diameter and diameter_mm:
                center_mm = front_mm + .707 * diameter_mm / 2
                radius = diameter_mm / 2 * focal_px / center_mm
    fit = fit_circle(pts[keep], radius, s, s.trim if depth is not None else s.trim_rgb)
    if fit is None or fit["arc_deg"] < s.min_arc_deg:
        if fit is not None:
            result.update(arc_deg=fit["arc_deg"])
        return result
    fit["cx"] += win[0]
    fit["cy"] += win[1]
    if depth is not None:
        if center_mm is None:  # radius from the fit: R = r_px * Z_c / f with Z_c = front + 0.707 R
            radius_mm = fit["r"] * front_mm / (focal_px - .707 * fit["r"])
            center_mm = front_mm + .707 * radius_mm
        px_per_mm = focal_px / center_mm
        result.update(depth_m=center_mm / 1000, fitted_diameter_mm=2 * fit["r"] / px_per_mm)
    else:
        px_per_mm = fit["r"] / ((diameter_mm or s.default_diameter_mm) / 2)
    near = None
    if depth is None:  # which other apples are probably at a similar depth
        low, high = s.fruit_size_ratio
        if other_scales is not None:
            near = [sc is not None and low <= sc / px_per_mm <= high for sc in other_scales]
        else:
            near = []
            for (ol, ot), om in others:
                ys, xs = np.nonzero(om)
                size = .5 * max(np.ptp(xs) + 1, np.ptp(ys) + 1) if xs.size else 0.0
                near.append(low <= size / fit["r"] <= high)
    lane_origin = fit
    if contact_x is not None:
        dx = contact_x - fit["cx"]
        if abs(dx) > fit["r"]:
            return result
        bottom_y = fit["cy"] + np.sqrt(fit["r"]**2 - dx**2)
        lane_origin = dict(cx=contact_x, cy=bottom_y-fit["r"], r=fit["r"])
    lane = corridor(lane_origin, px_per_mm, photo_shape, target, others, valid, depth, center_mm, s, near,
                    rgb if depth is not None else None)
    result.update(xy_px=[round(fit["cx"], 1), round(fit["cy"] + fit["r"], 1)],
                  circle_px=[round(fit["cx"], 1), round(fit["cy"], 1), round(fit["r"], 1)],
                  arc_deg=fit["arc_deg"], outline_points_used=fit["points"],
                  bottom_seen=fit["bottom_seen_fraction"] >= .5, bottom_seen_fraction=fit["bottom_seen_fraction"],
                  px_per_mm=px_per_mm, corridor=lane, reason=None)
    coloured = lane["wood_fraction"] is not None
    if lane["outside_fraction"] >= s.outside_fraction:
        result.update(status="hold", reason="corridor_outside_photo")
    elif lane["fruit_fraction"] >= s.blocked_fraction:
        result.update(status="blocked", reason="fruit_below")
    elif coloured and lane["wood_fraction"] >= s.wood_fraction:
        result.update(status="blocked", reason="branch_below")
    elif not coloured and lane["obstacle_fraction"] >= s.blocked_fraction:
        result.update(status="blocked", reason="branch_or_leaf_below")
    elif lane["hidden_fraction"] >= s.hidden_fraction:
        result.update(status="hold", reason="corridor_hidden")
    else:
        leaves = coloured and lane["leaf_fraction"] >= s.blocked_fraction
        result.update(status="candidate", reason="leaves_below" if leaves else None)
    return result


def label(result):
    """Short Korean label: '아래 접근 후보', '아래 막힘(사과)', '아래 보류(확인 불가)'."""
    text = KO[result["status"]]
    return text if result["reason"] is None else f"{text}({REASON_KO.get(result['reason'], result['reason'])})"


def plan_all_rgb(regions, photo_shape, diameters, valid=None, s=DEFAULT, contact_xs=None):
    """RGB only: plan every apple of one frame (regions may hold None). A first pass gives each apple's px/mm
    scale (fitted radius / half its estimated diameter); the second pass uses the other apples' scales to keep
    only those at a similar depth as corridor obstacles."""
    idx = [i for i, r in enumerate(regions) if r is not None]

    def run(i, scales=None):
        others = [j for j in idx if j != i]
        return plan(regions[i], [regions[j] for j in others], photo_shape, diameter_mm=diameters[i], valid=valid, s=s,
                    other_scales=None if scales is None else [scales[j] for j in others],
                    contact_x=None if contact_xs is None or scales is None else contact_xs[i])

    first = {i: run(i) for i in idx}
    scales = {i: first[i].get("px_per_mm") for i in idx}
    return [run(i, scales) if i in first and (contact_xs is None or contact_xs[i] is not None) else None
            for i in range(len(regions))]
