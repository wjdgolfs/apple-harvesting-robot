"""Read an original-pixel detection JSON for one RGB image."""

import json
from pathlib import Path

import numpy as np


def encode_rle(mask):
    """Uncompressed COCO counts, starting with the background run, in column-major order."""
    flat = np.asarray(mask, dtype=bool)
    if flat.ndim != 2 or not flat.any():
        raise ValueError("An instance must have a nonempty two-dimensional mask")
    bits = flat.ravel(order="F")
    changes = np.flatnonzero(bits[1:] != bits[:-1]) + 1
    counts = np.diff(np.r_[0, changes, bits.size]).tolist()
    if bits[0]:
        counts.insert(0, 0)
    return {"size": list(flat.shape), "counts": counts}


def decode_rle(segmentation, shape):
    if not isinstance(segmentation, dict) or segmentation.get("size") != list(shape):
        raise ValueError("segmentation.size must match the original [height, width]")
    counts = segmentation.get("counts")
    if (not isinstance(counts, list) or len(counts) < 2
            or any(type(v) is not int or v < 0 for v in counts)
            or sum(counts) != shape[0] * shape[1] or not sum(counts[1::2])):
        raise ValueError("segmentation.counts must describe one nonempty original-resolution mask")
    runs = np.arange(len(counts)) % 2 == 1
    return np.repeat(runs, counts).reshape(shape, order="F")


def visible_geometry(instance):
    """A legacy polygon or the exact RLE, including disconnected parts and holes."""
    return instance["segmentation"] if "segmentation" in instance else instance["polygon"]


def outline_paths(geometry):
    if not isinstance(geometry, dict):
        return [geometry]
    import cv2
    mask = decode_rle(geometry, geometry["size"]).astype(np.uint8)
    contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
    return [contour.reshape(-1, 2).tolist() for contour in contours if len(contour)]


def valid_polygon(points, width, height):
    if not isinstance(points, list) or len(points) < 3:
        return False
    for point in points:
        if not isinstance(point, list) or len(point) != 2:
            return False
        x, y = point
        if type(x) not in (int, float) or type(y) not in (int, float):
            return False
        if not (0 <= x <= width - 1 and 0 <= y <= height - 1):
            return False
    # A collapsed outline should not create a prediction from a point or line of pixels.
    twice_area = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]))
    return twice_area != 0


def load_detections(directory, image_name, image_size):
    """Validate the entire frame before passing any instance to a model."""
    path = Path(directory) / f"{Path(image_name).stem}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(payload, dict) or payload.get("image") != image_name:
        raise ValueError(f"{path}: image must match {image_name!r}")
    instances = payload.get("instances")
    if not isinstance(instances, list):
        raise ValueError(f"{path}: instances must be a list")
    seen = set()
    for index, instance in enumerate(instances):
        field = f"{path}: instances[{index}]"
        if not isinstance(instance, dict):
            raise ValueError(f"{field} must be an object")
        apple_id = instance.get("id")
        if type(apple_id) not in (str, int) or not str(apple_id).strip():
            raise ValueError(f"{field}.id must be a nonempty string or integer")
        if str(apple_id) in seen:
            raise ValueError(f"{field}.id duplicates {apple_id!r} in this frame")
        seen.add(str(apple_id))
        if "segmentation" in instance:
            if "polygon" in instance:
                raise ValueError(f"{field}: provide either polygon or segmentation")
            try:
                decode_rle(instance["segmentation"], (image_size[1], image_size[0]))
            except ValueError as exc:
                raise ValueError(f"{field}: {exc}") from exc
        elif not valid_polygon(instance.get("polygon"), *image_size):
            raise ValueError(f"{field}.polygon must enclose an area within the original {image_size} image")
        score = instance.get("score")
        if score is not None and (type(score) not in (float, int) or not 0 <= score <= 1):
            raise ValueError(f"{field}.score must be null or a number in [0, 1]")
    return instances
