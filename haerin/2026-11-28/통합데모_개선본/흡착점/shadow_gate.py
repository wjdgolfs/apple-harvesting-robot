"""Check local texture and contrast around a proposed RGB apple landmark."""
import json
from pathlib import Path

import cv2
import numpy as np

from calyx_data import apple_crop, crop_window


ANGLES = np.arange(16) * (2 * np.pi / 16)
RADII = np.asarray([2, 4, 7, 11, 16, 22], np.float32)
DX = (RADII[:, None] * np.cos(ANGLES)).astype(np.float32)
DY = (RADII[:, None] * np.sin(ANGLES)).astype(np.float32)


def appearance(crop, uv):
    center = np.asarray(uv) * crop.shape[0] - .5
    # An elongated shadow usually stays dark along one direction. A visible calyx
    # often has a small textured centre and brightens in several directions.
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    local = cv2.getRectSubPix(lab, (55, 55), tuple(map(float, center)))
    light = local[:, :, 0]
    smooth = cv2.GaussianBlur(local, (0, 0), 1.1)
    core = smooth[25:30, 25:30].mean(axis=(0, 1))
    rings = cv2.remap(smooth, 27+DX, 27+DY, cv2.INTER_LINEAR)
    difference = rings[:, :, 0] - core[0]
    values = []
    for ring, colors in zip(difference, rings):
        values.extend(np.percentile(ring, [10, 35, 50, 75, 90]) / 64)
        values.extend([np.mean(ring > 7), np.mean(np.minimum(ring[:8], ring[8:]) > 5),
                       np.mean(np.abs(ring[:8] - ring[8:])) / 64,
                       np.mean(np.linalg.norm(colors[:, 1:] - core[1:], axis=1)) / 32])
    for radius in (3, 6, 10, 16):
        area = light[27-radius:28+radius, 27-radius:28+radius]
        dx = cv2.Sobel(area, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(area, cv2.CV_32F, 0, 1)
        energy = np.mean(dx**2 + dy**2) + 1
        anisotropy = np.hypot(np.mean(dx**2 - dy**2), np.mean(2*dx*dy)) / energy
        values.extend([area.std()/32, np.sqrt(energy)/128, anisotropy,
                       np.mean(np.abs(cv2.Laplacian(area, cv2.CV_32F)))/32])
    return np.asarray(values, dtype=np.float64)


class ShadowGate:
    def __init__(self, path):
        data = json.loads(Path(path).read_text(encoding="utf8"))
        self.mean = np.array(data["mean"])
        self.scale = np.array(data["scale"])
        self.weights = np.array(data["weights"])
        self.intercept = data["intercept"]
        self.threshold = data["threshold"]

    def score(self, crop, uv):
        z = ((appearance(crop, uv) - self.mean) / self.scale) @ self.weights + self.intercept
        return float(1 / (1 + np.exp(-np.clip(z, -50, 50))))

    def at_pixel(self, frame, box, xy):
        x,y,s = crop_window(box)
        return self.score(apple_crop(frame, box), (np.asarray(xy) - [x, y]) / s)
