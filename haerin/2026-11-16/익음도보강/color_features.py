"""Colour summary of the visible apple pixels, used by select_model.py and the integrated demo."""

import cv2
import numpy as np

VERSION = 1


def features(pixels):
    """Colour summary of the visible apple pixels (N x 3 RGB uint8)."""
    if len(pixels) < 5:
        return np.zeros(31)
    hsv = cv2.cvtColor(pixels[None], cv2.COLOR_RGB2HSV_FULL)[0].astype(float)
    lab = cv2.cvtColor(pixels[None], cv2.COLOR_RGB2Lab)[0].astype(float)
    hue, sat, val = hsv[:, 0] * 360 / 256, hsv[:, 1] / 255, hsv[:, 2] / 255
    a, b, light = lab[:, 1] - 128, lab[:, 2] - 128, lab[:, 0] * 100 / 255
    r, g = pixels[:, 0].astype(float), pixels[:, 1].astype(float)
    red = lambda w, s: float((((hue <= w) | (hue >= 360 - w)) & (sat >= s)).mean())
    coloured = sat >= 0.15
    hist = np.histogram(hue[coloured], bins=12, range=(0, 360))[0] / max(1, len(hue))
    return np.array([red(20, .25), red(10, .25), red(30, .25), red(20, .15), red(20, .35),
                     *hist, 1 - coloured.mean(),
                     a.mean(), a.std(), *np.percentile(a, (10, 50, 90)), (a > 12).mean(), (a > 22).mean(),
                     b.mean(), np.median(b), light.mean(), sat.mean(), np.median((r - g) / (r + g + 1))])
