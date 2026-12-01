"""Colour summary of the visible apple pixels, shared by evaluate_compression.py and video_colour_check.py.

The hue and saturation definitions are those of 2026-11-16/익음도보강/color_features.py, so 'red_share' here is the
first feature of the ripeness model (red hue within 20 degrees, saturation at least 0.25).
'faded_red_share' counts pixels with a red hue whose saturation lies between 0.15 and 0.25: red that the model no
longer counts as red. If video encoding washes the colour out, this share grows while red_share shrinks.
"""

import cv2
import numpy as np

RED_HUE_DEG = 20
DEEP, FADED = 0.25, 0.15
KEYS = ("red_share", "red_share_loose", "faded_red_share", "saturation", "brightness")


def stats(pixels):
    """pixels: N x 3 RGB uint8 of one visible apple region."""
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8).reshape(-1, 3)
    if len(pixels) == 0:
        return dict.fromkeys(KEYS, float("nan"))
    hsv = cv2.cvtColor(pixels[None], cv2.COLOR_RGB2HSV_FULL)[0].astype(float)
    hue, sat, val = hsv[:, 0] * 360 / 256, hsv[:, 1] / 255, hsv[:, 2] / 255
    red = (hue <= RED_HUE_DEG) | (hue >= 360 - RED_HUE_DEG)
    return dict(red_share=float((red & (sat >= DEEP)).mean()),
                red_share_loose=float((red & (sat >= FADED)).mean()),
                faded_red_share=float((red & (sat >= FADED) & (sat < DEEP)).mean()),
                saturation=float(sat.mean()),
                brightness=float(val.mean()))


def medians(rows):
    """Median of each colour statistic over a list of stats() dictionaries."""
    if not rows:
        return dict.fromkeys(KEYS)
    return {k: float(np.nanmedian([r[k] for r in rows])) for k in KEYS}
