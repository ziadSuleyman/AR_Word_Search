"""Geometry of the ink bounding box in normalized 32 px masks."""

import cv2 as cv
import numpy as np


def geometry(mask):
    x, y, w, h = cv.boundingRect(mask)
    if not w:
        return None
    ink = mask[y:y+h, x:x+w] > 0
    _, hierarchy = cv.findContours(mask, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    return dict(holes=int((hierarchy[0, :, 3] >= 0).sum()), aspect=w/h,
                left_std=float(ink.argmax(axis=1).std()),
                tail=float(ink[-4:, -4:].mean()))


def penalty(letter, features, enabled):
    """Reduce the correlation of inconsistent rounded shapes; never force a label."""
    if letter not in "ODQG":
        return 0.
    cost = 0.
    if "holes" in enabled and features["holes"] != int(letter != "G"):
        cost += .04
    if "aspect" in enabled and letter in "OQ" and (features["aspect"] < .8) != (letter == "Q"):
        cost += .02
    if "edge" in enabled and letter in "OD" and (features["left_std"] < 1.4) != (letter == "D"):
        cost += .07
    # A round O can also fill the corner. Require asymmetry at the bottom:
    # a Q tail leaves a short last row whose left boundary shifts inward.
    tail = features["tail"] >= .6
    if "guarded_tail" in enabled:
        tail = tail and features["left_std"] >= 2.4
    if ("tail" in enabled or "guarded_tail" in enabled) and letter in "OQ" and tail != (letter == "Q"):
        cost += .07
    return cost
