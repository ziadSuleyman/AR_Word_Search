"""Prepare single, dark uppercase letters on light cells for template matching."""

import cv2 as cv
import numpy as np

from .preprocessing import to_grayscale


def isolate_character(cell, *, threshold="otsu"):
    """Return the threshold mask, selected component and (x, y, w, h) or None."""
    gray = to_grayscale(cell)
    if threshold == "adaptive":
        binary = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv.THRESH_BINARY_INV, 15, 5)
    elif threshold == "fixed":
        _, binary = cv.threshold(gray, 127, 255, cv.THRESH_BINARY_INV)
    else:
        level, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
        if threshold != "otsu":
            offset = {"low": -20, "lower": -40, "high": 20}[threshold]
            _, binary = cv.threshold(gray, max(0, level + offset), 255, cv.THRESH_BINARY_INV)
    count, labels, stats, centers = cv.connectedComponentsWithStats(binary, connectivity=8)
    height, width = gray.shape
    best, box = 0, None
    mask = np.zeros_like(binary)
    for label in range(1, count):
        x, y, w, h, area = map(int, stats[label])
        # Ignore specks and long cell borders. Keep narrow letters such as I.
        if area < .01 * gray.size or h < .18 * height or w >= .95 * width or h >= .95 * height:
            continue
        cx, cy = centers[label]
        distance = np.hypot((cx + .5) / width - .5, (cy + .5) / height - .5)
        score = area / (1 + 4 * distance)
        if score > best:
            best, box = score, (x, y, w, h)
            mask = cv.compare(labels, label, cv.CMP_EQ)
    return binary, mask, box


def normalize_character(cell, size=32, padding=4, *, threshold="otsu"):
    """Fit the selected glyph into a square, or return an empty mask if missing."""
    if padding < 0 or size <= 2 * padding:
        raise ValueError("Padding must leave space for the character")
    _, mask, box = isolate_character(cell, threshold=threshold)
    canvas = np.zeros((size, size), dtype=np.uint8)
    if box is None:
        return canvas
    x, y, w, h = box
    scale = (size - 2 * padding) / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    glyph = cv.resize(mask[y:y+h, x:x+w], (nw, nh), interpolation=cv.INTER_NEAREST)
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas[top:top+nh, left:left+nw] = glyph
    return canvas


def recover_character(cell, *, threshold="otsu"):
    """Retry a failed extraction without the outer rim, preserving cell scale."""
    glyph = normalize_character(cell, threshold=threshold)
    if glyph.any():
        return glyph
    gray = to_grayscale(cell)
    rim = max(1, round(min(gray.shape) * .1))
    inner = gray[rim:-rim, rim:-rim]
    if not inner.size or inner.min() == inner.max():
        return glyph
    clean = np.full_like(gray, inner.max())
    clean[rim:-rim, rim:-rim] = inner
    return normalize_character(clean, threshold=threshold)
