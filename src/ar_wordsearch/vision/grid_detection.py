"""T2 grid detection and perspective rectification."""

import cv2 as cv
import numpy as np

from .preprocessing import to_grayscale


def order_quad(quad):
    points = np.asarray(quad, np.float32).reshape(4, 2)
    dx, dy = (points - points.mean(axis=0)).T
    cycle = points[np.argsort(np.arctan2(dy, dx))]
    start = np.lexsort((cycle[:, 0], cycle.sum(axis=1)))[0]
    return np.roll(cycle, -start, axis=0)


def propose_quads(frame, max_side=720):
    h, w = frame.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv.INTER_AREA)
    sh, sw = small.shape[:2]
    channel = cv.GaussianBlur(small.min(axis=2), (3, 3), 0)
    masks = {
        "Otsu": cv.threshold(channel, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[1],
        "Adaptive": cv.adaptiveThreshold(channel, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv.THRESH_BINARY_INV, 31, 8),
    }
    proposals = []
    for name, mask in masks.items():
        closed = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv.findContours(closed, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv.contourArea(contour) < 0.035 * sw * sh:
                continue
            perimeter = cv.arcLength(contour, True)
            for fraction in (0.012, 0.02, 0.035):
                polygon = cv.approxPolyDP(contour, fraction * perimeter, True)
                if len(polygon) != 4 or not cv.isContourConvex(polygon):
                    continue
                quad = order_quad(polygon)
                if np.linalg.norm(np.roll(quad, 1, axis=0) - quad, axis=1).min() < 45:
                    continue
                if not any(np.linalg.norm(quad - previous, axis=1).max() < 4
                           for _, previous in proposals):
                    proposals.append((name, quad))
                break
    return small, masks, proposals


def rectangle(width, height):
    return np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])


def warp_preview(image, quad):
    edges = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    w, h = (edges[:2] + edges[2:]) / 2
    scale = 480 / max(w, h)
    w, h = max(120, round(w * scale)), max(120, round(h * scale))
    matrix = cv.getPerspectiveTransform(quad, rectangle(w, h))
    return cv.warpPerspective(image, matrix, (w, h))


def _separate_ink(warped):
    gray = cv.GaussianBlur(to_grayscale(warped), (3, 3), 0)
    ink = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv.THRESH_BINARY_INV, 31, 8)
    h, w = ink.shape
    horizontal = cv.morphologyEx(ink, cv.MORPH_OPEN, np.ones((1, max(9, w // 5)), np.uint8))
    vertical = cv.morphologyEx(ink, cv.MORPH_OPEN, np.ones((max(9, h // 5), 1), np.uint8))
    ink[cv.bitwise_or(horizontal, vertical) > 0] = 0
    my, mx = max(2, round(h * .035)), max(2, round(w * .035))
    ink[:my] = ink[-my:] = 0
    ink[:, :mx] = ink[:, -mx:] = 0
    return ink > 0, horizontal, vertical


def clean_ink(warped):
    return _separate_ink(warped)[0]


def _fit_rules(mask, axis):
    """Fit equally spaced internal separators, excluding the outer frame."""
    support = np.count_nonzero(mask, axis=axis) / mask.shape[axis]
    active = support > .45
    edge = round(len(active) * .035)
    active[:edge] = active[-edge:] = False
    spans = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    count = len(spans) + 1
    if not 8 <= count <= 16:
        return None
    centers = (spans.sum(axis=1) - 1) / 2
    indices = np.arange(1, count)
    step, first = np.polyfit(indices, centers, 1)
    bounds = first + step * np.arange(count + 1)
    residual = np.max(np.abs(centers - bounds[1:-1])) / step
    margin = max(abs(first), abs(bounds[-1] - len(active) + 1)) / step
    if residual > .12 or margin > .35:
        return None
    return bounds, residual, margin


def fit_axis(profile):
    active = profile > max(1, .16 * profile.max())
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    bands = [(a, b) for a, b in edges.reshape(-1, 2) if b - a >= 2]
    if not 8 <= len(bands) <= 16:
        return None
    centers = np.array([(a + b - 1) / 2 for a, b in bands])
    indices = np.arange(len(centers))
    step, first = np.polyfit(indices, centers, 1)
    residual = np.sqrt(np.mean((centers - (first + step * indices)) ** 2)) / step
    bounds = first + step * (np.arange(len(centers) + 1) - .5)
    margin = max(abs(bounds[0]), abs(bounds[-1] - len(profile) + 1)) / step
    if residual > .15 or margin > .65:
        return None
    return bounds, residual, margin


def assess(warped):
    ink, horizontal, vertical = _separate_ink(warped)
    row_profile, column_profile = ink.sum(axis=1), ink.sum(axis=0)
    y_fit, x_fit = _fit_rules(horizontal, 1), _fit_rules(vertical, 0)
    if y_fit is None or x_fit is None:
        y_fit, x_fit = fit_axis(row_profile), fit_axis(column_profile)
    if y_fit is None or x_fit is None:
        return None
    y, y_error, y_margin = y_fit
    x, x_error, x_margin = x_fit
    occupancy = []
    for top, bottom in zip(y, y[1:]):
        for left, right in zip(x, x[1:]):
            dy, dx = .12 * (bottom - top), .12 * (right - left)
            patch = ink[max(0, round(top + dy)):round(bottom - dy),
                        max(0, round(left + dx)):round(right - dx)]
            occupancy.append(patch.size > 0 and .012 <= patch.mean() <= .65)
    coverage = np.mean(occupancy)
    if coverage < .78:
        return None
    score = coverage - y_error - x_error - .35 * (x_margin + y_margin)
    return score, x, y, (row_profile, column_profile), coverage


def detect_grid(frame, cell_size=40):
    """Return (grid, diagnostics), with grid set to None when detection fails.

    H maps original pixels to the rectified BGR image. H_inv maps back.
    Cells use zero-based (row, column) keys in image orientation.
    """
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size or frame.dtype != np.uint8:
        raise ValueError("Expected a non-empty uint8 BGR frame")
    if not isinstance(cell_size, int) or cell_size < 1:
        raise ValueError("cell_size must be a positive integer")
    small, masks, proposals = propose_quads(frame)
    debug = {"small": small, "masks": masks, "candidates": []}
    candidates = []
    for name, quad in proposals:
        fit = assess(warp_preview(small, quad))
        debug["candidates"].append((name, quad, None if fit is None else fit[0]))
        if fit is not None:
            candidates.append((fit[0], quad))

    h, w = frame.shape[:2]
    sh, sw = small.shape[:2]
    # Resampling can change the number of ink bands. Try the next candidate
    # if the highest scoring preview fails on the original frame.
    for _, proposal in sorted(candidates, key=lambda item: item[0], reverse=True):
        quad = proposal * np.float32([w / sw, h / sh])
        preview = warp_preview(frame, quad)
        fit = assess(preview)
        if fit is not None:
            break
    else:
        return None, debug

    if ((quad > 6) & (quad < np.array([w, h]) - 7)).all():
        refined = quad.copy()
        cv.cornerSubPix(to_grayscale(frame), refined, (5, 5), (-1, -1),
                        (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 30, .01))
        if np.linalg.norm(refined - quad, axis=1).max() <= 6:
            refined_preview = warp_preview(frame, refined)
            refined_fit = assess(refined_preview)
            if (refined_fit is not None and refined_fit[0] >= fit[0] - .03
                and len(refined_fit[1]) == len(fit[1]) and len(refined_fit[2]) == len(fit[2])):
                quad, preview, fit = refined, refined_preview, refined_fit

    score, x, y, profiles, coverage = fit
    rows, cols = len(y) - 1, len(x) - 1
    ph, pw = preview.shape[:2]
    to_preview = cv.getPerspectiveTransform(quad, rectangle(pw, ph))
    grid_bounds = np.float32([[x[0], y[0]], [x[-1], y[0]],
                              [x[-1], y[-1]], [x[0], y[-1]]])
    out_w, out_h = cols * cell_size, rows * cell_size
    to_canvas = cv.getPerspectiveTransform(grid_bounds, rectangle(out_w, out_h))
    matrix = to_canvas @ to_preview
    inverse = np.linalg.inv(matrix)
    warped = cv.warpPerspective(frame, matrix, (out_w, out_h))
    xs = (np.arange(cols) + .5) * (out_w - 1) / cols
    ys = (np.arange(rows) + .5) * (out_h - 1) / rows
    centers = np.stack(np.meshgrid(xs, ys), axis=-1).astype(np.float32)
    original = cv.perspectiveTransform(centers.reshape(-1, 1, 2), inverse).reshape(rows, cols, 2)
    cells = {}
    for r in range(rows):
        for c in range(cols):
            neighbors = [(rr, cc)
                         for rr in range(max(0, r-1), min(rows, r+2))
                         for cc in range(max(0, c-1), min(cols, c+2))
                         if (rr, cc) != (r, c)]
            cells[r, c] = {"row": r, "col": c, "warped_center": tuple(centers[r, c]),
                           "image_center": tuple(original[r, c]), "neighbors": neighbors}
    return {"rows": rows, "cols": cols, "frame_corners": quad,
            "H": matrix, "H_inv": inverse, "warped": warped, "cells": cells,
            "profiles": profiles, "coverage": float(coverage), "score": float(score)}, debug
