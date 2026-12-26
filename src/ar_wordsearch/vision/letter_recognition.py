"""Rank distinct letters by normalized correlation with T3.2 templates."""

import cv2 as cv
import numpy as np

from .character_processing import normalize_character, recover_character
from .character_features import geometry, penalty


def match_scores(glyph, templates):
    """Return the strongest raw correlation per letter."""
    if glyph.shape != (32, 32) or glyph.dtype != np.uint8:
        raise ValueError("Expected a normalized 32x32 uint8 glyph")
    if glyph.min() == glyph.max():
        return {}

    best = {}
    for font, bank in templates.items():
        for letter, template in bank.items():
            score = float(cv.matchTemplate(glyph, template, cv.TM_CCOEFF_NORMED)[0, 0])
            if letter not in best or score > best[letter]["score"]:
                best[letter] = {"letter": letter, "score": score, "font": font}
    if len(best) < 3:
        raise ValueError("At least three distinct template letters are required")
    return best


def rank_scores(best, glyph, features=()):
    """Rank cached template matches without modifying their original scores."""
    if not best:
        return {"letter": None, "confidence": 0.0, "margin": 0.0, "candidates": []}
    if features:
        best = {letter: dict(item) for letter, item in best.items()}
        shape = geometry(glyph)
        for letter, item in best.items():
            item["correlation"] = item["score"]
            item["score"] -= penalty(letter, shape, features)
    top = sorted(best.values(), key=lambda item: (-item["score"], item["letter"]))[:3]
    return {
        "letter": top[0]["letter"],
        "confidence": top[0]["score"],
        "margin": top[0]["score"] - top[1]["score"],
        "candidates": top,
    }


def recognize_character(glyph, templates, *, features=()):
    return rank_scores(match_scores(glyph, templates), glyph, features)


def _shape_vectors(glyph):
    """Normalized correlation vector and left/right contours in relative units."""
    pixels = cv.GaussianBlur(glyph, (7, 7), 1.4).astype(np.float32).ravel()
    pixels -= pixels.mean()
    pixels /= max(1., np.linalg.norm(pixels))
    x, y, w, h = cv.boundingRect(glyph)
    if not w:
        return pixels, np.zeros(48, dtype=np.float32)
    ink = cv.resize(glyph[y:y+h, x:x+w], (24, 24)) > 100
    edges = np.r_[ink.argmax(1), ink[:, ::-1].argmax(1)]
    return pixels, edges.astype(np.float32) / 24


def _geometry_vectors(masks, edges):
    """Spread of four contour profiles and enclosed background components."""
    vertical = np.stack([_shape_vectors(mask.T)[1] for mask in masks])
    spread = np.hstack((edges, vertical)).reshape(-1, 4, 24).std(axis=2)
    holes = np.array([cv.connectedComponents(255 - mask)[0] - 2 for mask in masks])
    return spread, holes


def _board_quality(scores, groups, masks):
    """Mean best score plus distinct-letter margin. Missing cells contribute zero."""
    by_letter = np.column_stack([scores[:, idx].max(axis=1) for idx in groups])
    top = np.sort(by_letter, axis=1)[:, -2:]
    return np.mean(np.where([m.any() for m in masks], 2*top[:, 1] - top[:, 0], 0))


_SHAPE_MODES = ("shape", "recovered", "geometry", "fusion")


class PreparedFusion:
    """Precompute the fixed reference descriptors once for a camera session."""
    def __init__(self, templates):
        self.keys = [(f, ch) for f, bank in templates.items() for ch in bank]
        refs = [templates[f][ch] for f, ch in self.keys]
        self.vectors, self.contours = map(np.stack, zip(*map(_shape_vectors, refs)))
        self.spread, self.holes = _geometry_vectors(refs, self.contours)


def _shape_readings(cells, templates, mode):
    """Apply one scoring rule to every label, with no reference to board contents."""
    if isinstance(templates, PreparedFusion):
        keys, vectors, contours = templates.keys, templates.vectors, templates.contours
        spread, holes = templates.spread, templates.holes
        geometric = True
    else:
        keys = [(font, ch) for font, bank in templates.items() for ch in bank]
        if len({ch for _, ch in keys}) < 3:
            raise ValueError("At least three distinct template letters are required")
        refs = [templates[f][ch] for f, ch in keys]
        vectors, contours = map(np.stack, zip(*map(_shape_vectors, refs)))
        geometric = mode in ("geometry", "fusion")
        if geometric:
            spread, holes = _geometry_vectors(refs, contours)

    def compare(masks):
        pixels, edges = map(np.stack, zip(*map(_shape_vectors, masks)))
        scores = cv.gemm(pixels, vectors, 1, None, 0, flags=cv.GEMM_2_T) if isinstance(templates, PreparedFusion) else pixels @ vectors.T
        for row, edge in zip(scores, edges):
            row -= np.abs(contours - edge).mean(axis=1)
        if geometric:
            widths, counts = _geometry_vectors(masks, edges)
            for row, width, count in zip(scores, widths, counts):
                row -= .4 * np.abs(spread - width).sum(axis=1)
                row -= .03 * (holes != count)
        return scores

    cells = list(cells)
    extract = normalize_character if mode == "shape" else recover_character
    masks = [extract(cell) for cell in cells]
    all_scores = compare(masks)
    if mode == "fusion":
        lower = [recover_character(cell, threshold="lower") for cell in cells]
        alternate = compare(lower)
        labels = np.array([ch for _, ch in keys])
        groups = [np.flatnonzero(labels == ch) for ch in np.unique(labels)]
        delta = (_board_quality(alternate, groups, lower)
                 - _board_quality(all_scores, groups, masks))
        # Suppress fragmented low-threshold views. Blend before ranking labels.
        weight = .75 if delta > 0 else (.25 if delta >= -.05 else 0.)
        for i, glyph in enumerate(lower):
            if glyph.any() and masks[i].any():
                all_scores[i] = (1 - weight)*all_scores[i] + weight*alternate[i]
    for mask, scores in zip(masks, all_scores):
        best = {}
        if mask.any():
            for (font, ch), score in zip(keys, scores):
                if ch not in best or score > best[ch]["score"]:
                    best[ch] = dict(letter=ch, font=font, score=float(score))
        yield rank_scores(best, mask)


_RETRY = ("O", "D", "Q", "G")


def read_cell(cell, templates, mode="baseline"):
    if mode in _SHAPE_MODES:
        return next(_shape_readings([cell], templates, mode))
    original = recognize_character(normalize_character(cell), templates)
    if mode == "baseline" or original["letter"] not in _RETRY:
        return original
    mask = normalize_character(cell, threshold="lower")
    options = {"selective": (), "enhanced": ("edge", "guarded_tail")}
    revised = recognize_character(mask, templates, features=options[mode])
    return revised if revised["letter"] in _RETRY else original


def _batch_readings(cells, templates, *, retry=False):
    """Compute normalized cross-correlation for all glyph/template pairs."""
    keys = [(font, ch) for font, bank in templates.items() for ch in bank]
    def vectors(images):
        x = np.asarray(images, np.float32).reshape(len(images), -1)
        x -= x.mean(axis=1, keepdims=True)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    cells = list(cells)
    masks = [normalize_character(cell, threshold="lower" if retry else "otsu") for cell in cells]
    refs = vectors([templates[f][ch] for f, ch in keys])
    scores = cv.gemm(vectors(masks), refs, 1, None, 0, flags=cv.GEMM_2_T)
    results = []
    for mask, row in zip(masks, scores):
        best = {}
        if mask.any():
            for (font, ch), score in zip(keys, row):
                if ch not in best or score > best[ch]["score"]:
                    best[ch] = dict(letter=ch, font=font, score=float(score))
        results.append(rank_scores(best, mask, ("edge", "guarded_tail") if retry else ()))
    if not retry:
        indices = [i for i, item in enumerate(results) if item["letter"] in _RETRY]
        if indices:
            revised = _batch_readings([cells[i] for i in indices], templates, retry=True)
            for i, item in zip(indices, revised):
                if item["letter"] in _RETRY:
                    results[i] = item
    return results


def recognize_grid(patches, templates, *, mode="baseline"):
    """Read T2 cell crops in image order, preserving missing letters as None."""
    shape = patches.shape[:2]
    result = {
        "letters": np.empty(shape, dtype=object),
        "confidence": np.zeros(shape),
        "margins": np.zeros(shape),
        "candidates": np.empty(shape, dtype=object),
    }
    cells = (patches[pos] for pos in np.ndindex(shape))
    readings = (_batch_readings(cells, templates) if mode == "batch" else
                _shape_readings(cells, templates, mode) if mode in _SHAPE_MODES else
                (read_cell(cell, templates, mode) for cell in cells))
    for pos, reading in zip(np.ndindex(shape), readings):
        result["letters"][pos] = reading["letter"]
        result["confidence"][pos] = reading["confidence"]
        result["margins"][pos] = reading["margin"]
        result["candidates"][pos] = reading["candidates"]
    return result
