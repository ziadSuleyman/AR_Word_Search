"""Rank distinct letters by normalized correlation with T3.2 templates."""

import cv2 as cv
import numpy as np

from .character_processing import normalize_character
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


def read_cell(cell, templates, mode="baseline"):
    original = recognize_character(normalize_character(cell), templates)
    if mode == "baseline" or original["letter"] not in ("O", "D", "Q", "G"):
        return original
    mask = normalize_character(cell, threshold="lower")
    options = {"selective": (), "enhanced": ("edge", "guarded_tail")}
    revised = recognize_character(mask, templates, features=options[mode])
    return revised if revised["letter"] in ("O", "D", "Q", "G") else original


def recognize_grid(patches, templates, *, mode="baseline"):
    """Read T2 cell crops in image order, preserving missing letters as None."""
    shape = patches.shape[:2]
    result = {
        "letters": np.empty(shape, dtype=object),
        "confidence": np.zeros(shape),
        "margins": np.zeros(shape),
        "candidates": np.empty(shape, dtype=object),
    }
    for pos in np.ndindex(shape):
        reading = read_cell(patches[pos], templates, mode)
        result["letters"][pos] = reading["letter"]
        result["confidence"][pos] = reading["confidence"]
        result["margins"][pos] = reading["margin"]
        result["candidates"][pos] = reading["candidates"]
    return result
