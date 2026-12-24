"""Generate normalized A-Z reference glyphs using OpenCV fonts."""

from string import ascii_uppercase

import cv2 as cv
import numpy as np

from .character_processing import normalize_character


FONTS = {
    "Simplex": cv.FONT_HERSHEY_SIMPLEX,
    "Duplex": cv.FONT_HERSHEY_DUPLEX,
    "Complex": cv.FONT_HERSHEY_COMPLEX,
    "Triplex": cv.FONT_HERSHEY_TRIPLEX,
}


def generate_templates():
    """Return one normalized mask per font and uppercase letter."""
    templates = {}
    for name, font in FONTS.items():
        glyphs = {}
        for letter in ascii_uppercase:
            cell = np.full((80, 80), 255, np.uint8)
            (w, h), _ = cv.getTextSize(letter, font, 1.6, 3)
            origin = ((80 - w) // 2, (80 + h) // 2)
            cv.putText(cell, letter, origin, font, 1.6, 0, 3, cv.LINE_AA)
            glyphs[letter] = normalize_character(cell)
        templates[name] = glyphs
    return templates
