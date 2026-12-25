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


def generate_print_templates():
    """Extend the four OpenCV banks with packaged print styles for all A-Z."""
    from pathlib import Path
    from matplotlib import get_data_path
    from PIL import Image, ImageDraw, ImageFont

    banks = generate_templates()
    directory = Path(get_data_path()) / "fonts" / "ttf"
    for family in ("DejaVuSans", "DejaVuSerif", "DejaVuSansMono"):
        for weight in ("", "-Bold"):
            name = family + weight
            font = ImageFont.truetype(str(directory / (name + ".ttf")), 32)
            banks[name] = {}
            for letter in ascii_uppercase:
                cell = Image.new("L", (64, 64), 255)
                ImageDraw.Draw(cell).text((32, 32), letter, font=font, anchor="mm", fill=0)
                banks[name][letter] = normalize_character(np.asarray(cell))
    return banks
