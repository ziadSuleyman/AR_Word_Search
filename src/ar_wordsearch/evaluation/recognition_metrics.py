"""Cell-level evaluation for a fixed A-Z alphabet."""

from string import ascii_uppercase

import cv2 as cv
import numpy as np
import pandas as pd


def confusion_matrix(scores):
    """Rows are true labels. Keep abstentions separate from the 26 letters."""
    alphabet = list(ascii_uppercase)
    if not scores.actual.isin(alphabet).all() or not scores.predicted.dropna().isin(alphabet).all():
        raise ValueError("Expected A-Z reference and prediction labels")
    matrix = pd.crosstab(scores.actual, scores.predicted).reindex(
        index=alphabet, columns=alphabet, fill_value=0
    )
    count = scores.actual.value_counts().reindex(alphabet, fill_value=0)
    stats = pd.DataFrame({"total": count, "correct": np.diag(matrix),
                          "missed": count - matrix.sum(axis=1)})
    stats["recall_pct"] = (100 * stats.correct / count.replace(0, np.nan)).round(2)
    return matrix, stats


def rank_reference(mask, templates, actual):
    """Find the true letter's best template even when it falls outside the top three."""
    best = {}
    for font, letters in templates.items():
        for letter, template in letters.items():
            score = float(cv.matchTemplate(mask, template, cv.TM_CCOEFF_NORMED)[0, 0])
            if letter not in best or score > best[letter][0]:
                best[letter] = (score, font)
    order = sorted(best, key=lambda letter: (-best[letter][0], letter))
    score, font = best[actual]
    return order.index(actual) + 1, score, font


def hole_count(mask):
    """Count enclosed background regions for visual diagnosis only."""
    _, hierarchy = cv.findContours(mask, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    return 0 if hierarchy is None else int((hierarchy[0, :, 3] >= 0).sum())
