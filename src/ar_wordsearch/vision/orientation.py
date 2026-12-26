"""Resolve reading orientation after T2 and retain the original cell indices."""

import numpy as np

from ..solver.word_search import search_words
from ..solver.tolerant_search import search_with_fallback
from .letter_recognition import recognize_grid


def rotate_patches(patches, turns):
    """Rotate the grid and the pixels inside each crop counterclockwise."""
    return np.rot90(np.rot90(patches, turns, axes=(0, 1)), turns, axes=(2, 3))


def resolve_orientation(patches, templates, words, *, tolerant=False, mode="baseline", max_gap=.07):
    """Return the unique positive winner or an unresolved result on a tie.

    Reading and matches use corrected coordinates. Each match also carries
    source_cells in T2 order for projection using grid['cells'].
    Optional fallback runs only after exact matches have chosen the orientation.
    """
    words = list(words)
    counts = {}
    winner = None
    best = 0
    for turns in range(4):
        rotated = rotate_patches(patches, turns)
        reading = recognize_grid(rotated, templates) if mode == "baseline" else recognize_grid(rotated, templates, mode=mode)
        hits = search_words(reading["letters"], words)
        count = len({hit["word"] for hit in hits if hit["found"]})
        counts[90 * turns] = count
        if count > best:
            best = count
            winner = turns, reading, hits
        elif count == best:
            winner = None

    if winner is None:
        return dict(rotation_ccw=None, counts=counts, reading=None, hits=[])

    turns, reading, hits = winner
    if tolerant:
        hits = search_with_fallback(reading, words, max_gap=max_gap)
    attach_source_cells(hits, patches.shape[:2], turns)
    return dict(rotation_ccw=90 * turns, counts=counts, reading=reading, hits=hits)


def attach_source_cells(hits, shape, turns):
    """Map corrected paths back to the original T2 cell order in place."""
    ids = np.arange(np.prod(shape)).reshape(shape)
    source = np.rot90(ids, turns)
    for hit in hits:
        for match in hit["matches"]:
            match["source_cells"] = [
                divmod(int(source[pos]), shape[1]) for pos in match["cells"]
            ]