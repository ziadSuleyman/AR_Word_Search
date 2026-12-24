"""T3 entry point. Reuse a template bank across stable captures."""

from ..vision.cell_extraction import extract_cells
from ..vision.orientation import resolve_orientation


def solve_grid(grid, templates, words):
    """Solve a detected T2 grid, keeping exact and uncertain paths distinct.

    If rotation_ccw is None, wait for another frame before projecting anything.
    """
    return resolve_orientation(extract_cells(grid), templates, words,
                               mode="enhanced", tolerant=True, max_gap=.02)
