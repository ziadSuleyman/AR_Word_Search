"""T3 entry point. Reuse a template bank across stable captures."""

from ..vision.cell_extraction import extract_cells
from ..vision.orientation import resolve_orientation


def solve_grid(grid, templates, words, *, mode="enhanced"):
    """Solve a detected T2 grid, keeping exact and uncertain paths distinct.

    For G3 pass generate_print_templates() and mode="fusion".
    If rotation_ccw is None, wait for another frame before projecting anything.
    """
    return resolve_orientation(extract_cells(grid), templates, words,
                               mode=mode, tolerant=True, max_gap=.02)
