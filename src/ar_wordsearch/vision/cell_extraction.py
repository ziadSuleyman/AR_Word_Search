"""Cell crops for letter recognition."""


def extract_cells(grid):
    """Return a view indexed by [row, column, y, x, channel] for T3."""
    rows, cols = grid["rows"], grid["cols"]
    warped = grid["warped"]
    size = warped.shape[0] // rows
    return warped.reshape(rows, size, cols, size, 3).swapaxes(1, 2)
