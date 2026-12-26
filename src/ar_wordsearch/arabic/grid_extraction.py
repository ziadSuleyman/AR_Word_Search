
import cv2
import numpy as np

from .grid_detection import group_lines


def extract_arabic_cells(image, margin=3, return_coordinates=False):
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    horizontal = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        15, 8
    )

    vertical = horizontal.copy()

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (40, 1)
    )

    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, 40)
    )

    horizontal = cv2.morphologyEx(
        horizontal, cv2.MORPH_OPEN, horizontal_kernel
    )

    vertical = cv2.morphologyEx(
        vertical, cv2.MORPH_OPEN, vertical_kernel
    )

    horizontal_projection = np.sum(horizontal > 0, axis=1)
    vertical_projection = np.sum(vertical > 0, axis=0)

    h_indices = np.where(
        horizontal_projection >= gray.shape[1] * 0.7
    )[0]

    v_indices = np.where(
        vertical_projection >= gray.shape[0] * 0.7
    )[0]

    h_lines = group_lines(h_indices)
    v_lines = group_lines(v_indices)

    rows = len(h_lines) - 1
    cols = len(v_lines) - 1

    if rows < 1 or cols < 1:
        raise ValueError("Could not detect a valid grid.")

    cells = []
    cell_coordinates = []

    for r in range(rows):
        row_cells = []
        row_coordinates = []

        y1 = h_lines[r][1] + margin
        y2 = h_lines[r + 1][0] - margin

        for c in range(cols):
            x1 = v_lines[c][1] + margin
            x2 = v_lines[c + 1][0] - margin

            cell = image[y1:y2, x1:x2].copy()

            if cell.size == 0:
                raise ValueError(
                    f"Empty cell detected at ({r}, {c})."
                )

            row_cells.append(cell)

            row_coordinates.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            })

        cells.append(row_cells)
        cell_coordinates.append(row_coordinates)

    cell_shapes = [
        cell.shape[:2]
        for row_cells in cells
        for cell in row_cells
    ]

    heights = [shape[0] for shape in cell_shapes]
    widths = [shape[1] for shape in cell_shapes]

    print("Grid dimensions:", rows, "x", cols)
    print("Cell height range:", min(heights), "-", max(heights))
    print("Cell width range:", min(widths), "-", max(widths))

    if return_coordinates:
        return cells, cell_coordinates

    return cells
