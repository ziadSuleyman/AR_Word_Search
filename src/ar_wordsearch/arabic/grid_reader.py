import numpy as np

from .component_analysis import separate_body_and_dots
from .normalization import normalize_body_mask
from .dot_analysis import extract_dot_features
from .feature_extraction import extract_body_features
from .shape_matching import find_best_shape_match
from .character_recognition import CharacterRecognizer


def read_arabic_grid(
    cells,
    reference_masks,
    reference_labels,
    character_rules,
    similarity_threshold=0.0
):
    recognizer = CharacterRecognizer(character_rules)
    rows = len(cells)

    if rows == 0:
        raise ValueError("No rows detected.")

    cols = len(cells[0])

    if cols == 0:
        raise ValueError("No columns detected.")

    if any(len(row) != cols for row in cells):
        raise ValueError("Grid cells must have consistent row lengths.")

    recognized_grid = np.empty(
        (rows, cols),
        dtype=object
    )

    for r in range(rows):
        for c in range(cols):

            components_result = separate_body_and_dots(
                cells[r][c]
            )

            normalized_body = normalize_body_mask(
                components_result["body_mask"]
            )

            body_features = extract_body_features(
                normalized_body
            )

            dot_features = extract_dot_features(
                components_result["components"]
            )

            best_match = find_best_shape_match(
                normalized_body,
                reference_masks,
                threshold=similarity_threshold
            )

            if best_match is None:
                recognized_grid[r, c] = None
                continue

            body_group = reference_labels[
                best_match["reference_index"]
            ]

            character = recognizer.recognize(
                body_group,
                dot_features
            )

            recognized_grid[r, c] = character

    return recognized_grid