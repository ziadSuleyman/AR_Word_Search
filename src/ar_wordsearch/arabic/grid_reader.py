import numpy as np

from .component_analysis import separate_body_and_dots
from .normalization import normalize_body_mask
from .dot_analysis import detect_dot_centers, extract_dot_features
from .shape_matching import dice_similarity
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

    recognized_grid = np.empty((rows, cols), dtype=object)

    for r in range(rows):
        for c in range(cols):

            components = separate_body_and_dots(cells[r][c])

            normalized_body = normalize_body_mask(
                components["body_mask"]
            )

            detected_dots = detect_dot_centers(
                components["dots_mask"]
            )

            body_center_y = (
                components["body"]["y"] +
                components["body"]["height"] / 2
            )

            dot_features = extract_dot_features(
                detected_dots,
                body_center_y=body_center_y
            )

            best_character = None
            best_similarity = -1.0

            for index, reference_mask in enumerate(reference_masks):

                similarity = dice_similarity(
                    normalized_body,
                    reference_mask
                )

                if similarity < similarity_threshold:
                    continue

                body_group = reference_labels[index]

                character = recognizer.recognize(
                    body_group,
                    dot_features
                )

                if character is None:
                    continue

                if similarity > best_similarity:
                    best_similarity = similarity
                    best_character = character

            recognized_grid[r, c] = best_character

    return recognized_grid