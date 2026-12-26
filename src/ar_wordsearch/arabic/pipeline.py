
from .grid_extraction import extract_arabic_cells
from .grid_reader import read_arabic_grid
from .word_search import search_words
from .reference_loader import load_arabic_reference


class ArabicWordSearchPipeline:

    def __init__(
        self,
        reference_path,
        rules_path,
        similarity_threshold=0.0
    ):
        (
            self.reference_masks,
            self.reference_labels,
            self.character_rules
        ) = load_arabic_reference(
            reference_path,
            rules_path
        )

        self.similarity_threshold = similarity_threshold

    def process(self, image, words):

        if image is None or image.size == 0:
            raise ValueError("Input image is empty.")

        if not words:
            raise ValueError("Word list cannot be empty.")

        # Step 1: Extract cells and their coordinates
        cells, cell_coordinates = extract_arabic_cells(
            image,
            return_coordinates=True
        )

        # Step 2: Recognize characters
        recognized_grid = read_arabic_grid(
            cells=cells,
            reference_masks=self.reference_masks,
            reference_labels=self.reference_labels,
            character_rules=self.character_rules,
            similarity_threshold=self.similarity_threshold
        )

        # Step 3: Search for words
        word_results = search_words(
            recognized_grid,
            words
        )

        # Step 4: Map word positions to image coordinates
        for word, matches in word_results.items():

            for match in matches:

                start_row, start_col = match["start"]
                end_row, end_col = match["end"]

                start_cell = cell_coordinates[start_row][start_col]
                end_cell = cell_coordinates[end_row][end_col]

                match["start_pixel"] = (
                    (start_cell["x1"] + start_cell["x2"]) // 2,
                    (start_cell["y1"] + start_cell["y2"]) // 2
                )

                match["end_pixel"] = (
                    (end_cell["x1"] + end_cell["x2"]) // 2,
                    (end_cell["y1"] + end_cell["y2"]) // 2
                )

        # Step 5: Return complete results
        return {
            "grid": recognized_grid,
            "rows": recognized_grid.shape[0],
            "columns": recognized_grid.shape[1],
            "cell_coordinates": cell_coordinates,
            "words": word_results
        }
