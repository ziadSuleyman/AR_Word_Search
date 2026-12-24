import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from ar_wordsearch.io.word_loader import load_words
from ar_wordsearch.solver.pipeline import solve_grid
from ar_wordsearch.vision.character_features import geometry
from ar_wordsearch.vision.grid_detection import detect_grid
from ar_wordsearch.vision.letter_recognition import read_cell
from ar_wordsearch.vision.templates import generate_templates


class EnhancedReaderTests(unittest.TestCase):
    def test_holes(self):
        mask = np.zeros((32, 32), np.uint8)
        self.assertIsNone(geometry(mask))
        cv.rectangle(mask, (6, 4), (25, 27), 255, 2)
        self.assertEqual(geometry(mask)["holes"], 1)
        mask[12:15, 20:] = 0
        self.assertEqual(geometry(mask)["holes"], 0)

    def test_blank(self):
        self.assertIsNone(read_cell(np.full((40, 40), 255, np.uint8),
                                    generate_templates(), "enhanced")["letter"])

    def test_sports(self):
        data = Path(__file__).resolve().parents[1] / "data"
        frame = cv.imread(str(data / "test_images/t2_examples/sports_16x16.png"))
        grid, _ = detect_grid(frame)
        words = load_words(data / "ground_truth/sports_16x16.txt")
        result = solve_grid(grid, generate_templates(), words + ["ZZZZZZ"])
        self.assertEqual(result["rotation_ccw"], 0)
        self.assertEqual([h["status"] for h in result["hits"]],
                         ["exact", "exact", "uncertain", "exact", "exact", "missing"])
