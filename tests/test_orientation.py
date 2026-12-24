import unittest
from unittest.mock import patch

import numpy as np

from ar_wordsearch.vision.orientation import resolve_orientation, rotate_patches


class OrientationTests(unittest.TestCase):
    def setUp(self):
        self.tiles = np.arange(2*3*4*4).reshape(2, 3, 4, 4)

    def test_rectangular_rotation(self):
        rotated = rotate_patches(self.tiles, 1)
        self.assertEqual(rotated.shape, (3, 2, 4, 4))
        np.testing.assert_array_equal(rotated[0, 1], np.rot90(self.tiles[1, 2]))

    @patch("ar_wordsearch.vision.orientation.recognize_grid")
    def test_ties_and_absence(self, reader):
        reader.return_value = {"letters": ["CAT", "DOG"]}
        for words in (["CAT"], ["OWL"]):
            result = resolve_orientation(self.tiles, {}, words)
            self.assertIsNone(result["rotation_ccw"])
            self.assertEqual(result["hits"], [])

    @patch("ar_wordsearch.vision.orientation.recognize_grid")
    def test_unique_words_and_later_winner(self, reader):
        reader.side_effect = [{"letters": rows} for rows in (
            ["CAT", "CAT"], ["DOG", "..."], ["CAT", "DOG"], ["...", "..."]
        )]
        result = resolve_orientation(self.tiles, {}, ["CAT", "CAT", "DOG"])
        self.assertEqual(result["counts"], {0: 1, 90: 1, 180: 2, 270: 0})
        self.assertEqual(result["rotation_ccw"], 180)
        self.assertEqual(result["hits"][0]["matches"][0]["source_cells"],
                         [(1, 2), (1, 1), (1, 0)])
