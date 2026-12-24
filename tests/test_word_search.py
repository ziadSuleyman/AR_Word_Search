import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ar_wordsearch.io.word_loader import load_words
from ar_wordsearch.solver.word_search import search_words


class SearchTests(unittest.TestCase):
    def test_directions(self):
        for dr, dc in [(0,1),(0,-1),(1,0),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)]:
            grid = [list(".....") for _ in range(3)]
            path = [(1+i*dr, 2+i*dc) for i in (-1, 0, 1)]
            for (r, c), ch in zip(path, "CAT"):
                grid[r][c] = ch
            assert search_words(grid, ["CAT"])[0]["matches"] == [
                {"start": path[0], "direction": (dr, dc), "cells": path}
            ]


    def test_crossing_palindromes_duplicates_and_missing(self):
        results = search_words(["ABA", "B.B", "ABA"], ["ABA", "ABA", "ABC", "A"])
        assert results[0] == results[1]
        assert [len(item["matches"]) for item in results] == [4, 4, 0, 4]
        assert not results[2]["found"]
        assert not search_words(["ATC"], ["CAT"])[0]["found"]
        assert not search_words([["C", None, "T"]], ["CAT"])[0]["found"]


    def test_loader(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_path = Path(tmp.name)
        path = tmp_path / "words.txt"
        path.write_text("cat\n DOG \n\nCAT\nOWL\nBIRD", encoding="utf-8-sig")
        assert load_words(path) == ["CAT", "DOG", "CAT", "OWL", "BIRD"]
        path.write_text("CAT")
        with self.assertRaises(ValueError):
            load_words(path)
