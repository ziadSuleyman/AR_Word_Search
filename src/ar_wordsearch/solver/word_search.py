"""Exact straight-line search in image coordinates (row, column)."""

DIRECTIONS = tuple((dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc)


def _matches(grid, word):
    rows, cols = len(grid), len(grid[0])
    seen = set()
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] != word[0]:
                continue
            for dr, dc in DIRECTIONS:
                end_r = r + (len(word) - 1) * dr
                end_c = c + (len(word) - 1) * dc
                if not (0 <= end_r < rows and 0 <= end_c < cols):
                    continue
                path = [(r+i*dr, c+i*dc) for i in range(len(word))]
                if not all(grid[y][x] == ch for (y, x), ch in zip(path, word)):
                    continue
                # A palindrome seen in reverse covers the same segment.
                segment = tuple(sorted((path[0], path[-1])))
                if segment in seen:
                    continue
                seen.add(segment)
                yield {"start": (r, c), "direction": (dr, dc) if len(word) > 1 else (0, 0),
                       "cells": path}


def search_words(grid, words):
    """Return one result per input word with all its distinct occurrences."""
    if not len(grid) or not len(grid[0]) or any(len(row) != len(grid[0]) for row in grid):
        raise ValueError("Expected a non-empty rectangular grid")
    results = []
    for word in words:
        if not word:
            raise ValueError("Empty search word")
        matches = list(_matches(grid, word))
        results.append({"word": word, "found": bool(matches), "matches": matches})
    return results
