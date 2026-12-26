SEARCH_DIRECTIONS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1)
]


def search_word(grid, word):
    rows, cols = grid.shape
    word_length = len(word)
    matches = []

    for r in range(rows):
        for c in range(cols):
            for dr, dc in SEARCH_DIRECTIONS:

                end_r = r + (word_length - 1) * dr
                end_c = c + (word_length - 1) * dc

                if not (
                    0 <= end_r < rows and
                    0 <= end_c < cols
                ):
                    continue

                matched = True

                for i, char in enumerate(word):
                    current_r = r + i * dr
                    current_c = c + i * dc

                    if grid[current_r, current_c] != char:
                        matched = False
                        break

                if matched:
                    matches.append({
                        "word": word,
                        "start": (r, c),
                        "end": (end_r, end_c),
                        "direction": (dr, dc)
                    })

    return matches


def search_words(grid, words):
    all_matches = {}

    for word in words:
        all_matches[word] = search_word(grid, word)

    return all_matches