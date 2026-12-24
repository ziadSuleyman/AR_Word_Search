"""Conservative fallback for missing straight-line words."""

from .word_search import DIRECTIONS, search_words


def _check_path(reading, word, path, max_confidence, max_gap, min_score):
    changes = []
    for pos, target in zip(path, word):
        observed = reading["letters"][pos]
        if observed == target:
            continue
        confidence = float(reading["confidence"][pos])
        if observed is None or len(changes) >= 2 or confidence > max_confidence:
            return None
        for rank, option in enumerate(reading["candidates"][pos][1:3], 2):
            if option["letter"] != target:
                continue
            score = option["score"]
            if score < min_score or confidence - score > max_gap:
                return None
            changes.append(dict(cell=pos, observed=observed, target=target,
                                rank=rank, confidence=confidence, score=score))
            break
        else:
            return None
    # Require at least two direct matches and at least half of the word intact.
    if not changes or len(word) - len(changes) < max(2, (len(word)+1)//2):
        return None
    return changes


def search_with_fallback(reading, words, *, max_confidence=.90, max_gap=.07, min_score=.75):
    """Keep all exact hits. Accept only a unique plausible segment per missed word."""
    grid = reading["letters"]
    rows, cols = grid.shape
    hits = search_words(grid, words)
    for hit in hits:
        if hit["found"]:
            hit["status"] = "exact"
            continue
        word = hit["word"]
        possible = {}
        for r in range(rows):
            for c in range(cols):
                # A changed first letter must itself be an eligible candidate.
                if grid[r,c] != word[0] and not any(
                    opt["letter"] == word[0] for opt in reading["candidates"][r,c][1:3]
                ):
                    continue
                for dr, dc in DIRECTIONS:
                    end = (r + (len(word)-1)*dr, c + (len(word)-1)*dc)
                    if not (0 <= end[0] < rows and 0 <= end[1] < cols):
                        continue
                    path = [(r+i*dr, c+i*dc) for i in range(len(word))]
                    changes = _check_path(reading, word, path, max_confidence, max_gap, min_score)
                    if changes:
                        key = tuple(sorted((path[0], end))) if word == word[::-1] else (path[0], end)
                        possible[key] = dict(start=(r,c), direction=(dr,dc), cells=path,
                                             substitutions=changes)
        if len(possible) == 1:
            hit.update(found=True, status="uncertain", matches=list(possible.values()))
        else:
            hit["status"] = "ambiguous" if possible else "missing"
    return hits
