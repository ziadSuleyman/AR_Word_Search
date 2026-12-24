import unittest

import numpy as np

from ar_wordsearch.solver.tolerant_search import search_with_fallback


def example(line):
    letters = np.array([list(line)], dtype=object)
    options = np.empty(letters.shape, dtype=object)
    for pos in np.ndindex(letters.shape):
        options[pos] = [{"letter": letters[pos], "score": .84},
                        {"letter": "O", "score": .82}, {"letter": "Q", "score": .80}]
    return dict(letters=letters, confidence=np.full(letters.shape,.84), candidates=options)


class FallbackTests(unittest.TestCase):
    def test_first_and_third_rank_and_no_mutation(self):
        data = example("DDCTDR")
        exact, recovered, third = search_with_fallback(data, ["DDCTDR", "DOCTOR", "QDCTDR"])
        self.assertEqual(exact["status"], "exact")
        self.assertEqual(recovered["status"], "uncertain")
        self.assertEqual(len(recovered["matches"][0]["substitutions"]), 2)
        self.assertEqual(third["matches"][0]["substitutions"][0]["rank"], 3)
        self.assertEqual("".join(data["letters"][0]), "DDCTDR")

    def test_rejections(self):
        data = example("DDCTDR")
        for word in ("OOCTOR", "XMCTDR", "OO"):
            self.assertFalse(search_with_fallback(data, [word])[0]["found"])
        data["confidence"][0,1] = .95
        self.assertFalse(search_with_fallback(data, ["DOCTOR"])[0]["found"])
        data["confidence"][0,1] = .84
        data["candidates"][0,1][1]["score"] = .60
        self.assertFalse(search_with_fallback(data, ["DOCTOR"])[0]["found"])

    def test_ambiguous_and_exact_priority(self):
        for line, expected in [("CDTCDT", "ambiguous"), ("COTCDT", "exact")]:
            hit = search_with_fallback(example(line), ["COT"])[0]
            self.assertEqual(hit["status"], expected)
