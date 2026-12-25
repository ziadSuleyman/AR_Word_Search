
import numpy as np
from collections import Counter


class TemporalVoting:

    def __init__(self, required_frames=5, min_confidence=0.60,
                 min_agreement=0.70):

        self.required_frames = required_frames
        self.min_confidence = min_confidence
        self.min_agreement = min_agreement

        self.reset()

    def reset(self):
        self.readings = []
        self.confidences = []
        self.grid_shape = None

    def add_reading(self, result):

        letters = np.asarray(result["letters"], dtype=object)
        confidence = np.asarray(result["confidence"], dtype=float)

        if letters.ndim != 2 or confidence.shape != letters.shape:
            raise ValueError("Invalid recognition result dimensions.")

        if self.grid_shape is None:
            self.grid_shape = letters.shape

        elif letters.shape != self.grid_shape:
            raise ValueError("Grid dimensions changed. Reset voting first.")

        self.readings.append(letters.copy())
        self.confidences.append(confidence.copy())

        return self.get_result()

    def get_result(self):

        if not self.readings:
            return {
                "stable": False,
                "frames": 0,
                "letters": None,
                "agreement": None,
                "confidence": None
            }

        rows, cols = self.grid_shape

        voted_letters = np.empty((rows, cols), dtype=object)
        agreement = np.zeros((rows, cols), dtype=float)
        avg_confidence = np.zeros((rows, cols), dtype=float)

        for r in range(rows):
            for c in range(cols):

                valid = []

                for frame_letters, frame_conf in zip(
                    self.readings, self.confidences
                ):
                    letter = frame_letters[r, c]
                    score = frame_conf[r, c]

                    if score >= self.min_confidence:
                        valid.append(str(letter))

                if valid:
                    counts = Counter(valid)
                    best_letter, best_count = counts.most_common(1)[0]

                    voted_letters[r, c] = best_letter
                    agreement[r, c] = best_count / len(valid)
                else:
                    voted_letters[r, c] = None
                    agreement[r, c] = 0.0

                avg_confidence[r, c] = np.mean(
                    [conf[r, c] for conf in self.confidences]
                )

        stable = (
            len(self.readings) >= self.required_frames
            and np.all(agreement >= self.min_agreement)
        )

        return {
            "stable": stable,
            "frames": len(self.readings),
            "letters": voted_letters,
            "agreement": agreement,
            "confidence": avg_confidence
        }
