
import numpy as np
from collections import Counter, deque


class TemporalVoting:

    def __init__(self, required_frames=5, min_confidence=0.60,
                 min_agreement=0.70, window=30):
        if required_frames < 1 or window < required_frames:
            raise ValueError('Window must cover the required frames')
        self.window = window

        self.required_frames = required_frames
        self.min_confidence = min_confidence
        self.min_agreement = min_agreement

        self.reset()

    def reset(self):
        self.readings = deque(maxlen=self.window)
        self.confidences = deque(maxlen=self.window)
        self.options = deque(maxlen=self.window)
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

        options = result.get("candidates")
        if options is not None and options.shape != letters.shape:
            raise ValueError("Invalid candidate dimensions.")
        self.options.append(options)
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

        letters = np.full(self.grid_shape, None, dtype=object)
        agreement = np.zeros(self.grid_shape)
        confidence = np.zeros(self.grid_shape)
        candidates = np.empty(self.grid_shape, dtype=object)
        support = np.zeros(self.grid_shape, dtype=int)
        for pos in np.ndindex(self.grid_shape):
            votes, scores = Counter(), Counter()
            for matrix, conf, options in zip(self.readings, self.confidences, self.options):
                label, score = matrix[pos], conf[pos]
                if label is None or not np.isfinite(score) or score < self.min_confidence:
                    continue
                votes[label] += 1
                support[pos] += 1
                frame_scores = {item["letter"]: item["score"] for item in options[pos]} if options is not None else {}
                frame_scores[label] = score
                scores.update(frame_scores)

            candidates[pos] = []
            if not votes:
                continue
            # Majority first. Break a tie with cumulative evidence, never insertion order.
            most = max(votes.values())
            agreement[pos] = most / support[pos]
            tied = sorted((ch for ch in votes if votes[ch] == most),
                          key=lambda ch: -scores[ch])
            if len(tied) > 1 and np.isclose(scores[tied[0]], scores[tied[1]]):
                continue
            winner = tied[0]
            letters[pos] = winner
            # Missing top-three evidence contributes zero. Keep non-negative
            # search gaps even if another label had higher cumulative support.
            confidence[pos] = scores[winner] / support[pos]
            alternatives = sorted((ch for ch in scores if ch != winner and scores[ch] <= scores[winner]),
                                  key=lambda ch: (-scores[ch], ch))
            candidates[pos] = [
                dict(letter=ch, score=float(scores[ch] / support[pos]))
                for ch in [winner] + alternatives[:2]
            ]
        reliable = ((support >= self.required_frames) & (agreement >= self.min_agreement)
                    & (letters != None))
        return dict(stable=bool(reliable.all()), frames=len(self.readings),
                    letters=letters, agreement=agreement, confidence=confidence,
                    candidates=candidates, support=support, reliable=reliable)
