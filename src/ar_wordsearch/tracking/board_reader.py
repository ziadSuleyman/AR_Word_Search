"""Incremental T4 reading for an aligned grid from a single tracking lock."""
from time import perf_counter
import cv2
import numpy as np

from .board_identity import BoardIdentityManager
from .temporal_voting import TemporalVoting
from ..solver.word_search import search_words
from ..solver.pipeline import solve_grid
from ..solver.tolerant_search import search_with_fallback
from ..vision.cell_extraction import extract_cells
from ..vision.letter_recognition import recognize_grid
from ..vision.motion_blur_detection import AdaptiveFocus, calculate_blur_score, DEFAULT_BLUR_THRESHOLD
from ..vision.orientation import rotate_patches, attach_source_cells


def normalize_board(warped):
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    background = cv2.GaussianBlur(gray, (51, 51), 0)
    normalized = cv2.divide(gray, background, scale=float(np.median(background)))
    binary = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


class BoardReader:
    def __init__(self, bank, words, mode="enhanced", normalize=True,
                 threshold=DEFAULT_BLUR_THRESHOLD, adaptive=False, continuous=False, fusion=None):
        self.fusion = fusion
        self.continuous = continuous
        self.adaptive = adaptive
        self.bank, self.words, self.mode = bank, list(words), mode
        self.normalize, self.threshold = normalize, threshold
        self.votes = TemporalVoting(required_frames=5)
        self.identity = BoardIdentityManager()
        self.reset()

    def reset(self):
        """Invalidate the solution on tracking loss or a new lock."""
        self.votes.reset()
        self.identity.reset()
        self.focus = AdaptiveFocus() if self.adaptive else None
        self.pending = self.turns = self.confirmed = self.score = None
        self._hits = []
        self.previous_vote = None
        self.use_raw = False
        self.prefer_fusion = False
        self.probes = 0
        self.last_times = {}

    @property
    def hits(self):
        """Hide old paths while a different board awaits confirmation."""
        return [] if self.pending is not None else self._hits

    def process(self, aligned):
        """Return the frame decision and any completed five-reading batch."""
        self.last_times = {}
        warped = aligned["warped"]
        self.score = calculate_blur_score(warped)
        accepted = self.focus.accepts(aligned) if self.adaptive else self.score >= self.threshold
        if not accepted:
            return "blurred", None
        if self.continuous and self.mode == "batch":
            return self._fast_read(aligned)
        if self.turns is None:
            angle = solve_grid(aligned, self.bank, self.words, mode=self.mode)["rotation_ccw"]
            if angle is None:
                return "unresolved", None
            self.turns = angle // 90
        if self.normalize:
            aligned = dict(aligned, warped=normalize_board(warped))
        patches = extract_cells(aligned)
        reading = recognize_grid(rotate_patches(patches, self.turns), self.bank, mode=self.mode)
        if self.continuous:
            return self.update_live(reading, patches.shape[:2])
        vote = self.votes.add_reading(reading)
        if vote["frames"] < self.votes.required_frames:
            return "reading", None
        self.votes.reset()
        if not vote["stable"]:
            self.pending = None
            return "unstable", vote
        matrix = vote["letters"]
        initial = self.identity.confirmed_matrix is None
        if not initial and self.identity.compare_matrix(matrix)["same_board"]:
            self.pending = None
            self.confirmed = vote
            return "unchanged", vote
        if not initial and not np.array_equal(matrix, self.pending):
            self.pending = matrix.copy()
            return "difference", vote
        self.identity.confirm_matrix(matrix)
        self.pending = None
        self.confirmed = vote
        self._hits = search_with_fallback(vote, self.words, max_gap=.02)
        attach_source_cells(self.hits, patches.shape[:2], self.turns)
        return ("confirmed" if initial else "replacement"), vote

    def update_live(self, reading, source_shape):
        """Keep a rolling window per lock and search only supported cells."""
        old = self.previous_vote
        if old is not None:
            compare = old["reliable"] & (reading["confidence"] >= self.votes.min_confidence)
            # Avoid mixing two boards while waiting for the window to expire.
            if compare.sum() >= compare.size / 2:
                disagreement = reading["letters"][compare] != old["letters"][compare]
                if disagreement.mean() > .25:
                    score, focus = self.score, self.focus
                    self.reset()
                    self.score, self.focus = score, focus
                    return "recheck", None
        vote = self.votes.add_reading(reading)
        self.previous_vote = vote
        if vote["frames"] < self.votes.required_frames:
            return "reading", vote
        safe = dict(vote, letters=np.where(vote["reliable"], vote["letters"], None))
        self._hits = search_with_fallback(safe, self.words, max_gap=.02)
        attach_source_cells(self._hits, source_shape, self.turns)
        if vote["stable"]:
            self.confirmed = vote
            self.identity.confirm_matrix(vote["letters"])
        if not any(h["found"] for h in self._hits):
            return "no_paths", vote
        return ("stable" if vote["stable"] else "partial"), vote

    def _fast_read(self, grid):
        """Use one real frame per vote, even when comparing several views."""
        t = perf_counter()
        normalized = dict(grid, warped=normalize_board(grid["warped"]))
        self.last_times["prepare"] = perf_counter() - t
        t = perf_counter()
        if self.turns is None:
            result = solve_grid(normalized, self.bank, self.words, mode=self.mode)
            if result["rotation_ccw"] is None:
                result = solve_grid(grid, self.bank, self.words, mode=self.mode)
                self.use_raw = result["rotation_ccw"] is not None
            if result["rotation_ccw"] is None and self.fusion is not None:
                result = solve_grid(grid, self.fusion, self.words, mode="fusion")
                self.prefer_fusion = result["rotation_ccw"] is not None
            self.last_times["orientation"] = perf_counter() - t
            if result["rotation_ccw"] is None:
                return "unresolved", None
            self.turns = result["rotation_ccw"] // 90
            reading = result["reading"]
        else:
            view = grid if self.use_raw or self.prefer_fusion else normalized
            reading = recognize_grid(rotate_patches(extract_cells(view), self.turns),
                                     self.fusion if self.prefer_fusion else self.bank,
                                     mode="fusion" if self.prefer_fusion else self.mode)
            self.last_times["recognition"] = perf_counter() - t
        t = perf_counter()
        patches = extract_cells(grid)
        self.retried = self.recovered = 0
        exact = search_words(reading["letters"], self.words)
        missing = not all(h["found"] for h in exact)
        if missing and self.fusion is not None and not self.prefer_fusion and self.probes < 2:
            self.probes += 1
            alt = recognize_grid(rotate_patches(patches, self.turns), self.fusion, mode="fusion")
            alternative = search_words(alt["letters"], self.words)
            def count(hits):
                return len({h["word"] for h in hits if h["found"]})
            if count(alternative) >= count(exact):
                reading = alt
                self.prefer_fusion = True
        if missing and not self.prefer_fusion:
            protected = {pos for hit in exact for match in hit["matches"] for pos in match["cells"]}
            self._recover_cells(reading, rotate_patches(patches, self.turns), protected)
        self.last_times["retry_check"] = perf_counter() - t
        t = perf_counter()
        event = self.update_live(reading, patches.shape[:2])
        self.last_times["vote_search"] = perf_counter() - t
        return event

    def _recover_cells(self, reading, patches, protected=()):
        """Retry weak glyphs in reading order. Never insert an expected word letter."""
        weak = (reading["confidence"] < .78) | (reading["margins"] < .08)
        previous = self.previous_vote
        if previous is not None:
            weak |= ((previous["support"] >= self.votes.required_frames)
                     & (~previous["reliable"] | (previous["letters"] != reading["letters"])))
        for pos in protected:
            weak[pos] = False
        self.retried = int(weak.sum())
        self.recovered = 0
        if not self.retried:
            return
        selected = patches[weak]
        h, w = selected.shape[1:3]
        gray = cv2.cvtColor(selected.reshape(-1, w, 3), cv2.COLOR_BGR2GRAY).reshape(-1,h,w)
        rim = max(1, min(h,w)//7)
        low, high = np.percentile(gray[:,rim:-rim,rim:-rim], [3,90], axis=(1,2))
        cutoff = low + .55 * (high - low)
        binary = np.where(gray < cutoff[:,None,None], 0, 255).astype(np.uint8)
        # Refit connected components after suppressing thin border fragments.
        border = max(1, rim//2)
        binary[:, :border] = binary[:, -border:] = 255
        binary[:, :, :border] = binary[:, :, -border:] = 255
        alt = recognize_grid(np.repeat(binary[None,...,None],3,axis=-1), self.bank, mode=self.mode)
        better = ((alt["confidence"][0] >= self.votes.min_confidence)
                  & (alt["confidence"][0] + alt["margins"][0] >
                     reading["confidence"][weak] + reading["margins"][weak] + .02))
        self.recovered = int(better.sum())
        for key in ("letters", "confidence", "margins", "candidates"):
            values = reading[key][weak]
            values[better] = alt[key][0,better]
            reading[key][weak] = values
