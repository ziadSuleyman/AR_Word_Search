
from collections import Counter
from time import perf_counter

import cv2 as cv
import numpy as np

from ..vision.grid_detection import detect_grid
from .state_machine import StateMachine, TrackingState
from .tracker import BoardTracker


class TrackingManager:
    def __init__(self, min_matches=8, max_error=3.0):
        self.state_machine = StateMachine()
        self.tracker = BoardTracker(
            min_matches=min_matches,
            max_error=max_error
        )

        self.board_locked = False
        self.last_tracking_info = None

    @property
    def state(self):
        return self.state_machine.get_state()

    def on_board_detected(self, frame, board_corners):
        if self.state_machine.state == TrackingState.LOST:
            self.state_machine.transition(TrackingState.SEARCH)
        if self.state_machine.state != TrackingState.SEARCH:
            return False

        points_count = self.tracker.initialize(
            frame,
            board_corners
        )

        if not self.tracker.is_initialized:
            self.last_tracking_info = {
                "success": False,
                "reason": "Not enough feature points",
                "points": points_count
            }
            return False

        self.state_machine.transition(TrackingState.LOCK)
        self.board_locked = True

        self.last_tracking_info = {
            "success": True,
            "reason": "Board locked",
            "points": points_count
        }

        return True

    def confirm_read(self):
        if self.state_machine.state != TrackingState.LOCK:
            return False

        self.state_machine.transition(TrackingState.READ)
        return True

    def start_tracking(self):
        if self.state_machine.state != TrackingState.READ:
            return False

        self.state_machine.transition(TrackingState.TRACK)
        return True

    def update(self, frame):
        if self.state_machine.state != TrackingState.TRACK:
            return None, {
                "success": False,
                "reason": f"Cannot track in {self.state} state"
            }

        corners, info = self.tracker.update(frame)
        self.last_tracking_info = info

        if corners is None:
            self.tracker.reset()
            self.board_locked = False

            self.state_machine.transition(TrackingState.LOST)

            return None, info

        return corners, info

    def on_board_lost(self):
        current_state = self.state_machine.state

        if current_state in {
            TrackingState.LOCK,
            TrackingState.READ,
            TrackingState.TRACK
        }:
            self.tracker.reset()
            self.board_locked = False

            self.state_machine.transition(TrackingState.LOST)
            return True

        return False

    def reset(self):
        self.tracker.reset()
        self.board_locked = False
        self.last_tracking_info = None

        self.state_machine.reset()

    def get_status(self):
        return {
            "state": self.state,
            "board_locked": self.board_locked,
            "tracking_info": self.last_tracking_info
        }


class TrackingSession:
    """Detect, track and verify the same board against a fixed visual reference."""

    def __init__(self, check_every=20, min_similarity=.45, max_offset=.05, contrast=True):
        self.manager = TrackingManager()
        self.check_every = check_every
        self.min_similarity = min_similarity
        self.max_offset = max_offset
        self.contrast = contrast
        self.counts = Counter()
        self.seconds = Counter()
        self.reference = None
        self.grid = None
        self.age = 0

    @staticmethod
    def _appearance(frame, corners):
        # Compare interior detail rather than a strong border or a lighting gradient.
        dst = np.float32([[0, 0], [159, 0], [159, 159], [0, 159]])
        H = cv.getPerspectiveTransform(np.float32(corners), dst)
        patch = cv.warpPerspective(frame, H, (160, 160))
        gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY).astype(np.float32)
        detail = cv.GaussianBlur(gray, (3, 3), 0) - cv.GaussianBlur(gray, (15, 15), 0)
        return detail[6:-6, 6:-6]

    def _detect(self, frame, info):
        start = perf_counter()
        grid, debug = detect_grid(frame)
        info["candidates"] = len(debug["candidates"])
        info["valid_previews"] = sum(s is not None for _, _, s in debug["candidates"])
        info["contrast"] = False
        if grid is None and self.contrast and self.counts["search"] % 4 == 0:
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            enhanced = cv.createCLAHE(clipLimit=2.0).apply(gray)
            grid, debug = detect_grid(cv.cvtColor(enhanced, cv.COLOR_GRAY2BGR))
            info["contrast"] = True
            info["candidates"] += len(debug["candidates"])
            info["valid_previews"] += sum(s is not None for _, _, s in debug["candidates"])
            self.counts["contrast_attempts"] += 1
            if grid is not None:
                self.counts["contrast_locks_detected"] += 1
        self.seconds["detection"] += perf_counter() - start
        return grid

    def process(self, frame):
        m = self.manager
        info = {}
        corners = None
        if m.state != "TRACK":
            self.counts["search"] += 1
            grid = self._detect(frame, info)
            if grid is None:
                info["reason"] = "No quadrilateral" if not info["candidates"] else "Grid rejected"
            elif not m.on_board_detected(frame, grid["frame_corners"]):
                info.update(m.last_tracking_info)
                self.counts["init_failures"] += 1
            else:
                m.confirm_read()
                m.start_tracking()
                corners = grid["frame_corners"]
                self.grid = grid
                self.reference = self._appearance(frame, corners)
                self.age = 0
                self.counts["locks"] += 1
                info.update(m.last_tracking_info, score=grid["score"])
        else:
            self.counts["updates"] += 1
            start = perf_counter()
            corners, info = m.update(frame)
            self.seconds["flow"] += perf_counter() - start
            if corners is None:
                self.counts["flow_failures"] += 1
            else:
                self.age += 1
                patch = self._appearance(frame, corners)
                sim = float(cv.matchTemplate(patch, self.reference, cv.TM_CCOEFF_NORMED)[0, 0])
                info["similarity"] = sim
                reason = None
                if not cv.isContourConvex(corners) or sim < self.min_similarity:
                    reason = "Appearance changed"
                elif sim < .75 or (self.check_every and self.age % self.check_every == 0):
                    self.counts["checks"] += 1
                    start = perf_counter()
                    fresh, _ = detect_grid(frame)
                    self.seconds["checks"] += perf_counter() - start
                    if fresh is None and sim < .75:
                        reason = "Unconfirmed motion"
                    elif fresh is not None:
                        # T2 may start its corner ordering at a different vertex.
                        offset = min(np.linalg.norm(corners - np.roll(fresh["frame_corners"], k, axis=0),
                                                    axis=1).max() for k in range(4))
                        if offset > self.max_offset * np.sqrt(abs(cv.contourArea(corners))):
                            reason = "Corner drift"
                if reason:
                    self.counts["rejected"] += 1
                    m.on_board_lost()
                    corners = None
                    info.update(success=False, reason=reason)
                else:
                    self.counts["tracked"] += 1
        if corners is None:
            self.grid = None
        return dict(success=corners is not None, corners=corners, state=m.state,
                    tracking_info=info)

    def summary(self):
        c = self.counts
        return dict(search_frames=c["search"], locks=c["locks"], recoveries=max(0, c["locks"]-1),
                    init_failures=c["init_failures"], updates=c["updates"], tracked=c["tracked"],
                    tracking_failures=c["flow_failures"], validation_failures=c["rejected"],
                    verification_checks=c["checks"], contrast_attempts=c["contrast_attempts"],
                    contrast_detections=c["contrast_locks_detected"],
                    detection_ms=round(1000*self.seconds["detection"]/max(1,c["search"]),2),
                    flow_ms=round(1000*self.seconds["flow"]/max(1,c["updates"]),2))
