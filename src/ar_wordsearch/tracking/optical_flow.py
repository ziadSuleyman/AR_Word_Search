import cv2
import numpy as np

class OpticalFlowTracker:

    def __init__(
        self,
        max_corners=200,
        quality_level=0.01,
        min_distance=7,
        block_size=7
    ):
        self.feature_params = {
            "maxCorners": max_corners,
            "qualityLevel": quality_level,
            "minDistance": min_distance,
            "blockSize": block_size
        }

        self.lk_params = {
            "winSize": (21, 21),
            "maxLevel": 3,
            "criteria": (
                cv2.TERM_CRITERIA_EPS |
                cv2.TERM_CRITERIA_COUNT,
                30,
                0.01
            )
        }

        self.previous_gray = None
        self.previous_points = None

    def initialize(self, frame, mask=None):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        points = cv2.goodFeaturesToTrack(
            gray,
            mask=mask,
            **self.feature_params
        )

        self.previous_gray = gray
        self.previous_points = points

        return 0 if points is None else len(points)

    def track(self, frame):
        if self.previous_gray is None:
            raise RuntimeError("Tracker is not initialized.")

        if self.previous_points is None:
            return None, None, 0

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        next_points, status, error = cv2.calcOpticalFlowPyrLK(
            self.previous_gray,
            gray,
            self.previous_points,
            None,
            **self.lk_params
        )

        if next_points is None or status is None:
            self.previous_gray = gray
            self.previous_points = None
            return None, None, 0

        good_old = self.previous_points[status.ravel() == 1]
        good_new = next_points[status.ravel() == 1]

        self.previous_gray = gray
        self.previous_points = (
            good_new.reshape(-1, 1, 2)
            if len(good_new) > 0 else None
        )

        return good_old, good_new, len(good_new)

    def reset(self):
        self.previous_gray = None
        self.previous_points = None
