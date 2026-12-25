
import cv2
import numpy as np

from .optical_flow import OpticalFlowTracker
from .homography import estimate_homography, transform_corners


class BoardTracker:
    def __init__(self, min_matches=8, max_error=3.0):
        self.optical_flow = OpticalFlowTracker()
        self.min_matches = min_matches
        self.max_error = max_error

        self.board_corners = None
        self.is_initialized = False

    def initialize(self, frame, board_corners):
        self.board_corners = np.asarray(
            board_corners, dtype=np.float32
        ).reshape(4, 2)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        polygon = self.board_corners.astype(np.int32)
        cv2.fillConvexPoly(mask, polygon, 255)

        points_count = self.optical_flow.initialize(frame, mask=mask)

        self.is_initialized = points_count >= self.min_matches

        if not self.is_initialized:
            self.reset()

        return points_count

    def update(self, frame):
        if not self.is_initialized:
            return None, {
                "success": False,
                "reason": "Tracker is not initialized",
                "matches": 0,
                "inliers": 0
            }

        old_points, new_points, matches = self.optical_flow.track(frame)

        if matches < self.min_matches:
            self.is_initialized = False

            return None, {
                "success": False,
                "reason": "Not enough tracked points",
                "matches": matches,
                "inliers": 0
            }

        H, inlier_mask, inliers = estimate_homography(
            old_points,
            new_points,
            min_matches=self.min_matches,
            ransac_threshold=self.max_error
        )

        if H is None:
            self.is_initialized = False

            return None, {
                "success": False,
                "reason": "Homography estimation failed",
                "matches": matches,
                "inliers": inliers
            }

        updated_corners = transform_corners(self.board_corners, H)
        if not self._valid_corners(updated_corners, frame.shape):
            self.is_initialized = False

            return None, {
                "success": False,
                "reason": "Invalid board geometry",
                "matches": matches,
                "inliers": inliers
            }

        self.board_corners = updated_corners.astype(np.float32)

        return self.board_corners.copy(), {
            "success": True,
            "reason": "Tracking successful",
            "matches": matches,
            "inliers": inliers
        }

    @staticmethod
    def _valid_corners(corners, frame_shape):
        corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)

        height, width = frame_shape[:2]

        if not np.all(np.isfinite(corners)):
            return False
        area = abs(cv2.contourArea(corners))

        if area < 1000:
            return False
        margin_x = width * 0.5
        margin_y = height * 0.5

        if np.any(corners[:, 0] < -margin_x):
            return False

        if np.any(corners[:, 0] > width + margin_x):
            return False

        if np.any(corners[:, 1] < -margin_y):
            return False

        if np.any(corners[:, 1] > height + margin_y):
            return False

        return True

    def reset(self):
        self.optical_flow.reset()
        self.board_corners = None
        self.is_initialized = False
