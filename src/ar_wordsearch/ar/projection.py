"""Project cached T5 highlights into a BGR camera frame."""
import cv2
import numpy as np

from .overlay import blend


def project_overlay(frame, layer, H_inv, *, mirror=False):
    """Map straight-alpha BGRA to camera coordinates and mirror the composite."""
    h, w = frame.shape[:2]
    # Nearest sampling preserves straight colors along transparent boundaries.
    projected = cv2.warpPerspective(layer, H_inv, (w, h), flags=cv2.INTER_NEAREST,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    result = frame.copy()
    x, y, width, height = cv2.boundingRect(projected[:, :, 3].copy())
    if width and height:
        region = np.s_[y:y+height, x:x+width]
        result[region] = blend(frame[region], projected[region])
    return cv2.flip(result, 1) if mirror else result


def reprojection_errors(points, H_inv, expected):
    """Euclidean pixel distances to independently supplied reference points."""
    source = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    target = np.asarray(expected, dtype=np.float64).reshape(-1, 2)
    if len(source) != len(target) or not len(target):
        raise ValueError("Expected corresponding nonempty point sets")
    actual = cv2.perspectiveTransform(source, H_inv).reshape(-1, 2)
    return np.linalg.norm(actual - target, axis=1)


class PoseSmoother:
    """Filter ordered corners, increasing responsiveness with relative motion."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None

    def update(self, corners):
        current = np.asarray(corners, dtype=np.float32).reshape(4, 2)
        if self.previous is not None:
            scale = max(1., np.sqrt(abs(cv2.contourArea(current))))
            delta = current - self.previous
            motion = np.linalg.norm(delta, axis=1).max() / scale
            # At 2% of board size per update, follow the measurement directly.
            weight = min(1., .25 + .75 * (motion / .02)**2)
            current = self.previous + weight * delta
        self.previous = current.copy()
        return current


def tracked_inverse(reference, corners):
    """Compose the fixed grid-to-image transform with current board motion."""
    src = np.asarray(reference["frame_corners"], np.float32).reshape(4, 2)
    dst = np.asarray(corners, np.float32).reshape(4, 2)
    return cv2.getPerspectiveTransform(src, dst) @ reference["H_inv"]
