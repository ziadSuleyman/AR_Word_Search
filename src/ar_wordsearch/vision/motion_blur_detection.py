import numpy as np
import cv2
DEFAULT_BLUR_THRESHOLD = 400.0
def calculate_blur_score(image):
    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    return float(laplacian.var())


def is_motion_blurred(image, threshold=DEFAULT_BLUR_THRESHOLD):
    score = calculate_blur_score(image)

    return score < threshold


def cell_quality(image, rows, cols):
    """Estimate edge steepness relative to local contrast, excluding borders."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (cols*40, rows*40), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (3, 3), .7)
    def interiors(a):
        return a.reshape(rows, 40, cols, 40)[:, 6:-6, :, 6:-6].transpose(0, 2, 1, 3).reshape(-1, 784)
    patches = interiors(gray)
    contrast = np.ptp(patches, axis=1).astype(np.float32)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    edges = interiors(cv2.magnitude(dx, dy))
    strength = np.partition(edges, -12, axis=1)[:, -12]
    quality = np.where(contrast >= 35, strength / np.maximum(contrast, 1), 0)
    return float(np.median(quality))


class AdaptiveFocus:
    """Track recent usable edge scores per lock with a minimum quality floor."""
    def __init__(self):
        from collections import deque
        self.history = deque(maxlen=30)
        self.score = 0.
        self.limit = 1.7

    def accepts(self, grid):
        self.score = cell_quality(grid["warped"], grid["rows"], grid["cols"])
        self.limit = max(1.7, min(2., .7 * float(np.median(self.history)))) if self.history else 1.7
        self.history.append(self.score)
        return self.score >= self.limit
