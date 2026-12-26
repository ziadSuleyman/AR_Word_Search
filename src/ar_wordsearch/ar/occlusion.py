"""Mask foreground changes relative to a clear, rectified board."""
import cv2
import numpy as np


class OcclusionMask:
    def __init__(self, reference, rows, cols, threshold=42):
        self.height, self.width = reference.shape[:2]
        self.size = (cols * 20, rows * 20)
        self.threshold = threshold
        sx, sy = self.width / self.size[0], self.height / self.size[1]
        self.to_grid = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1.]])
        small = cv2.resize(reference, self.size, interpolation=cv2.INTER_AREA)
        self.reference = cv2.GaussianBlur(small, (5, 5), 1)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        self.window = np.ones((25, 25), np.uint8)
        self.textured = self._contrast(self.reference) > 45

    def _contrast(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.dilate(gray, self.window) - cv2.erode(gray, self.window)

    def detect(self, frame, inverse):
        """Return a grid-space mask. White pixels suppress highlights."""
        current = cv2.warpPerspective(frame, inverse @ self.to_grid, self.size,
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        current = cv2.GaussianBlur(current, (5, 5), 1)
        # Background dominates when only a minority of cells is covered.
        shift = np.median(current[::5, ::5].astype(np.int16)
                          - self.reference[::5, ::5], axis=(0, 1))
        adjusted = cv2.subtract(current, tuple(map(float, shift)))
        b, g, r = cv2.split(cv2.absdiff(adjusted, self.reference))
        diff = cv2.max(cv2.max(b, g), r)
        mask = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        # Detect flat objects even when their brightness matches the paper.
        flat = ((self._contrast(current) < 16) & self.textured).astype(np.uint8) * 255
        mask = cv2.bitwise_or(mask, cv2.dilate(flat, self.window))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        mask = cv2.dilate(mask, self.kernel)
        return cv2.resize(mask, (self.width, self.height), interpolation=cv2.INTER_NEAREST)

    def apply(self, frame, layer, inverse):
        """Preserve the cached layer so marks reappear when the object leaves."""
        visible = layer.copy()
        visible[:, :, 3] = cv2.subtract(layer[:, :, 3], self.detect(frame, inverse))
        return visible
