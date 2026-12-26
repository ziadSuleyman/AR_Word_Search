import cv2
import numpy as np


def extract_body_features(body_mask):
    if body_mask is None or body_mask.size == 0:
        raise ValueError("Body mask is empty.")

    points = cv2.findNonZero(body_mask)

    if points is None:
        raise ValueError("No foreground pixels found.")

    x, y, w, h = cv2.boundingRect(points)

    area = cv2.countNonZero(body_mask)

    aspect_ratio = w / h if h > 0 else 0.0

    bounding_area = w * h
    extent = area / bounding_area if bounding_area > 0 else 0.0

    moments = cv2.moments(body_mask)

    hu_moments = cv2.HuMoments(moments).flatten()

    hu_features = -np.sign(hu_moments) * np.log10(
        np.abs(hu_moments) + 1e-10
    )

    features = np.concatenate([
        hu_features,
        np.array([aspect_ratio, extent], dtype=np.float32)
    ])

    return features.astype(np.float32)