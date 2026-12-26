import cv2
import numpy as np


def detect_dot_centers(dots_mask, min_distance=4.5):

    if dots_mask is None or dots_mask.size == 0:
        raise ValueError("Dots mask is empty.")

    distance = cv2.distanceTransform(
        dots_mask,
        cv2.DIST_L2,
        5
    )

    max_distance = distance.max()

    if max_distance == 0:
        return []

    local_max = cv2.dilate(
        distance,
        np.ones((3, 3), dtype=np.uint8)
    )

    peaks = (
        (distance == local_max) &
        (distance >= 0.5 * max_distance) &
        (distance > 0)
    ).astype(np.uint8)

    count, labels, stats, centers = (
        cv2.connectedComponentsWithStats(
            peaks,
            connectivity=8
        )
    )

    candidates = []

    for x, y in centers[1:]:

        height = float(distance[int(y), int(x)])

        candidates.append({
            "center": (float(x), float(y)),
            "height": height
        })

    candidates.sort(
        key=lambda item: item["height"],
        reverse=True
    )

    selected = []

    for candidate in candidates:

        x, y = candidate["center"]

        is_duplicate = any(
            np.linalg.norm(
                np.array([x, y]) -
                np.array(item["center"])
            ) < min_distance
            for item in selected
        )

        if not is_duplicate:
            selected.append(candidate)

    return selected


def extract_dot_features(dots, body_center_y=None):

    if dots is None:
        raise ValueError("Dots cannot be None.")

    if body_center_y is None:
        raise ValueError("Body center is required.")

    above_count = sum(
        dot["center"][1] < body_center_y
        for dot in dots
    )

    below_count = sum(
        dot["center"][1] >= body_center_y
        for dot in dots
    )

    return {
        "dot_count": len(dots),
        "above_count": above_count,
        "below_count": below_count
    }