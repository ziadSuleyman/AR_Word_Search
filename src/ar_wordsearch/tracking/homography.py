import cv2
import numpy as np


def estimate_homography(
    good_old,
    good_new,
    min_matches=8,
    ransac_threshold=3.0
):
    if good_old is None or good_new is None:
        return None, None, 0

    if len(good_old) < min_matches or len(good_new) < min_matches:
        return None, None, 0

    old_points = np.asarray(good_old, dtype=np.float32).reshape(-1, 1, 2)
    new_points = np.asarray(good_new, dtype=np.float32).reshape(-1, 1, 2)

    if len(old_points) != len(new_points):
        return None, None, 0

    H, mask = cv2.findHomography(
        old_points,
        new_points,
        cv2.RANSAC,
        ransac_threshold
    )

    if H is None or mask is None:
        return None, None, 0

    inlier_count = int(mask.sum())

    if inlier_count < min_matches:
        return None, mask, inlier_count

    return H, mask, inlier_count


def transform_points(points, H):
    if H is None or points is None:
        return None

    points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)

    return cv2.perspectiveTransform(points, H)


def transform_corners(corners, H):
    if corners is None or H is None:
        return None

    corners = np.asarray(corners, dtype=np.float32).reshape(1, 4, 2)

    transformed = cv2.perspectiveTransform(corners, H)

    return transformed.reshape(4, 2)


def rectify_tracked_grid(frame, reference, corners):
    """Map the current board into the original T2 crop, including its margins."""
    current = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    original = np.asarray(reference["frame_corners"], dtype=np.float32).reshape(4, 2)
    matrix = reference["H"] @ cv2.getPerspectiveTransform(current, original)
    height, width = reference["warped"].shape[:2]
    return dict(rows=reference["rows"], cols=reference["cols"],
                warped=cv2.warpPerspective(frame, matrix, (width, height)),
                H=matrix, H_inv=np.linalg.inv(matrix))
