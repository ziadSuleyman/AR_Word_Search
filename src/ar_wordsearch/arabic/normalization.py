import cv2
import numpy as np


def normalize_body_mask(
    body_mask,
    canvas_size=64,
    target_size=48
):
    if body_mask is None or body_mask.size == 0:
        raise ValueError("Body mask is empty.")

    points = cv2.findNonZero(body_mask)

    if points is None:
        raise ValueError("No foreground pixels found.")

    x, y, w, h = cv2.boundingRect(points)

    cropped = body_mask[y:y+h, x:x+w]

    scale = target_size / max(w, h)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros(
        (canvas_size, canvas_size),
        dtype=np.uint8
    )

    x_offset = (canvas_size - new_w) // 2
    y_offset = (canvas_size - new_h) // 2

    canvas[
        y_offset:y_offset+new_h,
        x_offset:x_offset+new_w
    ] = resized

    return canvas