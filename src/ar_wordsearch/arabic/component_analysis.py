
import cv2
import numpy as np
def separate_body_and_dots(cell, min_area=2):
    if cell is None or cell.size == 0:
        raise ValueError("Input cell is empty.")
    if len(cell.shape) == 3:
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    else:
        gray = cell.copy()
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )
    components = []
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < min_area:
            continue
        components.append({
            "label": label,
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h),
            "area": int(area),
            "centroid": centroids[label].tolist()
        })

    if not components:
        raise ValueError("No letter components detected.")
    components.sort(
        key=lambda item: item["area"],
        reverse=True
    )

    body_component = components[0]
    body_label = body_component["label"]

    body_mask = np.zeros_like(binary)
    body_mask[labels == body_label] = 255
    dot_components = components[1:]

    dots_mask = np.zeros_like(binary)

    for component in dot_components:
        dots_mask[
            labels == component["label"]
        ] = 255
    body_center_y = (
        body_component["y"] +
        body_component["height"] / 2
    )

    classified_dots = []

    for dot in dot_components:

        dot_center_y = (
            dot["y"] + dot["height"] / 2
        )

        position = (
            "above"
            if dot_center_y < body_center_y
            else "below"
        )

        classified_dots.append({
            **dot,
            "position": position
        })

    return {
        "binary": binary,
        "body_mask": body_mask,
        "dots_mask": dots_mask,
        "body": body_component,
        "dots": classified_dots,
        "dot_count": len(classified_dots),
        "components": components
    }
