def extract_dot_features(components):
    if components is None:
        raise ValueError("Components cannot be None.")

    if not components:
        return {
            "dot_count": 0,
            "above_count": 0,
            "below_count": 0
        }

    body = components[0]

    body_center_y = (
        body["y"] + body["height"] / 2
    )

    above_count = 0
    below_count = 0

    for component in components[1:]:
        dot_center_y = (
            component["y"] + component["height"] / 2
        )

        if dot_center_y < body_center_y:
            above_count += 1
        else:
            below_count += 1

    return {
        "dot_count": len(components) - 1,
        "above_count": above_count,
        "below_count": below_count
    }