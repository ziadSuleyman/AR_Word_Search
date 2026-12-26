import numpy as np


def group_lines(indices):
    if len(indices) == 0:
        return []

    groups = np.split(
        indices,
        np.where(np.diff(indices) > 1)[0] + 1
    )

    return [
        (int(group[0]), int(group[-1]))
        for group in groups
        if len(group) > 0
    ]


def get_line_positions(lines):
    return [
        (start + end) // 2
        for start, end in lines
    ]