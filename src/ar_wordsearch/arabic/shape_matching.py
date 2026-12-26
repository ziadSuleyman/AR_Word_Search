import numpy as np


def dice_similarity(mask1, mask2):
    if mask1 is None or mask2 is None:
        raise ValueError("Input masks cannot be None.")

    if mask1.shape != mask2.shape:
        raise ValueError("Input masks must have the same shape.")

    mask1 = mask1 > 0
    mask2 = mask2 > 0

    intersection = np.count_nonzero(mask1 & mask2)

    total = (
        np.count_nonzero(mask1) +
        np.count_nonzero(mask2)
    )

    if total == 0:
        return 1.0

    return (2.0 * intersection) / total


def find_best_shape_match(
    input_mask,
    reference_masks,
    threshold=0.0
):
    if input_mask is None:
        raise ValueError("Input mask cannot be None.")

    if len(reference_masks) == 0:
        raise ValueError("No reference masks provided.")

    scores = []

    for index, reference_mask in enumerate(reference_masks):
        score = dice_similarity(
            input_mask,
            reference_mask
        )

        scores.append({
            "reference_index": index,
            "similarity": score
        })

    best_match = max(
        scores,
        key=lambda item: item["similarity"]
    )

    if best_match["similarity"] < threshold:
        return None

    return best_match