import json
import numpy as np
from pathlib import Path


def load_arabic_reference(
    reference_path,
    rules_path
):
    reference_path = Path(reference_path)
    rules_path = Path(rules_path)

    if not reference_path.exists():
        raise FileNotFoundError(reference_path)

    if not rules_path.exists():
        raise FileNotFoundError(rules_path)

    # Load reference shapes
    data = np.load(reference_path)

    reference_masks = data["unique_bodies"]

    # Each unique shape has its own group ID
    reference_labels = np.arange(
        len(reference_masks),
        dtype=np.int64
    )

    # Load character rules
    with open(rules_path, "r", encoding="utf-8") as file:
        raw_rules = json.load(file)

    character_rules = {
        tuple(map(int, key.split(","))): value
        for key, value in raw_rules.items()
    }

    if len(reference_masks) != len(reference_labels):
        raise ValueError("Reference data mismatch.")

    return (
        reference_masks,
        reference_labels,
        character_rules
    )