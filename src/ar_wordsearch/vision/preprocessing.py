"""T1.3: Image filtering, noise generation and quality metrics."""

import cv2
import numpy as np


def to_grayscale(image):
    if image.ndim == 2:
        return image.copy()

    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def gaussian_filter(image, kernel_size=5, sigma=0):
    return cv2.GaussianBlur(
        image, (kernel_size, kernel_size), sigma
    )


def median_filter(image, kernel_size=5):
    return cv2.medianBlur(image, kernel_size)


def bilateral_filter(
    image, diameter=9, sigma_color=75, sigma_space=75
):
    return cv2.bilateralFilter(
        image,
        diameter,
        sigma_color,
        sigma_space
    )


def add_gaussian_noise(image, sigma=20, seed=42):
    rng = np.random.default_rng(seed)

    noise = rng.normal(
        0, sigma, size=image.shape
    )

    noisy = image.astype(np.float32) + noise

    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(image, amount=0.03, seed=42):
    rng = np.random.default_rng(seed)
    noisy = image.copy()

    random_values = rng.random(image.shape[:2])

    salt = random_values < amount / 2
    pepper = random_values > 1 - amount / 2

    noisy[salt] = 255
    noisy[pepper] = 0

    return noisy


def add_motion_blur(image, kernel_size=15, angle=0):
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be odd and >= 3.")

    kernel = np.zeros(
        (kernel_size, kernel_size), dtype=np.float32
    )

    center = (kernel_size - 1) / 2
    radius = (kernel_size - 1) / 2

    radians = np.deg2rad(angle)

    dx = radius * np.cos(radians)
    dy = radius * np.sin(radians)

    start = (
        round(center - dx),
        round(center - dy)
    )

    end = (
        round(center + dx),
        round(center + dy)
    )

    cv2.line(kernel, start, end, 1, 1)

    kernel_sum = kernel.sum()

    if kernel_sum == 0:
        raise RuntimeError("Invalid motion blur kernel.")

    kernel /= kernel_sum

    return cv2.filter2D(image, -1, kernel)


def calculate_psnr(reference, processed):
    if reference.shape != processed.shape:
        raise ValueError("Images must have identical dimensions.")

    return cv2.PSNR(reference, processed)
