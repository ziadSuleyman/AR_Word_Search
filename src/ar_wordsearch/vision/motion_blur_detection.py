import cv2
DEFAULT_BLUR_THRESHOLD = 400.0
def calculate_blur_score(image):
    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    return float(laplacian.var())


def is_motion_blurred(image, threshold=DEFAULT_BLUR_THRESHOLD):
    score = calculate_blur_score(image)

    return score < threshold
