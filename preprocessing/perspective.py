import cv2
import numpy as np


def warp_perspective(image, source_points, destination_size):
    """Align a parking-lot view to a rectangular destination."""
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("A valid image array is required.")
    try:
        point_count = len(source_points)
    except TypeError:
        raise ValueError("Exactly four source points are required.")
    if point_count != 4:
        raise ValueError("Exactly four source points are required.")

    try:
        source = np.asarray(source_points, dtype=np.float32)
        width, height = map(int, destination_size)
    except (TypeError, ValueError):
        raise ValueError("Source points and destination dimensions must be numeric.")
    if source.shape != (4, 2) or not np.isfinite(source).all():
        raise ValueError("Source points must be four finite x,y pairs.")
    if width < 2 or height < 2:
        raise ValueError("Destination width and height must each be at least 2.")
    if len(np.unique(source, axis=0)) != 4:
        raise ValueError("Source points must be distinct.")
    if abs(cv2.contourArea(source.reshape(-1, 1, 2))) < 1:
        raise ValueError("Source points must form a non-degenerate quadrilateral.")

    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(image, matrix, (width, height)), matrix


def unwarp_points(points, inverse_matrix):
    """Map points in a warped image back to the original image."""
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float32)
    transformed = cv2.perspectiveTransform(
        np.asarray(points, dtype=np.float32).reshape(-1, 1, 2), inverse_matrix
    )
    return transformed.reshape(-1, 2)
