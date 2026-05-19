"""
Simple document scanner pipeline.

The user gives a photo that contains one sheet of paper. The pipeline finds the
paper, removes the background with a perspective transform, and enhances the
text so the output looks like a scanned document.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

try:
    from skimage.metrics import structural_similarity as ssim
except ImportError:  # The main scanner does not need scikit-image.
    ssim = None


@dataclass
class ScanResult:
    detected: bool
    original: np.ndarray
    final: np.ndarray | None
    warped: np.ndarray | None
    points: np.ndarray | None
    steps: dict[str, np.ndarray]
    message: str


def resize_for_detection(image: np.ndarray, max_size: int = 900) -> tuple[np.ndarray, float]:
    """Resize large images for faster, steadier contour detection."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_size:
        return image.copy(), 1.0

    scale = max_size / float(longest)
    resized = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale


def preprocess(image: np.ndarray, blur_ksize: int = 5) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    equalized = clahe.apply(gray)
    blurred = cv2.GaussianBlur(equalized, (blur_ksize, blur_ksize), 0)
    return gray, blurred


def detect_edges(blurred: np.ndarray, low_thresh: int | None = None, high_thresh: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    if low_thresh is None or high_thresh is None:
        median = float(np.median(blurred))
        low_thresh = int(max(0, 0.66 * median))
        high_thresh = int(min(255, 1.33 * median))

    edges = cv2.Canny(blurred, low_thresh, high_thresh)
    
    # YENİ: Kenarları daha agresif birleştirmek için kernel boyutu (5,5)'ten (7,7)'ye çıkarıldı.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    closed = cv2.dilate(closed, kernel, iterations=1)
    return edges, closed


def order_points(points: np.ndarray) -> np.ndarray:
    """Return points as top-left, top-right, bottom-right, bottom-left."""
    pts = points.reshape(4, 2).astype(np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)

    summed = pts.sum(axis=1)
    rect[0] = pts[np.argmin(summed)]
    rect[2] = pts[np.argmax(summed)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _valid_document_area(area: float, image_area: float) -> bool:
    # YENİ: Alan toleransı genişletildi (Eski: %12 - %85)
    # Çok uzaktan veya çok yakından çekilen resimleri kaçırmamak için %3 ile %98 arasına çekildi.
    return image_area * 0.03 <= area <= image_area * 0.98


def _contour_to_quad(contour: np.ndarray, image_area: float) -> np.ndarray | None:
    area = cv2.contourArea(contour)
    if not _valid_document_area(area, image_area):
        return None

    perimeter = cv2.arcLength(contour, True)
    for epsilon in (0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(contour, epsilon * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_points(approx)

    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    box_area = cv2.contourArea(box.astype(np.float32))
    if _valid_document_area(box_area, image_area):
        return order_points(box)

    return None


def find_document_contour(processed: np.ndarray, image_area: float) -> np.ndarray | None:
    contours, _ = cv2.findContours(processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for contour in contours[:10]:
        quad = _contour_to_quad(contour, image_area)
        if quad is not None:
            return quad

    return None


def find_bright_document_contour(image: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    """Fallback for light paper on busy or low-contrast backgrounds."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    low_saturation = cv2.inRange(saturation, 0, 90)
    bright = cv2.inRange(value, 150, 255)
    mask = cv2.bitwise_and(otsu, low_saturation)
    mask = cv2.bitwise_and(mask, bright)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    points = find_document_contour(mask, image.shape[0] * image.shape[1])
    return points, mask


def find_document_points(image: np.ndarray, blur_ksize: int = 5) -> tuple[np.ndarray | None, dict[str, np.ndarray]]:
    resized, scale = resize_for_detection(image)
    gray, blurred = preprocess(resized, blur_ksize)
    image_area = resized.shape[0] * resized.shape[1]

    steps = {
        "gray": gray,
        "blurred": blurred,
    }

    points = None
    best_edges = None
    best_closed = None
    
    # YENİ: Eşik döngüsüne yeni kombinasyonlar eklendi (Genişletilmiş Canny Eşikleri)
    canny_pairs = (
        (50, 150), (30, 90), (80, 200), (20, 60), 
        (10, 50), (100, 250), (5, 30), (None, None)
    )
    
    for low, high in canny_pairs:
        edges, closed = detect_edges(blurred, low, high)
        candidate = find_document_contour(closed, image_area)
        if best_edges is None:
            best_edges = edges
            best_closed = closed
        if candidate is not None:
            points = candidate
            best_edges = edges
            best_closed = closed
            break

    bright_points, bright_mask = find_bright_document_contour(resized)
    steps["bright_mask"] = bright_mask

    if points is None:
        points = bright_points
    elif bright_points is not None:
        edge_area = cv2.contourArea(points.astype(np.float32))
        bright_area = cv2.contourArea(bright_points.astype(np.float32))
        if bright_area > edge_area * 0.75:
            points = bright_points

    steps["edges"] = best_edges
    steps["closed"] = best_closed

    if points is None:
        return None, steps

    if scale != 1.0:
        points = points / scale
    return points.astype(np.float32), steps


def four_point_transform(image: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rect = order_points(points)
    top_left, top_right, bottom_right, bottom_left = rect

    width_a = np.linalg.norm(bottom_right - bottom_left)
    width_b = np.linalg.norm(top_right - top_left)
    max_width = max(1, int(max(width_a, width_b)))

    height_a = np.linalg.norm(top_right - bottom_right)
    height_b = np.linalg.norm(top_left - bottom_left)
    max_height = max(1, int(max(height_a, height_b)))

    destination = np.array(
        [[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, destination)
    warped = cv2.warpPerspective(image, matrix, (max_width, max_height))
    return warped, matrix


def enhance_document(warped: np.ndarray, mode: str = "bw") -> np.ndarray:
    """Enhance a cropped document. mode='bw' gives a clean scanned look."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)

    if mode == "color":
        lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l_channel)
        enhanced = cv2.merge((enhanced_l, a_channel, b_channel))
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharp = cv2.filter2D(gray, -1, sharpen_kernel)
    scanned = cv2.adaptiveThreshold(
        sharp,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        12,
    )
    return cv2.cvtColor(scanned, cv2.COLOR_GRAY2BGR)


def adaptive_threshold(warped: np.ndarray) -> np.ndarray:
    """Backward-compatible name used by the app/evaluation scripts."""
    return enhance_document(warped, mode="bw")


def scan_document_array(image: np.ndarray, enhance_mode: str = "bw", blur_ksize: int = 5) -> ScanResult:
    if image is None or image.size == 0:
        raise ValueError("Empty image was given.")

    points, steps = find_document_points(image, blur_ksize)
    all_steps = {"original": image, **steps}

    if points is None:
        return ScanResult(
            detected=False,
            original=image,
            final=None,
            warped=None,
            points=None,
            steps=all_steps,
            message="Document could not be detected. Use a clearer photo with visible paper edges.",
        )

    warped, matrix = four_point_transform(image, points)
    final = enhance_document(warped, enhance_mode)

    all_steps.update(
        {
            "warped": warped,
            "final": final,
            "matrix": matrix,
            "pred_mask": mask_from_pts(points, image.shape),
        }
    )

    return ScanResult(
        detected=True,
        original=image,
        final=final,
        warped=warped,
        points=points,
        steps=all_steps,
        message="Document detected and scanned successfully.",
    )


def scan_document(img_path: str, gt_path: str | None = None, blur_ksize: int = 5, canny_low: int | None = None, canny_high: int | None = None) -> dict | None:
    """Path-based wrapper kept for evaluation scripts."""
    image = cv2.imread(img_path)
    if image is None:
        return None

    if canny_low is not None and canny_high is not None:
        resized, scale = resize_for_detection(image)
        gray, blurred = preprocess(resized, blur_ksize)
        edges, closed = detect_edges(blurred, canny_low, canny_high)
        points = find_document_contour(closed, resized.shape[0] * resized.shape[1])
        if points is not None and scale != 1.0:
            points = points / scale
        result = _result_from_points(image, points, {"gray": gray, "blurred": blurred, "edges": edges, "closed": closed})
    else:
        result_obj = scan_document_array(image, blur_ksize=blur_ksize)
        result = _dict_from_scan_result(img_path, result_obj)

    if result["detected"] and gt_path and os.path.exists(gt_path):
        gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        if gt_mask is not None:
            result["iou"] = compute_iou(result["steps"]["pred_mask"], gt_mask)
            result["steps"]["gt_mask"] = gt_mask
        if ssim is not None:
            result["ssim"] = compute_ssim(result["steps"]["warped"], image)

    return result


def _result_from_points(image: np.ndarray, points: np.ndarray | None, steps: dict[str, np.ndarray]) -> dict:
    scan = ScanResult(False, image, None, None, None, {"original": image, **steps}, "Document could not be detected.")
    if points is not None:
        warped, matrix = four_point_transform(image, points)
        final = enhance_document(warped, "bw")
        scan = ScanResult(
            True,
            image,
            final,
            warped,
            points,
            {"original": image, **steps, "warped": warped, "final": final, "threshed": final, "matrix": matrix, "pred_mask": mask_from_pts(points, image.shape)},
            "Document detected and scanned successfully.",
        )
    return _dict_from_scan_result("", scan)


def _dict_from_scan_result(img_path: str, result: ScanResult) -> dict:
    data = {
        "img_path": img_path,
        "detected": result.detected,
        "iou": 0.0,
        "ssim": 0.0,
        "steps": result.steps,
    }
    if result.detected:
        data["pts"] = result.points
        data["steps"]["threshed"] = result.final
    return data


def mask_from_pts(points: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [points.astype(np.int32)], 255)
    return mask


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    if pred_mask.shape != gt_mask.shape:
        gt_mask = cv2.resize(gt_mask, (pred_mask.shape[1], pred_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
    intersection = np.logical_and(pred_mask > 0, gt_mask > 0).sum()
    union = np.logical_or(pred_mask > 0, gt_mask > 0).sum()
    return float(intersection) / float(union) if union else 0.0


def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    if ssim is None:
        return 0.0

    h = min(img1.shape[0], img2.shape[0])
    w = min(img1.shape[1], img2.shape[1])
    gray1 = cv2.cvtColor(img1[:h, :w], cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2[:h, :w], cv2.COLOR_BGR2GRAY)
    value, _ = ssim(gray1, gray2, full=True)
    return float(value)


if __name__ == "__main__":
    result = scan_document("images/input/img_00.jpg")
    if result:
        print(f"Detected: {result['detected']}")