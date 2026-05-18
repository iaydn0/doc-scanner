"""Generate simple synthetic document photos for testing."""

from __future__ import annotations

import os

import cv2
import numpy as np


np.random.seed(42)


def draw_document_content(image: np.ndarray, x: int, y: int, w: int, h: int) -> None:
    cv2.rectangle(image, (x + 20, y + 20), (x + w - 20, y + 45), (180, 180, 180), -1)
    cv2.rectangle(image, (x + 20, y + 20), (x + w - 20, y + 45), (100, 100, 100), 2)

    for i in range(6):
        line_y = y + 65 + i * 28
        line_w = np.random.randint(int(w * 0.4), int(w * 0.85))
        cv2.rectangle(image, (x + 20, line_y), (x + 20 + line_w, line_y + 10), (160, 160, 160), -1)

    cv2.rectangle(image, (x + 20, y + h - 120), (x + w - 20, y + h - 20), (200, 200, 200), 1)
    for col in range(1, 3):
        col_x = x + 20 + col * (w - 40) // 3
        cv2.line(image, (col_x, y + h - 120), (col_x, y + h - 20), (180, 180, 180), 1)
    for row in range(1, 4):
        row_y = y + h - 120 + row * 25
        cv2.line(image, (x + 20, row_y), (x + w - 20, row_y), (180, 180, 180), 1)


def make_background(kind: str, height: int, width: int) -> np.ndarray:
    if kind == "desk":
        background = np.ones((height, width, 3), dtype=np.uint8) * np.array([101, 120, 139], dtype=np.uint8)
        for _ in range(3000):
            x, y = np.random.randint(0, width), np.random.randint(0, height)
            color = int(np.random.randint(80, 130))
            cv2.circle(background, (x, y), np.random.randint(1, 4), (color, color, color), -1)
        return background

    if kind == "white_desk":
        background = np.ones((height, width, 3), dtype=np.uint8) * 220
        noise = np.random.randint(-20, 20, (height, width, 3))
        return np.clip(background.astype(int) + noise, 0, 255).astype(np.uint8)

    if kind == "fabric":
        background = np.zeros((height, width, 3), dtype=np.uint8)
        for row in range(0, height, 8):
            color = 80 + (row // 8 % 2) * 30
            background[row : row + 4, :] = color
        background[:, :, 0] = np.clip(background[:, :, 0].astype(int) + 30, 0, 255)
        return background

    return np.random.randint(60, 160, (height, width, 3), dtype=np.uint8)


def create_test_image(index: int, bg_type: str = "desk", angle: float = 0, noise_level: int = 15) -> tuple[np.ndarray, np.ndarray]:
    height, width = 600, 800
    background = make_background(bg_type, height, width)

    paper_w, paper_h = 360, 480
    center_x, center_y = width // 2, height // 2
    corners = np.array(
        [
            [-paper_w // 2, -paper_h // 2],
            [paper_w // 2, -paper_h // 2],
            [paper_w // 2, paper_h // 2],
            [-paper_w // 2, paper_h // 2],
        ],
        dtype=np.float32,
    )

    radians = np.deg2rad(angle)
    rotation = np.array([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
    rotated = (rotation @ corners.T).T
    perspective_shift = np.array([[-15, -10], [10, -8], [12, 15], [-8, 12]], dtype=np.float32) * (index % 3 + 1) * 0.5
    points = rotated + perspective_shift + np.array([center_x, center_y])

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points.astype(np.int32)], 255)

    paper = np.ones((paper_h, paper_w, 3), dtype=np.uint8) * 245
    draw_document_content(paper, 0, 0, paper_w, paper_h)

    source = np.array([[0, 0], [paper_w, 0], [paper_w, paper_h], [0, paper_h]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(source, points.astype(np.float32))
    warped_paper = cv2.warpPerspective(paper, matrix, (width, height))

    result = background.copy()
    result[mask == 255] = warped_paper[mask == 255]
    noise = np.random.randint(-noise_level, noise_level, result.shape, dtype=np.int16)
    result = np.clip(result.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return result, mask


if __name__ == "__main__":
    configs = [
        ("desk", 5, 15),
        ("desk", 15, 20),
        ("white_desk", 0, 10),
        ("white_desk", -10, 15),
        ("fabric", 10, 25),
        ("fabric", 20, 20),
        ("random", 5, 30),
        ("random", -15, 15),
    ]
    os.makedirs("images/input", exist_ok=True)
    os.makedirs("images/ground_truth", exist_ok=True)

    for i, (background, angle, noise) in enumerate(configs):
        image, mask = create_test_image(i, background, angle, noise)
        cv2.imwrite(f"images/input/img_{i:02d}.jpg", image)
        cv2.imwrite(f"images/ground_truth/gt_{i:02d}.png", mask)

    print(f"Generated {len(configs)} test images.")
