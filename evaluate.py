"""Optional evaluation script for the document scanner."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scanner import compute_iou, scan_document


def ensure_test_images() -> None:
    subprocess.run([sys.executable, "generate_test_images.py"], check=True)


def evaluate_all(input_dir: str, gt_dir: str, out_dir: str) -> list[dict]:
    os.makedirs(out_dir, exist_ok=True)
    image_names = sorted(name for name in os.listdir(input_dir) if name.lower().endswith((".jpg", ".jpeg", ".png")))
    results = []

    for name in image_names:
        index = os.path.splitext(name)[0].replace("img_", "")
        image_path = os.path.join(input_dir, name)
        gt_path = os.path.join(gt_dir, f"gt_{index}.png")
        result = scan_document(image_path, gt_path)
        if result is None:
            continue

        iou = result["iou"]
        if result["detected"] and iou == 0 and os.path.exists(gt_path):
            gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
            iou = compute_iou(result["steps"]["pred_mask"], gt_mask)

        item = {
            "name": name,
            "detected": bool(result["detected"]),
            "iou": round(float(iou), 4),
        }
        results.append(item)
        status = "OK" if item["detected"] else "FAIL"
        print(f"{status:4} {name:10} IoU={item['iou']:.4f}")

        if result["detected"]:
            cv2.imwrite(os.path.join(out_dir, f"scan_{index}.jpg"), result["steps"]["final"])

    detected = [item for item in results if item["detected"]]
    summary = {
        "total_images": len(results),
        "detected_images": len(detected),
        "detection_rate": round(len(detected) / len(results), 4) if results else 0,
        "avg_iou": round(float(np.mean([item["iou"] for item in detected])), 4) if detected else 0,
    }

    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as file:
        json.dump({"summary": summary, "per_image": results}, file, indent=2)

    print("")
    print(f"Detection rate: {summary['detected_images']}/{summary['total_images']} ({summary['detection_rate'] * 100:.1f}%)")
    print(f"Average IoU:    {summary['avg_iou']:.4f}")
    return results


def plot_before_after(input_dir: str, out_dir: str, limit: int = 4) -> None:
    image_names = sorted(name for name in os.listdir(input_dir) if name.lower().endswith((".jpg", ".jpeg", ".png")))[:limit]
    if not image_names:
        return

    fig, axes = plt.subplots(len(image_names), 3, figsize=(12, 4 * len(image_names)))
    if len(image_names) == 1:
        axes = np.array([axes])

    for row, name in enumerate(image_names):
        image_path = os.path.join(input_dir, name)
        result = scan_document(image_path)
        original = cv2.imread(image_path)
        detection_view = original.copy()

        axes[row][0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        axes[row][0].set_title("Original")

        if result and result["detected"]:
            points = result["pts"].astype(np.int32)
            cv2.polylines(detection_view, [points], True, (0, 220, 0), 3)
            axes[row][1].imshow(cv2.cvtColor(detection_view, cv2.COLOR_BGR2RGB))
            axes[row][1].set_title("Detected paper")
            axes[row][2].imshow(cv2.cvtColor(result["steps"]["final"], cv2.COLOR_BGR2RGB))
            axes[row][2].set_title("Final scan")
        else:
            axes[row][1].imshow(cv2.cvtColor(detection_view, cv2.COLOR_BGR2RGB))
            axes[row][1].set_title("Not detected")
            axes[row][2].axis("off")

        for col in range(3):
            axes[row][col].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "before_after.png"), dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    ensure_test_images()
    results = evaluate_all("images/input", "images/ground_truth", "results")
    plot_before_after("images/input", "results")
    print("Saved outputs to results/")
