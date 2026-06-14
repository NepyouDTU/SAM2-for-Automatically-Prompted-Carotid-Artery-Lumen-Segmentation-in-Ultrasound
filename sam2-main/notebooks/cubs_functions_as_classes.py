"""Class-based utility module converted from CUBS_COMPARISSON_V1.ipynb.

The notebook mostly defined standalone helper functions. This file groups them
into utility classes using @staticmethod so the original behavior is preserved
while exposing the functions under class namespaces.
"""

from __future__ import annotations

import glob
import os
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytesseract
from PIL import Image
from scipy.ndimage import (
    binary_erosion,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
)
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import (
    binary_closing,
    binary_opening,
    disk,
    remove_small_objects,
)


class SAM2Visualization:
    @staticmethod
    def show_mask(mask, ax, random_color: bool = False, borders: bool = True):
        if random_color:
            color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
        else:
            color = np.array([30 / 255, 144 / 255, 255 / 255, 0.6])
        h, w = mask.shape[-2:]
        mask = mask.astype(np.uint8)
        mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
        if borders:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contours = [cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours]
            mask_image = cv2.drawContours(mask_image, contours, -1, (1, 1, 1, 0.5), thickness=2)
        ax.imshow(mask_image)

    @staticmethod
    def show_points(coords, labels, ax, marker_size: int = 375):
        pos_points = coords[labels == 1]
        neg_points = coords[labels == 0]
        ax.scatter(
            pos_points[:, 0],
            pos_points[:, 1],
            color="green",
            marker="*",
            s=marker_size,
            edgecolor="white",
            linewidth=1.25,
        )
        ax.scatter(
            neg_points[:, 0],
            neg_points[:, 1],
            color="red",
            marker="*",
            s=marker_size,
            edgecolor="white",
            linewidth=1.25,
        )

    @staticmethod
    def show_box(box, ax):
        x0, y0 = box[0], box[1]
        w, h = box[2] - box[0], box[3] - box[1]
        ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor="green", facecolor=(0, 0, 0, 0), lw=2))

    @staticmethod
    def show_masks(image, masks, scores, point_coords=None, box_coords=None, input_labels=None, borders: bool = True):
        for i, (mask, score) in enumerate(zip(masks, scores)):
            plt.figure(figsize=(10, 10))
            plt.imshow(image)
            SAM2Visualization.show_mask(mask, plt.gca(), borders=borders)
            if point_coords is not None:
                assert input_labels is not None
                SAM2Visualization.show_points(point_coords, input_labels, plt.gca())
            if box_coords is not None:
                SAM2Visualization.show_box(box_coords, plt.gca())
            if len(scores) > 1:
                plt.title(f"Mask {i + 1}, Score: {score:.3f}", fontsize=18)
            plt.axis("off")
            plt.show()


class GoldStandardUtils:
    @staticmethod
    def read_points(txt_path: str) -> np.ndarray:
        pts = np.loadtxt(txt_path, dtype=float)
        return np.atleast_2d(pts)

    @staticmethod
    def read_rect(rect_path: str) -> Tuple[int, int, int, int]:
        vals = np.loadtxt(rect_path, dtype=float).reshape(-1)
        x, y, w, h = vals[:4]
        x_min = int(np.floor(x))
        y_min = int(np.floor(y))
        x_max = int(np.ceil(x + w))
        y_max = int(np.ceil(y + h))
        return x_min, y_min, x_max, y_max

    @staticmethod
    def build_gold_mask(image_shape, rect_path: str, li_path: str, ma_path: str):
        h, w = image_shape[:2]

        rect = GoldStandardUtils.read_rect(rect_path)
        x_min, y_min, x_max, y_max = rect

        li = GoldStandardUtils.read_points(li_path)
        ma = GoldStandardUtils.read_points(ma_path)

        li = li[np.argsort(li[:, 0])]
        ma = ma[np.argsort(ma[:, 0])]

        x_start = max(int(np.ceil(max(li[:, 0].min(), ma[:, 0].min(), x_min))), 0)
        x_end = min(int(np.floor(min(li[:, 0].max(), ma[:, 0].max(), x_max))), w - 1)

        if x_end < x_start:
            raise ValueError("No overlapping x-range between LI, MA, and ROI.")

        xs = np.arange(x_start, x_end + 1)
        li_y = np.interp(xs, li[:, 0], li[:, 1])
        ma_y = np.interp(xs, ma[:, 0], ma[:, 1])

        y_top = np.minimum(li_y, ma_y)
        y_bot = np.maximum(li_y, ma_y)
        y_top = np.clip(y_top, y_min, y_max)
        y_bot = np.clip(y_bot, y_min, y_max)

        poly_top = np.column_stack([xs, y_top])
        poly_bot = np.column_stack([xs[::-1], y_bot[::-1]])
        polygon = np.vstack([poly_top, poly_bot]).astype(np.int32)

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], 1)

        roi_mask = np.zeros((h, w), dtype=np.uint8)
        roi_mask[max(y_min, 0):min(y_max + 1, h), max(x_min, 0):min(x_max + 1, w)] = 1
        mask = mask * roi_mask
        return mask, rect

    @staticmethod
    def show_gold_overlay(image, mask, rect=None, title: str = ""):
        plt.figure(figsize=(10, 10))
        plt.imshow(image, cmap="gray" if image.ndim == 2 else None)
        SAM2Visualization.show_mask(mask, plt.gca(), random_color=False, borders=True)
        plt.title(title)
        plt.axis("off")
        plt.show()

    @staticmethod
    def apply_npy_mask(image_path: str, mask_path: str, alpha: float = 0.5, show_contour: bool = True, title: str | None = None):
        image = np.array(Image.open(image_path).convert("RGB"))
        mask = np.load(mask_path)

        if mask.ndim != 2:
            raise ValueError(f"Mask must be 2D, got shape {mask.shape}")
        if mask.shape != image.shape[:2]:
            raise ValueError(f"Mask/image size mismatch: mask={mask.shape}, image={image.shape[:2]}")

        mask = (mask > 0).astype(np.uint8)

        plt.figure(figsize=(10, 10))
        plt.imshow(image)
        overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=float)
        overlay[..., 0] = 30 / 255
        overlay[..., 1] = 144 / 255
        overlay[..., 2] = 255 / 255
        overlay[..., 3] = mask * alpha
        plt.imshow(overlay)

        if show_contour:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for contour in contours:
                contour = contour.squeeze(1)
                if len(contour) > 0:
                    plt.plot(contour[:, 0], contour[:, 1], color="white", linewidth=2)

        if title is not None:
            plt.title(title)
        plt.axis("off")
        plt.show()
        return image, mask


class OCRUtils: # Note: This method was moved away from because of to much noise in the results, but it is kept here for potential future use or reference.
    @staticmethod
    def detect_A_and_numbers(image_path: str, debug: bool = True, min_conf: float = 75, threshold: int = 170):
        image_rgb = np.array(Image.open(image_path).convert("RGB"))
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

        config = r"--oem 3 --psm 11 -c tessedit_char_whitelist=0123456789Aa"
        data = pytesseract.image_to_data(binary, config=config, output_type=pytesseract.Output.DICT)

        text_dict: Dict[str, Dict[str, Any]] = {}
        idx = 0
        for i, txt in enumerate(data["text"]):
            if txt is None:
                continue
            txt = txt.strip()
            if txt == "":
                continue
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                continue
            if conf != 0 and conf < min_conf:
                continue
            if not all(c in "0123456789Aa" for c in txt):
                continue

            x = int(data["left"][i])
            y = int(data["top"][i])
            w = int(data["width"][i])
            h = int(data["height"][i])

            text_dict[f"text_{idx}"] = {
                "character": txt,
                "confidence": conf,
                "bbox_xyxy": [x, y, x + w, y + h],
                "bbox_xywh": [x, y, w, h],
            }
            idx += 1

        if debug:
            plt.figure(figsize=(18, 6))

            plt.subplot(1, 3, 1)
            plt.imshow(gray, cmap="gray")
            plt.title("Grayscale")
            plt.axis("off")

            plt.subplot(1, 3, 2)
            plt.imshow(binary, cmap="gray")
            plt.title(f"Binarized (threshold={threshold})")
            plt.axis("off")

            plt.subplot(1, 3, 3)
            plt.imshow(image_rgb)
            for v in text_dict.values():
                x1, y1, x2, y2 = v["bbox_xyxy"]
                rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, edgecolor="red", facecolor="none", linewidth=2)
                plt.gca().add_patch(rect)
                plt.text(x1, max(0, y1 - 3), f"{v['character']} ({v['confidence']:.0f})", color="yellow", fontsize=12)

            plt.title(f"Detected A/a and numbers (conf >= {min_conf})")
            plt.axis("off")
            plt.tight_layout()
            plt.show()

        return text_dict, image_rgb

    @staticmethod
    def make_text_region_mask_overlay(image_rgb: np.ndarray, text_dict: Dict[str, Dict[str, Any]], alpha: float = 0.45, debug: bool = True):
        h, w = image_rgb.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        for region_info in text_dict.values():
            x1, y1, x2, y2 = region_info["bbox_xyxy"]
            x1 = max(0, min(w, x1))
            x2 = max(0, min(w, x2))
            y1 = max(0, min(h, y1))
            y2 = max(0, min(h, y2))
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 1

        overlay = np.zeros((h, w, 4), dtype=float)
        overlay[..., 0] = 1.0
        overlay[..., 1] = 0.0
        overlay[..., 2] = 0.0
        overlay[..., 3] = mask * alpha

        if debug:
            plt.figure(figsize=(10, 10))
            plt.imshow(image_rgb)
            plt.imshow(overlay)
            plt.title("Mask overlay of all detected text/number regions")
            plt.axis("off")
            plt.show()

        return mask, overlay


class CropUtils:
    @staticmethod
    def crop_with_coords(image, x_min: int, y_min: int, x_max: int, y_max: int, return_pil: bool = False):
        if isinstance(image, Image.Image):
            image = np.array(image)

        h, w = image.shape[:2]
        x_min = max(0, int(x_min))
        y_min = max(0, int(y_min))
        x_max = min(w, int(x_max))
        y_max = min(h, int(y_max))

        if x_min >= x_max or y_min >= y_max:
            raise ValueError("Invalid crop coordinates.")

        cropped = image[y_min:y_max, x_min:x_max].copy()
        crop_info = {
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
            "original_shape": image.shape,
        }

        if return_pil:
            cropped = Image.fromarray(cropped)

        return cropped, crop_info

    @staticmethod
    def restore_to_original_canvas(cropped, crop_info: Dict[str, Any], fill_value=0):
        cropped = np.asarray(cropped)
        original_shape = crop_info["original_shape"]
        x_min = crop_info["x_min"]
        y_min = crop_info["y_min"]
        x_max = crop_info["x_max"]
        y_max = crop_info["y_max"]

        if cropped.ndim == 2:
            restored = np.full(original_shape[:2], fill_value, dtype=cropped.dtype)
        elif cropped.ndim == 3:
            if len(original_shape) == 2:
                raise ValueError("Trying to restore a 3D image into a 2D original shape.")
            restored = np.full(original_shape, fill_value, dtype=cropped.dtype)
        else:
            raise ValueError(f"Unsupported cropped shape: {cropped.shape}")

        restored[y_min:y_max, x_min:x_max] = cropped
        return restored

    @staticmethod
    def restore_mask_to_original_canvas(cropped_mask, crop_info: Dict[str, Any], fill_value=0):
        cropped_mask = np.asarray(cropped_mask)
        h, w = crop_info["original_shape"][:2]
        restored = np.full((h, w), fill_value, dtype=cropped_mask.dtype)
        restored[crop_info["y_min"]:crop_info["y_max"], crop_info["x_min"]:crop_info["x_max"]] = cropped_mask
        return restored


class LumenDetection:
    @staticmethod
    def find_lumen_mask(image, sigma: float = 2.0, min_size: int = 500):
        img = np.asarray(image).astype(np.float32)
        if img.ndim == 3:
            img = img.mean(axis=2)

        smoothed = gaussian_filter(img, sigma=sigma)
        t = threshold_otsu(smoothed)
        dark_mask = smoothed < t
        dark_mask = binary_opening(dark_mask, disk(3))
        dark_mask = binary_closing(dark_mask, disk(5))
        dark_mask = remove_small_objects(dark_mask, min_size=min_size)
        dark_mask = binary_fill_holes(dark_mask)

        lab = label(dark_mask)
        props = regionprops(lab)
        if len(props) == 0:
            raise ValueError("No lumen-like dark region found.")

        largest_region = max(props, key=lambda r: r.area)
        return lab == largest_region.label

    @staticmethod
    def place_markers_in_mask(mask, n_points: int = 15):
        ys, xs = np.where(mask)
        if len(xs) < n_points:
            raise ValueError("Mask contains fewer pixels than requested markers.")

        order = np.argsort(xs)
        xs_sorted = xs[order]
        ys_sorted = ys[order]
        groups = np.array_split(np.arange(len(xs_sorted)), n_points)

        points = []
        for g in groups:
            if len(g) == 0:
                continue
            x_med = int(np.median(xs_sorted[g]))
            y_med = int(np.median(ys_sorted[g]))
            points.append((x_med, y_med))
        return points

    @staticmethod
    def detect_lumen_and_place_markers(image, n_points: int = 15, sigma: float = 2.0, min_size: int = 500):
        lumen_mask = LumenDetection.find_lumen_mask(image, sigma=sigma, min_size=min_size)
        points = LumenDetection.place_markers_in_mask(lumen_mask, n_points=n_points)
        return lumen_mask, points

    @staticmethod
    def show_lumen_markers(image, lumen_mask, points, figsize=(10, 6)):
        plt.figure(figsize=figsize)
        plt.imshow(image, cmap="gray")
        plt.contour(lumen_mask, levels=[0.5], linewidths=1)
        for i, (x, y) in enumerate(points, start=1):
            plt.plot(x, y, marker="o", markersize=5)
            plt.text(x + 3, y, str(i), fontsize=9)
        plt.title("Automatic lumen markers")
        plt.axis("on")
        plt.show()


class BoundaryUtils:
    @staticmethod
    def lower_boundary_from_mask(mask, thickness=11):
        mask = np.asarray(mask).astype(bool)
        h, w = mask.shape
        boundary = np.zeros((h, w), dtype=np.uint8)

        for x in range(w):
            ys = np.where(mask[:, x])[0]
            if len(ys) > 0:
                y = ys.max()
                y0 = max(0, y - thickness + 1)
                y1 = y + 1
                boundary[y0:y1, x] = 1

        return boundary


class SegmentationMetrics:
    @staticmethod
    def to_bool_mask(mask):
        mask = np.asarray(mask)
        return mask > 0

    @staticmethod
    def dice_score(mask1, mask2, empty_value: float = 1.0):
        m1 = SegmentationMetrics.to_bool_mask(mask1)
        m2 = SegmentationMetrics.to_bool_mask(mask2)
        if m1.sum() == 0 and m2.sum() == 0:
            return empty_value
        intersection = np.logical_and(m1, m2).sum()
        return 2 * intersection / (m1.sum() + m2.sum())

    @staticmethod
    def surface_pixels(mask):
        mask = SegmentationMetrics.to_bool_mask(mask)
        if not np.any(mask):
            return np.zeros_like(mask, dtype=bool)
        eroded = binary_erosion(mask)
        return mask ^ eroded

    @staticmethod
    def surface_distances(mask_gt, mask_pred, spacing=(1.0, 1.0)):
        gt = SegmentationMetrics.to_bool_mask(mask_gt)
        pred = SegmentationMetrics.to_bool_mask(mask_pred)

        gt_surface = SegmentationMetrics.surface_pixels(gt)
        pred_surface = SegmentationMetrics.surface_pixels(pred)

        if not np.any(gt_surface) and not np.any(pred_surface):
            return np.array([0.0]), np.array([0.0])
        if not np.any(gt_surface) or not np.any(pred_surface):
            return np.array([]), np.array([])

        dt_gt = distance_transform_edt(~gt_surface, sampling=spacing)
        dt_pred = distance_transform_edt(~pred_surface, sampling=spacing)
        dist_gt_to_pred = dt_pred[gt_surface]
        dist_pred_to_gt = dt_gt[pred_surface]
        return dist_gt_to_pred, dist_pred_to_gt

    @staticmethod
    def hd95(mask_gt, mask_pred, spacing=(1.0, 1.0)):
        d1, d2 = SegmentationMetrics.surface_distances(mask_gt, mask_pred, spacing=spacing)
        if len(d1) == 0 and len(d2) == 0:
            return 0.0
        if len(d1) == 0 or len(d2) == 0:
            return np.inf
        all_distances = np.concatenate([d1, d2])
        return np.percentile(all_distances, 95)

    @staticmethod
    def nsd(mask_gt, mask_pred, tolerance: float = 2.0, spacing=(1.0, 1.0)):
        d1, d2 = SegmentationMetrics.surface_distances(mask_gt, mask_pred, spacing=spacing)
        if len(d1) == 0 and len(d2) == 0:
            return 1.0
        if len(d1) == 0 or len(d2) == 0:
            return 0.0
        within_tol = (d1 <= tolerance).sum() + (d2 <= tolerance).sum()
        total = len(d1) + len(d2)
        return within_tol / total

    @staticmethod
    def segmentation_metrics(mask_gt, mask_pred, tolerance: float = 2.0, spacing=(1.0, 1.0)):
        return {
            "dice": SegmentationMetrics.dice_score(mask_gt, mask_pred),
            "hd95": SegmentationMetrics.hd95(mask_gt, mask_pred, spacing=spacing),
            "nsd": SegmentationMetrics.nsd(mask_gt, mask_pred, tolerance=tolerance, spacing=spacing),
        }


class BulkAnalysis:
    @staticmethod
    def evaluate_case(image_path: str, predictor, n_points: int = 15, tolerance: float = 2.0, spacing=(1.0, 1.0)):
        stem = os.path.splitext(os.path.basename(image_path))[0]

        rect_path = f"SEGMENTATIONS_CUBS/{stem}_rect.txt"
        li_path = f"SEGMENTATIONS_CUBS/{stem}-LI.txt"
        ma_path = f"SEGMENTATIONS_CUBS/{stem}-MA.txt"
        julia_path = f"SEGMENTATIONS_JULIA/{stem}_mask.npy"

        image = np.array(Image.open(image_path).convert("RGB"))
        gold_lower_mask, rect = GoldStandardUtils.build_gold_mask(image.shape, rect_path, li_path, ma_path)
        julia_mask = (np.load(julia_path) > 0).astype(np.uint8)

        x_min, y_min, x_max, y_max = rect
        cropped_image = image[y_min:y_max, x_min:x_max]
        crop_info = {
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
            "original_shape": image.shape,
        }

        old_mask_crop, lumen_points = LumenDetection.detect_lumen_and_place_markers(
            cropped_image,
            n_points=n_points,
            sigma=2.0,
            min_size=500,
        )
        old_mask_full = CropUtils.restore_mask_to_original_canvas(old_mask_crop.astype(np.uint8), crop_info)
        old_lower = BoundaryUtils.lower_boundary_from_mask(old_mask_full)

        input_points = np.array(lumen_points, dtype=np.float32)
        input_labels = np.ones(len(input_points), dtype=np.int32)

        predictor.set_image(cropped_image)
        masks, scores, _ = predictor.predict(
            point_coords=input_points,
            point_labels=input_labels,
            multimask_output=True,
        )

        best_idx = np.argmax(scores)
        sam_mask_crop = masks[best_idx].astype(np.uint8)
        sam_mask_full = CropUtils.restore_mask_to_original_canvas(sam_mask_crop, crop_info)
        sam_lower = BoundaryUtils.lower_boundary_from_mask(sam_mask_full)

        old_vs_lower = SegmentationMetrics.segmentation_metrics(gold_lower_mask, old_lower, tolerance=tolerance, spacing=spacing)
        old_vs_julia = SegmentationMetrics.segmentation_metrics(julia_mask, old_mask_full, tolerance=tolerance, spacing=spacing)
        sam_vs_lower = SegmentationMetrics.segmentation_metrics(gold_lower_mask, sam_lower, tolerance=tolerance, spacing=spacing)
        sam_vs_julia = SegmentationMetrics.segmentation_metrics(julia_mask, sam_mask_full, tolerance=tolerance, spacing=spacing)

        return {
            "image": stem,
            "old_vs_lower_dice": old_vs_lower["dice"],
            "old_vs_lower_hd95": old_vs_lower["hd95"],
            "old_vs_lower_nsd": old_vs_lower["nsd"],
            "old_vs_julia_dice": old_vs_julia["dice"],
            "old_vs_julia_hd95": old_vs_julia["hd95"],
            "old_vs_julia_nsd": old_vs_julia["nsd"],
            "sam_vs_lower_dice": sam_vs_lower["dice"],
            "sam_vs_lower_hd95": sam_vs_lower["hd95"],
            "sam_vs_lower_nsd": sam_vs_lower["nsd"],
            "sam_vs_julia_dice": sam_vs_julia["dice"],
            "sam_vs_julia_hd95": sam_vs_julia["hd95"],
            "sam_vs_julia_nsd": sam_vs_julia["nsd"],
            "sam_score": float(scores[best_idx]),
        }

    @staticmethod
    def run_bulk_analysis(predictor, image_folder: str = "images/CUBS", tolerance: float = 2.0, spacing=(1.0, 1.0), n_points: int = 15, test: int | None = None):
        image_paths = sorted(glob.glob(os.path.join(image_folder, "*.tif"))) + sorted(glob.glob(os.path.join(image_folder, "*.tiff")))
        if test is not None:
            image_paths = image_paths[:test]

        rows = []
        for image_path in image_paths:
            try:
                row = BulkAnalysis.evaluate_case(
                    image_path=image_path,
                    predictor=predictor,
                    n_points=n_points,
                    tolerance=tolerance,
                    spacing=spacing,
                )
                rows.append(row)
                print(f"Done: {row['image']}")
            except Exception as e:
                print(f"Failed: {os.path.basename(image_path)} -> {e}")

        results_df = pd.DataFrame(rows)
        summary_df = pd.DataFrame(
            {
                "mean": results_df.drop(columns=["image"]).mean(numeric_only=True),
                "std": results_df.drop(columns=["image"]).std(numeric_only=True),
            }
        ).reset_index().rename(columns={"index": "metric"})

        return results_df, summary_df


__all__ = [
    "SAM2Visualization",
    "GoldStandardUtils",
    "OCRUtils",
    "CropUtils",
    "LumenDetection",
    "BoundaryUtils",
    "SegmentationMetrics",
    "BulkAnalysis",
]
