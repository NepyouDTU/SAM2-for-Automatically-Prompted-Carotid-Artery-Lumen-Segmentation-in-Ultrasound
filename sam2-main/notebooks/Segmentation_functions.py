import warnings
warnings.simplefilter("ignore", FutureWarning)

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter, binary_fill_holes

from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import (
    binary_opening,
    binary_closing,
    remove_small_objects,
    disk,
)
from skimage.segmentation import clear_border


class Crop_and_points:
    def __init__(
        self,
        black_threshold=65,
        min_component_area=1000,
        padding=2,
        single_blob_vertical_buffer=100,
        min_distance=50,
        fixed_vertical_trim=25,
        sigma=2.0,
        min_size=200,
        dark_percentile=35,
        use_otsu=True,
        border_margin=20,
        side_buffer=100,
    ):
        self.black_threshold = black_threshold
        self.min_component_area = min_component_area
        self.padding = padding
        self.single_blob_vertical_buffer = single_blob_vertical_buffer
        self.min_distance = min_distance
        self.fixed_vertical_trim = fixed_vertical_trim

        self.sigma = sigma
        self.min_size = min_size
        self.dark_percentile = dark_percentile
        self.use_otsu = use_otsu
        self.border_margin = border_margin
        self.side_buffer = side_buffer

    @staticmethod
    def _load_image(image_input):
        if isinstance(image_input, str):
            return np.array(Image.open(image_input))
        return np.asarray(image_input)

    @staticmethod
    def _to_grayscale(img):
        if img.ndim == 3:
            return np.mean(img[..., :3], axis=2).astype(np.float32)
        return img.astype(np.float32)

    def crop_remove_black_frame_and_border_text(self, image_input, show=True):
        img = self._load_image(image_input)
        gray = self._to_grayscale(img)

        # Step 1: threshold
        mask_threshold = gray > self.black_threshold

        # Step 2: fill holes
        mask_filled = ndi.binary_fill_holes(mask_threshold)

        # Step 3: opening
        mask_opened = ndi.binary_opening(mask_filled, structure=np.ones((3, 3)))

        # Step 4: closing
        mask_closed = ndi.binary_closing(mask_opened, structure=np.ones((5, 5)))

        # Step 5: connected components
        labeled, n = ndi.label(mask_closed)
        if n == 0:
            raise ValueError("No content found.")

        cleaned_mask = np.zeros_like(mask_closed, dtype=bool)
        n_large_components = 0

        for label_id in range(1, n + 1):
            comp = labeled == label_id
            area = comp.sum()
            if area >= self.min_component_area:
                cleaned_mask |= comp
                n_large_components += 1

        if cleaned_mask.sum() == 0:
            raise ValueError("No large content component found. Lower min_component_area.")

        ys, xs = np.where(cleaned_mask)
        y_min, y_max = ys.min(), ys.max() + 1
        x_min, x_max = xs.min(), xs.max() + 1

        # Standard padding
        y_min = max(0, y_min - self.padding)
        y_max = min(img.shape[0], y_max + self.padding)
        x_min = max(0, x_min - self.padding)
        x_max = min(img.shape[1], x_max + self.padding)

        # Extra vertical buffer
        if n_large_components == 1:
            y_min = max(0, y_min - self.single_blob_vertical_buffer)
            y_max = min(img.shape[0], y_max + self.single_blob_vertical_buffer)

        elif n_large_components > 1:
            large_components = []
            large_component_areas = []

            for label_id in range(1, n + 1):
                comp = labeled == label_id
                area = comp.sum()
                if area >= self.min_component_area:
                    large_components.append(comp)
                    large_component_areas.append(area)

            largest_idx = int(np.argmax(large_component_areas))

            n_comps = len(large_components)
            distance_matrix = np.full((n_comps, n_comps), np.inf, dtype=np.float32)

            for i in range(n_comps):
                distance_matrix[i, i] = 0.0
                dist_map = ndi.distance_transform_edt(~large_components[i])

                for j in range(i + 1, n_comps):
                    d = dist_map[large_components[j]].min()
                    distance_matrix[i, j] = d
                    distance_matrix[j, i] = d

            connected_to_largest = {largest_idx}
            changed = True

            while changed:
                changed = False
                for j in range(n_comps):
                    if j in connected_to_largest:
                        continue

                    if any(
                        distance_matrix[j, i] <= self.min_distance
                        for i in connected_to_largest
                    ):
                        connected_to_largest.add(j)
                        changed = True

            if len(connected_to_largest) > 1:
                y_min = max(0, y_min - self.single_blob_vertical_buffer)
                y_max = min(img.shape[0], y_max + self.single_blob_vertical_buffer)

        # Final crop limits
        y_min = max(y_min, self.fixed_vertical_trim)
        y_max = min(y_max, img.shape[0] - self.fixed_vertical_trim)

        cropped = img[y_min:y_max, x_min:x_max]
        bbox = (y_min, y_max, x_min, x_max)

        if show:
            fig, axes = plt.subplots(1, 7, figsize=(28, 5))

            axes[0].imshow(gray, cmap="gray", vmin=0, vmax=255)
            axes[0].set_title("Original grayscale")
            axes[0].axis("off")

            axes[1].imshow(mask_threshold, cmap="gray")
            axes[1].set_title("1. Threshold")
            axes[1].axis("off")

            axes[2].imshow(mask_filled, cmap="gray")
            axes[2].set_title("2. Fill holes")
            axes[2].axis("off")

            axes[3].imshow(mask_opened, cmap="gray")
            axes[3].set_title("3. Opening")
            axes[3].axis("off")

            axes[4].imshow(mask_closed, cmap="gray")
            axes[4].set_title("4. Closing")
            axes[4].axis("off")

            axes[5].imshow(cleaned_mask, cmap="gray")
            axes[5].set_title(f"5. Large components (n={n_large_components})")
            axes[5].axis("off")

            if cropped.ndim == 2:
                axes[6].imshow(cropped, cmap="gray", vmin=0, vmax=255)
            else:
                axes[6].imshow(cropped)
            axes[6].set_title("Final cropped")
            axes[6].axis("off")

            plt.tight_layout()
            plt.show()

        return cropped, bbox

    def find_lumen_mask(self, image, visualize=False):
        img = np.asarray(image).astype(np.float32)

        if img.ndim == 3:
            img = img.mean(axis=2)

        if img.max() > 0:
            img = img - img.min()
            if img.max() > 0:
                img = img / img.max()

        smoothed = gaussian_filter(img, sigma=self.sigma)

        p_thr = np.percentile(smoothed, self.dark_percentile)

        if self.use_otsu:
            o_thr = threshold_otsu(smoothed)
            thr = min(o_thr, p_thr)
        else:
            thr = p_thr

        dark_mask = smoothed <= thr

        if self.border_margin > 0:
            trimmed = np.zeros_like(dark_mask, dtype=bool)
            trimmed[
                self.border_margin:-self.border_margin,
                self.border_margin:-self.border_margin
            ] = dark_mask[
                self.border_margin:-self.border_margin,
                self.border_margin:-self.border_margin
            ]
            dark_mask = trimmed

        dark_mask = clear_border(dark_mask)

        dark_mask = binary_opening(dark_mask, disk(2))
        dark_mask = binary_closing(dark_mask, disk(4))
        dark_mask = remove_small_objects(dark_mask, min_size=self.min_size)
        dark_mask = binary_fill_holes(dark_mask)

        lab = label(dark_mask)
        props = regionprops(lab, intensity_image=smoothed)

        if len(props) == 0:
            raise ValueError("No lumen-like dark region found.")

        h, w = smoothed.shape
        cy_img, cx_img = h / 2.0, w / 2.0
        diag = np.sqrt(h**2 + w**2)

        best_score = -np.inf
        best_label = None

        for r in props:
            area = r.area
            mean_intensity = r.mean_intensity

            cy, cx = r.centroid
            dist_center = np.sqrt((cy - cy_img) ** 2 + (cx - cx_img) ** 2) / diag

            minr, minc, maxr, maxc = r.bbox
            bbox_area = max(1, (maxr - minr) * (maxc - minc))
            fill_ratio = area / bbox_area

            score = (
                2.5 * (1.0 - mean_intensity)
                + 1.2 * np.log1p(area)
                + 1.0 * fill_ratio
                - 2.0 * dist_center
            )

            if score > best_score:
                best_score = score
                best_label = r.label

        lumen_mask = lab == best_label
        lumen_mask = binary_closing(lumen_mask, disk(3))
        lumen_mask = binary_fill_holes(lumen_mask)

        if visualize:
            fig, axes = plt.subplots(1, 6, figsize=(24, 4))

            axes[0].imshow(img, cmap="gray")
            axes[0].set_title("Input")
            axes[0].axis("off")

            axes[1].imshow(smoothed, cmap="gray")
            axes[1].set_title("Smoothed")
            axes[1].axis("off")

            axes[2].imshow(dark_mask, cmap="gray")
            axes[2].set_title("Dark candidates")
            axes[2].axis("off")

            axes[3].imshow(lab > 0, cmap="gray")
            axes[3].set_title("Cleaned components")
            axes[3].axis("off")

            axes[4].imshow(lumen_mask, cmap="gray")
            axes[4].set_title("Chosen lumen mask")
            axes[4].axis("off")

            axes[5].imshow(img, cmap="gray")
            axes[5].contour(lumen_mask, levels=[0.5], colors="red", linewidths=1.5)
            axes[5].set_title("Overlay")
            axes[5].axis("off")

            plt.tight_layout()
            plt.show()

        return lumen_mask

    def place_markers_in_mask(self, mask, n_points=15):
        mask = np.asarray(mask).astype(bool)
        h, w = mask.shape

        allowed_mask = mask.copy()
        allowed_mask[:, :self.side_buffer] = False
        allowed_mask[:, max(0, w - self.side_buffer):] = False

        ys, xs = np.where(allowed_mask)

        if len(xs) < n_points:
            raise ValueError(
                f"Allowed mask contains fewer pixels than requested markers "
                f"after applying side_buffer={self.side_buffer}."
            )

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

    def detect_lumen_and_place_markers(self, image, n_points=15):
        lumen_mask = self.find_lumen_mask(image)
        points = self.place_markers_in_mask(lumen_mask, n_points=n_points)
        return lumen_mask, points

    @staticmethod
    def crop_mask_with_bbox(mask, bbox):
        y_min, y_max, x_min, x_max = bbox
        return mask[y_min:y_max, x_min:x_max]

    @staticmethod
    def shift_points_to_full_image(points_crop, bbox):
        y_min, y_max, x_min, x_max = bbox

        points_crop = np.asarray(points_crop, dtype=np.float32)
        points_full = points_crop.copy()
        points_full[:, 0] += x_min
        points_full[:, 1] += y_min

        return points_full

    @staticmethod
    def show_lumen_markers(image, lumen_mask, points, gold_mask=None, figsize=(10, 6)):
        plt.figure(figsize=figsize)

        if image.ndim == 2:
            plt.imshow(image, cmap="gray", vmin=0, vmax=255)
        else:
            plt.imshow(image)

        if gold_mask is not None:
            gold_mask = np.asarray(gold_mask)
            plt.imshow(gold_mask, cmap="spring", alpha=0.35)

        plt.contour(lumen_mask, levels=[0.5], linewidths=1, colors="cyan")

        for i, (x, y) in enumerate(points, start=1):
            plt.plot(x, y, marker="o", markersize=5, color="yellow")
            plt.text(x + 3, y, str(i), fontsize=9, color="white")

        plt.title("Automatic lumen markers + gold-standard mask")
        plt.axis("on")
        plt.show()

    def run_full_pipeline(self, image_input, n_points=15, show_crop=False, show_final=False):
        """
        Full pipeline:
        1. Crop image
        2. Detect lumen in cropped image
        3. Place markers in lumen
        4. Convert points back to full-image coordinates

        Returns
        -------
        result : dict
            {
                "original_image": ...,
                "cropped_image": ...,
                "bbox": ...,
                "lumen_mask_crop": ...,
                "points_crop": ...,
                "points_full": ...
            }
        """
        img = self._load_image(image_input)
        cropped, bbox = self.crop_remove_black_frame_and_border_text(img, show=show_crop)
        lumen_mask = self.find_lumen_mask(cropped, visualize=False)
        points_crop = self.place_markers_in_mask(lumen_mask, n_points=n_points)
        points_full = self.shift_points_to_full_image(points_crop, bbox)

        if show_final:
            self.show_lumen_markers(cropped, lumen_mask, points_crop)

        return {
            "original_image": img,
            "cropped_image": cropped,
            "bbox": bbox,
            "lumen_mask_crop": lumen_mask,
            "points_crop": points_crop,
            "points_full": points_full,
        }
    