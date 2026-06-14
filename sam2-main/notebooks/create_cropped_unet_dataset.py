#!/usr/bin/env python3

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi


def resolve_path(base_dir, csv_value):
    csv_value = str(csv_value).strip()
    if os.path.isabs(csv_value):
        return csv_value
    return os.path.join(base_dir, csv_value)


def crop_remove_black_frame_and_border_text(
    image_input,
    black_threshold=65,
    min_component_area=1000,
    padding=2,
    single_blob_vertical_buffer=75,
    min_distance=75,
    fixed_vertical_trim=75,
):
    img = np.asarray(image_input)

    if img.ndim == 3:
        gray = np.mean(img[..., :3], axis=2).astype(np.float32)
    else:
        gray = img.astype(np.float32)

    mask_threshold = gray > black_threshold
    mask_filled = ndi.binary_fill_holes(mask_threshold)
    mask_opened = ndi.binary_opening(mask_filled, structure=np.ones((3, 3)))
    mask_closed = ndi.binary_closing(mask_opened, structure=np.ones((5, 5)))

    labeled, n = ndi.label(mask_closed)
    if n == 0:
        raise ValueError("No content found.")

    cleaned_mask = np.zeros_like(mask_closed, dtype=bool)
    n_large_components = 0

    for label_id in range(1, n + 1):
        comp = labeled == label_id
        area = comp.sum()
        if area >= min_component_area:
            cleaned_mask |= comp
            n_large_components += 1

    if cleaned_mask.sum() == 0:
        raise ValueError("No large content component found. Lower min_component_area.")

    ys, xs = np.where(cleaned_mask)
    y_min, y_max = ys.min(), ys.max() + 1
    x_min, x_max = xs.min(), xs.max() + 1

    y_min = max(0, y_min - padding)
    y_max = min(img.shape[0], y_max + padding)
    x_min = max(0, x_min - padding)
    x_max = min(img.shape[1], x_max + padding)

    if n_large_components == 1:
        y_min = max(0, y_min - single_blob_vertical_buffer)
        y_max = min(img.shape[0], y_max + single_blob_vertical_buffer)

    elif n_large_components > 1:
        large_components = []
        large_component_areas = []

        for label_id in range(1, n + 1):
            comp = labeled == label_id
            area = comp.sum()
            if area >= min_component_area:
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
                if any(distance_matrix[j, i] <= min_distance for i in connected_to_largest):
                    connected_to_largest.add(j)
                    changed = True

        if len(connected_to_largest) > 1:
            y_min = max(0, y_min - single_blob_vertical_buffer)
            y_max = min(img.shape[0], y_max + single_blob_vertical_buffer)

    y_min = max(y_min, fixed_vertical_trim)
    y_max = min(y_max, img.shape[0] - fixed_vertical_trim)

    if y_max <= y_min or x_max <= x_min:
        raise ValueError("Invalid crop bounds produced.")

    return img[y_min:y_max, x_min:x_max], (y_min, y_max, x_min, x_max)


def ensure_uint8_if_bool(arr):
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8) * 255
    return arr


def save_array_image(arr, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = ensure_uint8_if_bool(arr)
    Image.fromarray(arr).save(output_path)


def build_output_paths(base_dir, output_root, image_rel, mask_rel):
    image_name = Path(image_rel).name
    mask_name = Path(mask_rel).name

    image_out = output_root / "images" / image_name
    mask_out = output_root / "masks" / mask_name

    image_csv_rel = os.path.relpath(image_out, base_dir)
    mask_csv_rel = os.path.relpath(mask_out, base_dir)
    return image_out, mask_out, image_csv_rel, mask_csv_rel


def crop_pair(base_dir, output_root, image_rel, mask_rel, crop_kwargs):
    image_path = resolve_path(base_dir, image_rel)
    mask_path = resolve_path(base_dir, mask_rel)

    image = np.array(Image.open(image_path))
    mask = np.array(Image.open(mask_path))

    cropped_image, bbox = crop_remove_black_frame_and_border_text(image, **crop_kwargs)
    y_min, y_max, x_min, x_max = bbox
    cropped_mask = mask[y_min:y_max, x_min:x_max]

    image_out, mask_out, image_csv_rel, mask_csv_rel = build_output_paths(
        base_dir=base_dir,
        output_root=output_root,
        image_rel=image_rel,
        mask_rel=mask_rel,
    )

    save_array_image(cropped_image, image_out)
    save_array_image(cropped_mask, mask_out)

    return {
        "imageid": image_csv_rel,
        "maskid": mask_csv_rel,
        "crop_y_min": y_min,
        "crop_y_max": y_max,
        "crop_x_min": x_min,
        "crop_x_max": x_max,
        "original_imageid": image_rel,
        "original_maskid": mask_rel,
    }


def process_split_csv(csv_path, base_dir, output_root, crop_kwargs, cache):
    df = pd.read_csv(csv_path)
    split_rows = []
    manifest_rows = []
    failure_rows = []

    for row in df.to_dict(orient="records"):
        image_rel = row["imageid"]
        mask_rel = row["maskid"]
        cache_key = (image_rel, mask_rel)

        try:
            if cache_key not in cache:
                cache[cache_key] = crop_pair(
                    base_dir=base_dir,
                    output_root=output_root,
                    image_rel=image_rel,
                    mask_rel=mask_rel,
                    crop_kwargs=crop_kwargs,
                )

            result = cache[cache_key]
            split_rows.append({
                "imageid": result["imageid"],
                "maskid": result["maskid"],
            })
            manifest_rows.append({
                "split_csv": csv_path.name,
                **result,
            })
        except Exception as exc:
            failure_rows.append({
                "split_csv": csv_path.name,
                "imageid": image_rel,
                "maskid": mask_rel,
                "error": str(exc),
            })

    return pd.DataFrame(split_rows), pd.DataFrame(manifest_rows), pd.DataFrame(failure_rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Crop all images and masks using the same border-removal logic as "
            "Fine_tuneing_models_UPDATED.ipynb, and write new split CSVs for U-Net."
        )
    )
    parser.add_argument(
        "--base-dir",
        default="/Users/nicolai/Documents/Bachelors/sam2-main/notebooks",
        help="Dataset base directory used to resolve CSV imageid/maskid paths.",
    )
    parser.add_argument(
        "--csv-dir",
        default="train_csv",
        help="Directory containing split CSVs, relative to base-dir unless absolute.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train_80.csv", "val_10.csv", "test_10.csv"],
        help="Split CSV filenames to process.",
    )
    parser.add_argument(
        "--output-dir",
        default="cropped_unet_dataset",
        help="Output directory, relative to base-dir unless absolute.",
    )
    parser.add_argument("--black-threshold", type=int, default=65)
    parser.add_argument("--min-component-area", type=int, default=1000)
    parser.add_argument("--padding", type=int, default=2)
    parser.add_argument("--single-blob-vertical-buffer", type=int, default=75)
    parser.add_argument("--min-distance", type=int, default=75)
    parser.add_argument("--fixed-vertical-trim", type=int, default=75)
    return parser.parse_args()


def main():
    args = parse_args()

    base_dir = Path(args.base_dir).resolve()
    csv_dir = Path(args.csv_dir)
    if not csv_dir.is_absolute():
        csv_dir = base_dir / csv_dir

    output_root = Path(args.output_dir)
    if not output_root.is_absolute():
        output_root = base_dir / output_root

    (output_root / "images").mkdir(parents=True, exist_ok=True)
    (output_root / "masks").mkdir(parents=True, exist_ok=True)
    (output_root / "train_csv").mkdir(parents=True, exist_ok=True)

    crop_kwargs = {
        "black_threshold": args.black_threshold,
        "min_component_area": args.min_component_area,
        "padding": args.padding,
        "single_blob_vertical_buffer": args.single_blob_vertical_buffer,
        "min_distance": args.min_distance,
        "fixed_vertical_trim": args.fixed_vertical_trim,
    }

    cache = {}
    all_manifest_frames = []
    all_failure_frames = []

    print(f"Base dir: {base_dir}")
    print(f"CSV dir: {csv_dir}")
    print(f"Output dir: {output_root}")
    print(f"Crop params: {crop_kwargs}")

    for split_name in args.splits:
        csv_path = csv_dir / split_name
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing split CSV: {csv_path}")

        print(f"\nProcessing split: {split_name}")
        split_df, manifest_df, failure_df = process_split_csv(
            csv_path=csv_path,
            base_dir=base_dir,
            output_root=output_root,
            crop_kwargs=crop_kwargs,
            cache=cache,
        )

        split_output_path = output_root / "train_csv" / split_name
        split_df.to_csv(split_output_path, index=False)
        print(f"Saved {len(split_df)} cropped rows to {split_output_path}")

        if not manifest_df.empty:
            all_manifest_frames.append(manifest_df)
        if not failure_df.empty:
            all_failure_frames.append(failure_df)
            print(f"Encountered {len(failure_df)} failures in {split_name}")

    if all_manifest_frames:
        manifest = pd.concat(all_manifest_frames, ignore_index=True)
        manifest.drop_duplicates(
            subset=["original_imageid", "original_maskid", "split_csv"],
            inplace=True,
        )
        manifest_path = output_root / "crop_manifest.csv"
        manifest.to_csv(manifest_path, index=False)
        print(f"\nSaved crop manifest to {manifest_path}")

    if all_failure_frames:
        failures = pd.concat(all_failure_frames, ignore_index=True)
        failures_path = output_root / "crop_failures.csv"
        failures.to_csv(failures_path, index=False)
        print(f"Saved failures to {failures_path}")
        print(f"Total failures: {len(failures)}")
    else:
        print("\nCompleted without crop failures.")

    print("\nDone.")


if __name__ == "__main__":
    main()
