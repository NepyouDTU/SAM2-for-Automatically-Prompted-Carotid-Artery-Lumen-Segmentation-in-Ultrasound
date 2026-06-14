import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
from scipy.interpolate import interp1d
from skimage.draw import polygon

# === SETTINGS ===
base_dir = "/Users/nicolai/Documents/Bachelors/sam2-main/notebooks"
save_dir = os.path.join(base_dir, "SEGMENTATIONS", "manual_segmentations")
os.makedirs(save_dir, exist_ok=True)

def load_boundary(path):
    coords = np.loadtxt(path)
    if coords.ndim != 2:
        raise ValueError(f"Unexpected shape in {path}: {coords.shape}")
    if coords.shape[0] == 2 and coords.shape[1] > 2:
        x, y = coords[0, :], coords[1, :]
    elif coords.shape[1] == 2:
        x, y = coords[:, 0], coords[:, 1]
    else:
        raise ValueError(f"Unexpected shape in {path}: {coords.shape}")
    return x, y

def interpolate_curve(x, y, n_points=512):
    """Smooth the clicked curve for more regular polygon generation."""
    # ensure monotonic x for interpolation
    order = np.argsort(x)
    x, y = x[order], y[order]
    f = interp1d(x, y, kind='linear', fill_value='extrapolate')
    x_new = np.linspace(np.min(x), np.max(x), n_points)
    y_new = f(x_new)
    return x_new, y_new

def make_mask(img_shape, x_upper, y_upper, x_lower, y_lower):
    """Generate binary mask between two boundaries."""
    poly_x = np.concatenate([x_upper, x_lower[::-1]])
    poly_y = np.concatenate([y_upper, y_lower[::-1]])
    mask = np.zeros(img_shape[:2], dtype=np.uint8)
    rr, cc = polygon(poly_y, poly_x, mask.shape)
    mask[rr, cc] = 1
    return mask

# === Iterate over dataset ===
images_dir = os.path.join(base_dir, "IMAGES")
seg_dir = os.path.join(base_dir, "SEGMENTATIONS", "Manual-A1")

for fname in sorted(os.listdir(images_dir)):
    if not fname.lower().endswith(".tiff"):
        continue

    image_id = os.path.splitext(fname)[0]
    save_path = os.path.join(save_dir, f"{image_id}_mask.npy")
    if os.path.exists(save_path):
        print(f"Skipping {image_id}, mask already exists.")
        continue

    image_path = os.path.join(images_dir, fname)
    li_path = os.path.join(seg_dir, f"{image_id}-LI.txt")
    ma_path = os.path.join(seg_dir, f"{image_id}-MA.txt")
    if not os.path.exists(li_path):
        print(f"Skipping {image_id}: no LI file found.")
        continue

    img = np.array(Image.open(image_path))
    x_li, y_li = load_boundary(li_path)

    # === Manual annotation of upper boundary ===
    fig, ax = plt.subplots()
    ax.imshow(img, cmap="gray")
    ax.plot(x_li, y_li, 'r-', linewidth=2, label='Lower (LI)')
    ax.set_title(f"Click upper boundary for {image_id}\nRight-click or press Enter to finish")
    ax.legend()
    pts = np.asarray(plt.ginput(n=-1, timeout=0))
    plt.close(fig)

    if len(pts) < 2:
        print(f"Skipped {image_id}, not enough points.")
        continue

    # Interpolate both boundaries for smooth polygon
    x_up, y_up = interpolate_curve(pts[:, 0], pts[:, 1])
    x_li_i, y_li_i = interpolate_curve(x_li, y_li)

    mask = make_mask(img.shape, x_up, y_up, x_li_i, y_li_i)

    # Plot
    overlay = np.zeros((*mask.shape, 4))
    overlay[mask == 1] = [1, 0, 0, 0.4]  # red transparent overlay

    plt.figure(figsize=(8,6))
    plt.imshow(img, cmap='gray')
    plt.imshow(overlay)
    plt.title(f"Lumen mask preview: {image_id}")
    plt.axis('off')
    plt.show()

    confirm = input("Save this mask? (y/n): ").strip().lower()
    if confirm != 'y':
        print(f"Skipped saving for {image_id}.")
        continue

    np.save(save_path, mask.astype(np.uint8))
    print(f" Saved mask for {image_id} at {save_path}")
