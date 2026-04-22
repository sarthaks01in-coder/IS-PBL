"""Load and clean a signature image. Returns a fixed-size binary numpy array."""

import cv2
import numpy as np

OUTPUT_SIZE = (150, 220)  # (height, width)


def preprocess(image_path):
    """Load and clean a signature image. Returns a fixed-size binary numpy array."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Otsu's threshold, inverted so signature pixels are white (255) on black (0).
    _, binary = cv2.threshold(
        img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Crop to the bounding box of non-zero (signature) pixels.
    ys, xs = np.where(binary > 0)
    if ys.size and xs.size:
        binary = binary[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # cv2.resize expects (width, height).
    h, w = OUTPUT_SIZE
    resized = cv2.resize(binary, (w, h), interpolation=cv2.INTER_AREA)

    return resized.astype(np.float32) / 255.0


if __name__ == "__main__":
    import glob

    candidates = glob.glob("data/**/*.png", recursive=True) + \
                 glob.glob("data/**/*.jpg", recursive=True)
    if not candidates:
        print("No images found under data/. Place a signature image there to test.")
    else:
        sample = candidates[0]
        out = preprocess(sample)
        print(f"Input : {sample}")
        print(f"Shape : {out.shape}")
        print(f"Range : min={out.min():.3f}, max={out.max():.3f}")
