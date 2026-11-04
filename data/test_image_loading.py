from pathlib import Path
from PIL import Image
import numpy as np

test_dir = Path("data/test_images")
test_dir.mkdir(parents=True, exist_ok=True)

image_path = test_dir / "sample.png"

# Create a small test image.
sample = Image.new("RGB", (64, 48), (255, 0, 0))
sample.save(image_path)

def load_image_file(file, mode="RGB"):
    with Image.open(file) as im:
        if mode:
            im = im.convert(mode)
        return np.array(im)

# Test RGB loading.
rgb = load_image_file(image_path)
assert rgb.shape == (48, 64, 3)
assert rgb.dtype == np.uint8
print("PASS: RGB image loading")

# Test grayscale loading.
gray = load_image_file(image_path, mode="L")
assert gray.shape == (48, 64)
print("PASS: Grayscale image loading")

# Test original image remains unchanged.
with Image.open(image_path) as im:
    assert im.mode == "RGB"
    assert im.size == (64, 48)
print("PASS: Original image preserved")

print("RESULT: 3/3 IMAGE TESTS PASSED")
