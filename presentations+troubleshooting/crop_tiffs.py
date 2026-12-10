
from pathlib import Path
import tifffile

input_dir = Path("/media/ben4X/(H)GLUT1/Raw/tiff/658-1")
output_dir = Path("/media/ben4X/(H)GLUT1/Raw/tiff/658-1_cropped")

# Crop coordinates
x = 648
y = 780
width = 7536
height = 9876

# Prevent accidentally overwriting an existing output folder
if output_dir.exists():
    raise FileExistsError(
        f"Output folder already exists: {output_dir}"
    )

output_dir.mkdir(parents=True)

# Find all C0 and C1 TIFF files
files = sorted(
    f for f in input_dir.iterdir()
    if f.suffix.lower() in (".tif", ".tiff")
    and not f.name.startswith("._")
    and ("_C0_" in f.name or "_C1_" in f.name)
)


if not files:
    raise RuntimeError("No C0/C1 TIFF files found.")

print(f"Found {len(files)} TIFF files.")

for i, file in enumerate(files, start=1):
    try:
        image = tifffile.imread(file)
    except Exception as e:
        print(f"FAILED FILE: {file}")
        print(f"ERROR: {e}")
        raise

    if image.ndim != 2:
        raise ValueError(
            f"Unexpected image dimensions in {file.name}: {image.shape}"
        )

    # Check that crop fits inside the image
    if y + height > image.shape[0] or x + width > image.shape[1]:
        raise ValueError(
            f"Crop exceeds image boundaries: {file.name}, "
            f"image shape={image.shape}"
        )

    # Crop without modifying original
    cropped = image[y:y + height, x:x + width]

    # Save cropped copy
    output_file = output_dir / file.name
    tifffile.imwrite(output_file, cropped, metadata=None)

    if i % 25 == 0:
        print(f"Processed {i}/{len(files)}")

print("Finished!")
print(f"Cropped images saved to: {output_dir}")
