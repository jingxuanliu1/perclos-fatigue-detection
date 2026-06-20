from __future__ import annotations

"""Create a contact sheet for fast manual review of exported predictions."""
# Finds difficult eye crops where the model may be wrong,
#  so I can review and improve the dataset.
import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    # User provides the review folder created by export_prediction_review_crops.py.
    parser = argparse.ArgumentParser(description="Create a contact sheet from review preview images.")
    parser.add_argument("--review-root", required=True, help="Folder containing *_preview.png files.")
    parser.add_argument("--output", default="contact_sheet_first_40.jpg", help="Output image filename.")
    parser.add_argument("--max-images", type=int, default=40, help="Maximum preview images to include.")
    return parser.parse_args()


def main() -> None:
    # Read command-line settings.
    args = parse_args()
    root = Path(args.review_root)
    # Select the first N preview images from the review folder.
    images = sorted(root.glob("*_preview.png"))[: args.max_images]
    # Each preview image is resized into a fixed-size tile.
    thumb_width, thumb_height = 300, 120
    label_height = 22
    columns = 4
    # Compute how many rows are needed for the grid.
    rows = max(1, (len(images) + columns - 1) // columns)

    # Create a blank canvas for the full contact sheet.
    sheet = Image.new("RGB", (columns * thumb_width, rows * (thumb_height + label_height)), (230, 230, 230))
    for index, image_path in enumerate(images):
        # Open and resize one preview image.
        image = Image.open(image_path).convert("RGB")
        image.thumbnail((thumb_width, thumb_height))
        # Create one tile containing image plus filename label.
        tile = Image.new("RGB", (thumb_width, thumb_height + label_height), "white")
        tile.paste(image, ((thumb_width - image.width) // 2, 0))
        ImageDraw.Draw(tile).text((4, thumb_height + 4), image_path.name[:42], fill=(0, 0, 0))
        # Paste tile into the correct row/column position.
        sheet.paste(tile, ((index % columns) * thumb_width, (index // columns) * (thumb_height + label_height)))

    output_path = root / args.output
    sheet.save(output_path, quality=92)
    print(output_path)


if __name__ == "__main__":
    main()
