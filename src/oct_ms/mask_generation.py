# This script generates segmentation masks for OCT datasets (MS and Duke).
# It reads image and label data, creates boundary masks, and saves preprocessed images and masks.

import json
from scipy.io import loadmat
from pathlib import Path
import matplotlib.pyplot as plt
from rich.progress import Progress

import numpy as np
from PIL import Image, ImageDraw


def read_label(label_file: Path):
    # Read label data from a JSON file
    with open(label_file, "r") as f:
        data = json.load(f)
    return data


def generate_coords(boundary: list[float]) -> list[tuple[int, int]]:
    # Start with bottom left coords
    coords = [
        (0, 0.0),
    ]

    # Add each point in the boundary
    for iidx, val in enumerate(boundary):
        coords.append((iidx, val))

    # Add bottom right corner
    coords.append((len(boundary), 0))

    # Remove NaN values from coordinates
    coords = np.array(coords)
    coords = coords[~np.isnan(coords).any(axis=1)]

    # Correct top left and top right corners
    if coords[1, 0] != 0:
        coords = np.insert(coords, 1, [0, coords[1, 1]], axis=0)

    if coords[-2, 0] != len(boundary):
        coords = np.insert(coords, -1, [[len(boundary), coords[-2, 1]]], axis=0)

    # Make polygon
    coords = coords.astype(int)
    coords = [tuple(coord.tolist()) for coord in coords]

    return coords


def make_mask(
    image: Image.Image,
    label_data: dict | np.ndarray,
    output_dir: Path,
    output_filename: str,
    label_key: str | None,
    mask_source: None | str = None,
    crop: None | tuple[int, int, int, int] = None,
):
    # Ensure output and ez directories exist
    mask_dir = output_dir / "masks"
    ez_dir = output_dir / "ez"
    images_dir = output_dir / "images"

    if mask_source is not None:
        mask_dir = mask_dir / mask_source
        ez_dir = ez_dir / mask_source
        images_dir = images_dir / mask_source

    mask_dir.mkdir(parents=True, exist_ok=True)
    ez_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    pp_mask_path = mask_dir / output_filename
    pp_ez_path = ez_dir / output_filename
    pp_img_path = images_dir / output_filename

    # Create a mask image from label data and save resized images/masks
    # label_data is y coordinates for each boundary
    # make masks for each boundary
    mask = Image.new("L", image.size, 0)
    mask1 = ImageDraw.Draw(mask)

    if label_key is None and isinstance(label_data, np.ndarray):
        label_data = {"bds": label_data.tolist()}
        label_key = "bds"

    for idx, boundary in enumerate(reversed(label_data[label_key])):
        coords = generate_coords(boundary)
        mask1.polygon(coords, fill=idx + 1)

    if crop is not None:
        # Crop the image and mask if crop coordinates are provided
        x_min, x_max, top, bottom = crop
        width, height = image.size

        margin = int((bottom - top) * 0.3)

        # Ensure crop dimensions are within image bounds
        x_min = max(0, x_min)
        x_max = min(width, x_max)
        top = max(0, top - margin)
        bottom = min(height, bottom + margin)

        crop_dims = (x_min, top, x_max, bottom)

        # Crop the image and mask, but keep the aspect ratio
        image = image.crop(crop_dims)
        mask = mask.crop(crop_dims)

    # Resize both Image and Mask to 512x512
    resized_image = image.resize((512, 512))
    resized_mask = mask.resize((512, 512))

    resized_image.save(pp_img_path)
    resized_mask.save(pp_mask_path)

    # Matplotlib mask for easy visualization
    resized_mask = np.array(resized_mask)

    plt.close("all")
    _, ax = plt.subplots()
    ax.imshow(resized_mask)
    ax.axis("off")
    plt.savefig(pp_ez_path, bbox_inches="tight", pad_inches=0)


def process_oct_ms():
    # Process the MS OCT dataset: read images/labels, generate masks
    images = Path("./data/raw/ms/processed_data/image")
    labels = Path("./data/raw/ms/processed_data/label")

    image_files = sorted(list(images.glob("*.png")))
    label_files = sorted(list(labels.glob("*.txt")))

    for image, label in zip(image_files, label_files):
        label_data = read_label(label)
        image_data = Image.open(image)
        make_mask(
            image_data,
            label_data,
            output_dir=Path("./preprocessed_data/ms"),
            output_filename=image.stem + ".png",
            label_key="bds",
        )


def process_oct_duke():
    # Process the Duke OCT dataset: read .mat files, generate masks
    images = Path("./data/raw/duke/")

    mat_files = list(images.glob("*.mat"))
    with Progress() as progress:
        task_mat = progress.add_task(
            "[cyan]Processing .mat files...", total=len(mat_files)
        )
        for image in mat_files:
            data = loadmat(image)

            images_arr = data["images"]
            num_slices = images_arr.shape[2]
            print(f"Image shape: {images_arr.shape}")
            task_slice = progress.add_task(
                f"[green]Processing slices in {image.name}...", total=num_slices
            )
            for slice in range(num_slices):

                # For each slice, extract the image
                img_slice = Image.fromarray(images_arr[:, :, slice]).convert("L")

                # Multiple different keys in the data
                for key in [
                    "automaticFluidDME",
                    "manualFluid1",
                    "manualFluid2",
                    "automaticLayersDME",
                    "automaticLayersNormal",
                    "manualLayers1",
                    "manualLayers2",
                ]:

                    # Create a directory for the masks and the ez-view
                    output_dir = Path("./data/preprocessed_data/duke")

                    mask_slice = data[key][:, :, slice]

                    if np.isnan(mask_slice).all():
                        # If the mask slice is all NaN, skip it
                        continue

                    # Two types of mask: fluid are spacial 2d, layers are 1d
                    # First handle 2D Arrays (fluid masks)
                    if mask_slice.shape == (496, 768):
                        # Convert all non-zero numbers to 1 - fluid is labeled per region
                        mask_slice = np.where(mask_slice > 0, 1, 0).astype(np.uint8)
                        mask = Image.fromarray(mask_slice)
                        mask = mask.convert("L")
                        resized_mask = mask.resize((512, 512))

                        # Save the mask as a easy-view image
                        _, ax = plt.subplots()
                        ax.imshow(np.array(resized_mask))
                        ax.axis("off")

                        ez_filepath = (
                            output_dir / "ez" / key / f"{image.stem}_slice_{slice}.png"
                        )
                        ez_filepath.parent.mkdir(parents=True, exist_ok=True)
                        plt.savefig(ez_filepath, bbox_inches="tight", pad_inches=0)

                        # Also save the mask as something that can be used for training
                        mask_filepath = (
                            output_dir
                            / "masks"
                            / key
                            / f"{image.stem}_slice_{slice}.png"
                        )
                        mask_filepath.parent.mkdir(parents=True, exist_ok=True)

                        mask.save(mask_filepath)

                        # Lastly, save the image slice
                        resized_img_slice = img_slice.resize((512, 512))
                        img_filepath = (
                            output_dir
                            / "images"
                            / key
                            / f"{image.stem}_slice_{slice}.png"
                        )
                        img_filepath.parent.mkdir(parents=True, exist_ok=True)
                        resized_img_slice.save(img_filepath)

                    # Also handle the case where the masks are 1D arrays (layers)
                    elif mask_slice.shape == (8, 768):

                        # Find the index of the first non-nan value in each row
                        mask_slice_nan_mask = np.isnan(mask_slice).astype(np.uint8)
                        mask_index_min = np.min(
                            np.nanargmin(mask_slice_nan_mask, axis=1)
                        )

                        # Reverse the mask slice nan mask
                        mask_slice_nan_mask = np.flip(mask_slice_nan_mask, axis=1)
                        mask_index_max = np.max(
                            768 - np.nanargmin(mask_slice_nan_mask, axis=1)
                        )

                        # Find the top and bottom of the mask
                        top = np.nanmin(mask_slice)
                        bottom = np.nanmax(mask_slice)
                        make_mask(
                            image=img_slice,
                            label_data=mask_slice,
                            output_dir=output_dir,
                            output_filename=f"{image.stem}_slice_{slice}.png",
                            label_key=None,
                            mask_source=key,
                            crop=(mask_index_min, mask_index_max, top, bottom),
                        )

                    else:
                        print(
                            f"Unexpected mask shape {mask_slice.shape} for {image.name}, skipping."
                        )

                progress.advance(task_slice)
            progress.advance(task_mat)


if __name__ == "__main__":
    # Process the OCT-MS dataset
    process_oct_ms()
    process_oct_duke()
