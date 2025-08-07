"""Module for predicting all the images in a folder using a pretrained model."""

from pathlib import Path

import numpy as np
import torch
from rich.progress import track
from torch.utils.data import DataLoader

from oct_ms.utils import OCT_MS_Dataset

# Important inits if not already
torch.cuda.empty_cache()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def coerce_to_path(path: Path | str) -> Path:
    """Corce a string to a Path object.

    Args:
        path: Path in str or Path format.

    Returns:
        Coerced path in Path format.
    """
    return path if isinstance(path, Path) else Path(path)


def predict_batch(
    batch: torch.Tensor, outer_repeat: int, inner_repeat: int, model: torch.nn.Module
) -> tuple:
    outputs = []

    for _ in range(outer_repeat):
        image, image_path = batch
        image = image.to(device)

        # Stack the image for input into the model
        image = image.repeat_interleave(inner_repeat, dim=0)
        output = model(image)
        output = output.cpu().detach().numpy()
        outputs.append(output)

    # The images usually have some extra characters in the name
    image_path = image_path[0].strip("'\"(),")

    # Stack masks and outputs
    outputs = np.concatenate(outputs, axis=0)

    return outputs, image_path


def predict_labels(
    images_folder: Path | str, test_model_path: Path | str, output_path: Path | str
):
    """Predict all the labels in a folder using a pretrained model.

    Args:
        images_folder: Folder containing all images and masks.
        test_model_path: Path to pretrained model.
        output_path: Path to save the output.
    """
    image_folder = coerce_to_path(images_folder)
    test_model_path = coerce_to_path(test_model_path)
    output_path = coerce_to_path(output_path)

    # Load the model
    model = torch.load(test_model_path, weights_only=False).to(device)

    # Get all the images
    all_images = list(image_folder.glob("images/*.png"))

    # Get the corresponding masks
    all_masks = [x.parent.parent / "masks" / f"{x.name}" for x in all_images]

    # Convert the above to the dataloader object
    all_dataset = OCT_MS_Dataset(images=all_images, masks=all_masks, img_size=512)
    all_dataloader = DataLoader(all_dataset, batch_size=1)

    for batch in track(all_dataloader, total=len(all_dataloader)):
        # Due to comptuational limits, we need to repeat the batch 16 times
        outputs, image_path = predict_batch(batch, 4, 4, model)

        # Save outputs
        (output_path / "test").mkdir(parents=True, exist_ok=True)
        np.save(output_path / f"output_{image_path}.npy", outputs)


if __name__ == "__main__":
    predict_labels(
        images_folder="./preprocessed_data/",
        test_model_path="./output/v1/models/model_9.pth",
        output_path="./output/v1/predictions/",
    )
