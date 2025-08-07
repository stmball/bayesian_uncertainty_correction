from pathlib import Path
from random import shuffle
from shutil import copy


def split_ms_data(input_datapath: Path):

    # 21 MS images, 14 HC images
    ms, hc = list(range(21)), list(range(14))

    shuffle(ms)
    shuffle(hc)

    to_id = lambda x: str(x + 1).zfill(2)

    # Split into 80% train and 20% test balanced by class
    train_ms = list(map(to_id, ms[: int(len(ms) * 0.8)]))
    train_hc = list(map(to_id, hc[: int(len(hc) * 0.8)]))
    test_ms = list(map(to_id, ms[int(len(ms) * 0.8) :]))
    test_hc = list(map(to_id, hc[int(len(hc) * 0.8) :]))

    # Find all images starting with msxx where xx is the number - maybe a better way to do this!
    all_ms = list((input_datapath / "images").glob("ms*.png"))
    train_ms = [x for x in all_ms if x.stem[2:4] in train_ms]
    test_ms = [x for x in all_ms if x.stem[2:4] in test_ms]

    all_hc = list((input_datapath / "images").glob("hc*.png"))
    train_hc = [x for x in all_hc if x.stem[2:4] in train_hc]
    test_hc = [x for x in all_hc if x.stem[2:4] in test_hc]

    train_images = train_ms + train_hc
    test_images = test_ms + test_hc

    train_masks = [x.parent.parent / "masks" / f"{x.name}" for x in train_images]
    test_masks = [x.parent.parent / "masks" / f"{x.name}" for x in test_images]

    # Exporting time
    training_images_filepath = input_datapath / "training" / "images"
    training_masks_filepath = input_datapath / "training" / "masks"
    validation_images_filepath = input_datapath / "validation" / "images"
    validation_masks_filepath = input_datapath / "validation" / "masks"

    for dataset, filepath in zip(
        [train_images, train_masks, test_images, test_masks],
        [
            training_images_filepath,
            training_masks_filepath,
            validation_images_filepath,
            validation_masks_filepath,
        ],
    ):
        filepath.mkdir(parents=True, exist_ok=True)
        for image in dataset:
            copy(image, filepath / image.name)


def split_duke_data(input_datapath: Path):

    # 10 Duke patients
    patients = list(range(10))
    shuffle(patients)

    to_id = lambda x: f"Subject_{str(x + 1).zfill(2)}"

    # Split into 80% train and 20% test balanced by class
    train_patients = list(map(to_id, patients[: int(len(patients) * 0.8)]))
    test_patients = list(map(to_id, patients[int(len(patients) * 0.8) :]))

    # First, split the images
    image_path = input_datapath / "images"
    all_images = list(image_path.glob("**/*.png"))

    train_images = [x for x in all_images if x.stem[:10] in train_patients]
    test_images = [x for x in all_images if x.stem[:10] in test_patients]

    if train_images == [] or test_images == []:
        raise ValueError("No images found for the specified train/test split.")

    training_images_filepath = input_datapath / "training" / "images"
    validation_images_filepath = input_datapath / "validation" / "images"

    for dataset, filepath in zip(
        [train_images, test_images],
        [training_images_filepath, validation_images_filepath],
    ):
        filepath.mkdir(parents=True, exist_ok=True)
        for image in dataset:
            key = image.parent.name
            (filepath / key).mkdir(parents=True, exist_ok=True)
            copy(image, filepath / key / image.name)

    # Next, split the masks.

    for mask_type in input_datapath.glob("masks/*"):
        if not mask_type.is_dir():
            continue

        all_masks = list(mask_type.glob("*.png"))

        train_masks = [x for x in all_masks if x.stem[:10] in train_patients]
        test_masks = [x for x in all_masks if x.stem[:10] in test_patients]

        training_masks_filepath = input_datapath / "training" / "masks" / mask_type.name
        validation_masks_filepath = (
            input_datapath / "validation" / "masks" / mask_type.name
        )

        for dataset, filepath in zip(
            [train_masks, test_masks],
            [training_masks_filepath, validation_masks_filepath],
        ):
            filepath.mkdir(parents=True, exist_ok=True)
            for mask in dataset:
                # Some masks might not exist, so we check.
                if not mask.is_file():
                    continue
                copy(mask, filepath / mask.name)


def validate_duke_data(input_datapath: Path):
    duke_images = list((input_datapath / "images").glob("*.png"))
    duke_masks = list((input_datapath / "masks").glob("**/*.png"))

    # Get slices we have masks for
    valid_images = set([a.stem for a in duke_masks])

    #  Check if all images have a corresponding mask
    for image in duke_images:
        if image.stem not in valid_images:
            # Delete this image form the images folder
            image.unlink()


if __name__ == "__main__":
    # input_datapath = Path("./data/preprocessed_data/ms")
    # split_ms_data(input_datapath)

    input_datapath = Path("./data/preprocessed_data/duke")
    validate_duke_data(input_datapath)
    split_duke_data(input_datapath)
