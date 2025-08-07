from collections import defaultdict
import json
import torch
from scipy.io import loadmat
from rich.progress import track
from pathlib import Path
from sklearn.metrics import f1_score

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax
from PIL import Image, ImageDraw
import pandas as pd

from oct_ms.utils import OCT_MS_Dataset
from oct_ms.predict import predict_batch
from oct_ms.mask_generation import generate_coords

images = Path("./processed_data/image")
labels = Path("./processed_data/label")

image_files = sorted(list(images.glob("*.png")))
label_files = sorted(list(labels.glob("*.txt")))


def read_label(label_file: Path):
    with open(label_file, "r") as f:
        data = json.load(f)

    return data


def split_errors(
    output: np.ndarray, last_layer: str = "LogSoftmax"
) -> tuple[np.ndarray, np.ndarray]:
    """Split errors into epistemic and aleatoric uncertainty"""

    if last_layer == "LogSoftmax":
        # Correct into softmax
        p_hat = np.exp(output)
    elif last_layer == "Raw":
        p_hat = softmax(output, axis=1)
    else:
        # Assume softmaxed already
        p_hat = output

    p_bar = p_hat.mean(axis=0)
    temp = p_hat - p_bar[None, :, :, :]
    epi = np.einsum("hwct,tdwh->cdwh", temp.T, temp) / output.shape[0]
    epi = np.einsum("whc->cwh", np.diagonal(epi, axis1=0, axis2=1))

    p_bar_diag = np.zeros((p_bar.shape[0], *p_bar.shape))
    for i in range(output.shape[1]):
        p_bar_diag[i, i, :, :] = p_bar[i, :, :]

    ale = np.einsum("hwct,tdwh->cdwh", p_hat.T, p_hat) / 64
    ale = np.einsum("whc->cwh", np.diagonal(p_bar_diag - ale, axis1=0, axis2=1))

    return epi, ale


### FIGURES ###


def figure_1():
    # Read raw data from MS
    ms_image_path = list(Path("./data/raw/ms/processed_data/image/").glob("*.png"))[0]
    ms_label_path = (
        ms_image_path.parent.parent
        / "label"
        / ms_image_path.name.replace(".png", ".txt")
    )

    ms_image = Image.open(ms_image_path)
    ms_label = read_label(ms_label_path)

    fig, ax = plt.subplots()
    ax.imshow(ms_image, cmap="gray")
    for boundary in ms_label["bds"]:
        x = np.arange(len(boundary))
        plt.plot(x, boundary, lw=1)
    ax.axis("off")
    plt.tight_layout()

    plt.savefig("./figures/figure1_ms.png", dpi=1200)

    # Now for Duke
    duke_image_path = list(Path("./data/raw/duke/").glob("*.mat"))[0]
    data = loadmat(duke_image_path)

    images_arr = data["images"]

    slice_no, flag = 0, True

    while flag:
        img_slice = Image.fromarray(images_arr[:, :, slice_no]).convert("L")

        # Multiple different keys in the data
        for key in [
            "manualLayers1",
            "manualLayers2",
        ]:
            mask_slice = data[key][:, :, slice_no]

            # Check if mask_slice is all nan
            if np.isnan(mask_slice).all():
                slice_no += 1
                break

            # Mask is in form W x H with n classes
            plt.close("all")
            fig, ax = plt.subplots()
            ax.imshow(img_slice, cmap="gray")
            ax.axis("off")
            for boundary in mask_slice:
                x = np.arange(len(boundary))
                ax.plot(x, boundary, lw=1)

            plt.tight_layout()
            plt.savefig(f"./figures/figure1_duke_{key}.png", dpi=1200)

            flag = False


def figure_3():

    dice_scores = []
    plot_flag = True

    duke_raw = Path("./data/raw/duke/").glob("*.mat")

    for mat_file in duke_raw:
        data = loadmat(mat_file)
        images_arr = data["images"]

        for slice in range(images_arr.shape[2]):

            l1_meta = None
            l2_meta = None
            l1_mask = None
            l2_mask = None

            # Multiple different keys in the data
            for key in [
                "manualLayers1",
                "manualLayers2",
            ]:
                mask_slice = data[key][:, :, slice]

                if np.isnan(mask_slice).all():
                    # No mask for this slice, skip
                    break

                # Load the mask
                mask_slice_nan_mask = np.isnan(mask_slice).astype(np.uint8)
                mask_index_min = np.min(np.nanargmin(mask_slice_nan_mask, axis=1))

                # Reverse the mask slice nan mask
                mask_slice_nan_mask = np.flip(mask_slice_nan_mask, axis=1)
                mask_index_max = np.max(768 - np.nanargmin(mask_slice_nan_mask, axis=1))

                # Find the top and bottom of the mask
                top = np.nanmin(mask_slice)
                bottom = np.nanmax(mask_slice)

                if key == "manualLayers1":
                    l1_meta = (mask_index_min, top, mask_index_max, bottom)
                    l1_mask = mask_slice
                elif key == "manualLayers2":
                    l2_meta = (mask_index_min, top, mask_index_max, bottom)
                    l2_mask = mask_slice

            if l1_mask is None or l2_mask is None:
                continue

            total_meta = (
                max(l1_meta[0], l2_meta[0]),
                min(l1_meta[1], l2_meta[1]),
                max(l1_meta[2], l2_meta[2]),
                min(l1_meta[3], l2_meta[3]),
            )

            masks = []

            for mask_slice in [l1_mask, l2_mask]:

                mask = Image.new("L", (768, 768), 0)
                mask1 = ImageDraw.Draw(mask)

                for idx, boundary in enumerate(reversed(mask_slice)):

                    coords = generate_coords(
                        boundary,
                    )
                    mask1.polygon(coords, fill=idx + 1)

                x_min, top, x_max, bottom = total_meta
                width, height = (768, 768)

                margin = int((bottom - top) * 0.3)

                # Ensure crop dimensions are within image bounds
                x_min = max(0, x_min)
                x_max = min(width, x_max)
                top = max(0, top - margin)
                bottom = min(height, bottom + margin)

                crop_dims = (x_min, top, x_max, bottom)

                # Both images have the same crop
                mask = mask.crop(crop_dims)
                mask = mask.resize((512, 512))
                masks.append(np.array(mask))

            # Show the two masks side by side
            if plot_flag:
                plt.close("all")
                fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
                ax1.imshow(masks[0])
                ax2.imshow(masks[1])
                ax3.imshow(np.array(masks[0]) - np.array(masks[1]))
                ax3.set_title("Difference Mask")

                for ax in (ax1, ax2, ax3):
                    ax.axis("off")

                plt.tight_layout()
                plt.savefig(
                    f"./figures/figure3_duke_{mat_file.stem}_slice_{slice}.png",
                    dpi=1200,
                )

                plot_flag = False

            # Get dice scores for each class
            class_nums = np.unique(masks[0])
            f1_scores = []
            for class_num in class_nums:
                # Get binary masks for the class
                mask1_binary = masks[0] == class_num
                mask2_binary = masks[1] == class_num

                f1_scores.append(
                    f1_score(
                        mask1_binary.flatten(), mask2_binary.flatten(), average="binary"
                    )
                )

            # Dice is the same as f1
            dice_scores.append(f1_scores)

    # Dice_scores will be C x S where C is the number of classes and S is the number of slices
    dice_scores = np.array(dice_scores)

    # Calculate the mean dice score for each class
    mean_dice_scores = np.mean(dice_scores, axis=0)

    # Print the mean dice scores for each class
    for idx, score in enumerate(mean_dice_scores):
        print(f"Class {idx + 1} Mean Dice Score: {score:.4f}")

    # Calculate the average dice score across all classes
    dice_scores = np.mean(dice_scores)

    # Print the average dice score
    print(f"Average Interrater Dice Score: {np.mean(dice_scores):.4f}")


def figure_4():
    """Plot aleatoric and epistemic uncertainty for a sample image"""
    images = list(Path("./preprocessed_data/images/").glob("*.png"))
    for image in images[:10]:
        # Load PNG Mask
        mask = image.parent.parent / "masks" / image.name
        output = Path(f"./output/v1/predictions/output_{image.stem}.npy")

        # Load image and mask
        img = Image.open(image)
        mask = Image.open(mask)

        # Output is BCHW
        output = np.load(output)

        epi, ale = split_errors(output)

        plt.close("all")
        fig, (ax1, ax2, ax3, ax4, ax5) = plt.subplots(1, 5, figsize=(20, 5))

        ax1.imshow(img, cmap="gray")
        ax1.set_title("Input Image")
        ax2.imshow(mask)
        ax2.set_title("Ground Truth Mask")
        ax3.imshow(output.mean(axis=0).argmax(axis=0))
        ax3.set_title("Predicted Mask")
        ax4.imshow(epi.sum(axis=0))
        ax4.set_title("Epistemic Uncertainty")
        ax5.imshow(ale.sum(axis=0))
        ax5.set_title("Aleatoric Uncertainty")

        (image.parent / "figures").mkdir(parents=True, exist_ok=True)
        plt.savefig(image.parent / "figures" / f"figure_{image.stem}.png", dpi=1200)


def prep_figure_4_and_5():
    """Plot uncertainties for each sample for each model"""
    output_path = Path("./output/16_04_25 12:59_kl_lambda_1")
    image_paths = list(Path("./preprocessed_data/images/").glob("*.png"))

    # Load the last version of the model.
    # Important inits if not already
    torch.cuda.empty_cache()
    model_path = output_path / "models" / "model_9.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.load(model_path, weights_only=False).to(device)

    dataset = OCT_MS_Dataset(images=image_paths, masks=None, img_size=512)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1)

    rnfl_thicknesses = defaultdict(dict)
    rnfl_thicknesses_uncertainties = defaultdict(dict)
    total_uncertainties = defaultdict(dict)

    epi_rnfl_thicknesses_uncertainties = defaultdict(dict)
    epi_total_uncertainties = defaultdict(dict)

    for batch in track(dataloader, total=len(dataloader)):
        # output: BWH
        output, img_path = predict_batch(batch, 16, 4, model)

        # In the form CWH
        epi, ale = split_errors(output)

        # Identifier 1: Patient (eg ms01)
        id_1 = img_path[:4]
        id_2 = img_path.split("_")[-1]

        # Point estimates for means: CWH - convert from logsoftmax to softmax
        mean = np.exp(output).mean(axis=0)
        rnfl = np.where(mean.argmax(axis=0) == 1, 1, 0).astype(float)

        # Need to resize to 1024 x 128
        rnfl = np.array(Image.fromarray(rnfl).resize((1024, 128))).astype(int)

        new_epi = []
        new_ale = []
        for layer in epi:
            new_epi.append(np.array(Image.fromarray(layer).resize((1024, 128))))

        for layer in ale:
            new_ale.append(np.array(Image.fromarray(layer).resize((1024, 128))))

        epi = np.stack(new_epi)
        ale = np.stack(new_ale)

        rnfl_thicknesses_uncertainties[id_1][id_2] = float((epi + ale)[1].sum())
        total_uncertainties[id_1][id_2] = float((epi + ale).sum())

        epi_rnfl_thicknesses_uncertainties[id_1][id_2] = float((epi)[1].sum())
        epi_total_uncertainties[id_1][id_2] = float((epi).sum())

        rnfl_thicknesses[id_1][id_2] = float(rnfl.sum())

        # fig = make_figure_4(
        #     batch[0][0][0], mean.argmax(axis=0), epi.sum(axis=0), ale.sum(axis=0)
        # )
        #
        # out_folder = output_path / "figures" / "uncertainty"
        # if not out_folder.exists():
        #     out_folder.mkdir(parents=True)
        #
        # fig.savefig(
        #     output_path / "figures" / "uncertainty" / f"{img_path}_Uncertainty.png"
        # )

    out_folder = output_path / "metrics"

    if not out_folder.exists():
        out_folder.mkdir(parents=True, exist_ok=True)

    with open(out_folder / "rnfl_thicknesses.json", "w") as f:
        json.dump(rnfl_thicknesses, f)

    with open(out_folder / "rnfl_thicknesses_uncertainties.json", "w") as f:
        json.dump(rnfl_thicknesses_uncertainties, f)

    with open(out_folder / "epi_rnfl_thicknesses_uncertainties.json", "w") as f:
        json.dump(epi_rnfl_thicknesses_uncertainties, f)

    with open(out_folder / "epi_total_uncertainties.json", "w") as f:
        json.dump(epi_total_uncertainties, f)

    with open(out_folder / "total_uncertainties.json", "w") as f:
        json.dump(total_uncertainties, f)


def make_figure_4(img: np.ndarray, pred: np.ndarray, epi: np.ndarray, ale: np.ndarray):
    plt.close("all")
    fig, ax = plt.subplots(1, 4, figsize=(20, 5))

    ax[0].imshow(img, cmap="grey")
    ax[1].imshow(pred)
    im1 = ax[2].imshow(epi)
    im2 = ax[3].imshow(ale)

    ax[0].set_title("Raw Image")
    ax[1].set_title("Predicted Masks")
    ax[2].set_title("Epistemic Uncertainty")
    ax[3].set_title("Aleatoric Uncertainty")

    plt.colorbar(im1, ax=ax[2], fraction=0.045)
    plt.colorbar(im2, ax=ax[3], fraction=0.045)

    for axes in ax:
        axes.axis("off")

    plt.tight_layout()

    return fig


def uncertainty_figures(epi: bool = False):
    metric_folder = Path("./output/16_04_25 12:59_kl_lambda_1/metrics/oldish")
    if epi:
        total_uncerts = metric_folder / "epi_total_uncertainties.json"
    else:
        total_uncerts = metric_folder / "total_uncertainties.json"

    with open(total_uncerts) as f:
        data = json.load(f)

        for filename, values in data.items():
            for slice_no, value in values.items():
                if value > 3000:
                    print(f"{filename}: {slice_no}: {value}")

    data_df = pd.DataFrame(data)
    data_df.index = pd.to_numeric(data_df.index)
    data_df = data_df.sort_index()
    data_df = data_df.reindex(sorted(data_df.columns), axis=1)

    _, ax = plt.subplots()

    ax.boxplot(data_df.to_numpy().T)

    ax.set_xlabel("Slice Number")
    ax.set_ylabel("Total uncertainty")

    ax.set_xticklabels(labels=[str(i) for i in range(1, 50)], rotation=90)

    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()

    outname = "epi_by_slice.png" if epi else "uncertainty_by_slice.png"
    plt.savefig(outname)


def total_rnfl_thickness_by_patient():
    output_path = Path("output/25_04_25 09:37_kl_lambda_1/metrics")
    rnfl_thicknesses = output_path / "rnfl_thicknesses.json"
    rnfl_thicknesses_uncertainties = output_path / "rnfl_thicknesses_uncertainties.json"

    with open(rnfl_thicknesses) as f:
        rnfl_thicknesses = json.load(f)

    with open(rnfl_thicknesses_uncertainties) as f:
        rnfl_thicknesses_uncertainties = json.load(f)

    rnfl_thicknesses_uncertainties = sorted(
        {a: sum(b.values()) for a, b in rnfl_thicknesses_uncertainties.items()}.items()
    )

    rnfl_thicknesses = sorted(
        {a: sum(b.values()) for a, b in rnfl_thicknesses.items()}.items()
    )

    fig, ax = plt.subplots(figsize=(20, 10))
    hc_x = np.arange(14)
    ms_x = np.arange(21) + 20

    x = np.concatenate([hc_x, ms_x])

    # Convert to mm3
    real_constant = (5.8 * 3.9 * 123.6) / 1e9

    ax.bar(
        x=x,
        height=np.array([a[1] for a in rnfl_thicknesses]) * real_constant,
        yerr=np.array([a[1] for a in rnfl_thicknesses_uncertainties]) * real_constant,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(list(a[0] for a in rnfl_thicknesses_uncertainties), rotation=90)

    ax.set_xlabel("Patient")
    ax.set_ylabel("RNFL Volume (mm^3)")
    ax.spines[["right", "top"]].set_visible(False)
    plt.savefig("thickness_by_patient.png")


def rnfl_thickness_by_slice():
    output_path = Path("output/25_04_25 09:37_kl_lambda_1/metrics")
    rnfl_thicknesses = output_path / "rnfl_thicknesses.json"
    rnfl_thicknesses_uncertainties = output_path / "rnfl_thicknesses_uncertainties.json"

    with open(rnfl_thicknesses) as f:
        rnfl_thicknesses = json.load(f)

    with open(rnfl_thicknesses_uncertainties) as f:
        rnfl_thicknesses_uncertainties = json.load(f)

    rnfl_thicknesses_uncertainties = sorted(
        {
            a: sorted([(int(a), c) for a, c in b.items()])
            for a, b in rnfl_thicknesses_uncertainties.items()
        }.items()
    )

    rnfl_thicknesses = sorted(
        {
            a: sorted((int(a), c) for a, c in b.items())
            for a, b in rnfl_thicknesses.items()
        }.items()
    )

    fig, ax = plt.subplots(figsize=(10, 10))

    real_constant = (5.8 * 3.9) / 1e6
    for idx, thickness in enumerate(rnfl_thicknesses):
        cohort = "red" if "ms" in thickness[0] else "blue"

        uncertainty = rnfl_thicknesses_uncertainties[idx]

        y = np.array([a[1] for a in thickness[1]]) * real_constant
        y_err = np.array([a[1] for a in uncertainty[1]]) * real_constant
        ci = 1.96 * y_err / 8

        ax.plot(range(len(y)), y, color=cohort, alpha=0.3)
        ax.fill_between(range(len(y)), (y - ci), (y + ci), color=cohort, alpha=0.2)

    ax.set_xlabel("Slice Number")
    ax.set_ylabel("RNFL Thickness (mm^2)")
    ax.spines[["right", "top"]].set_visible(False)
    plt.savefig("per_slice_rnfl.png")


if __name__ == "__main__":
    # figure_1()
    figure_3()
