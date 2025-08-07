from oct_ms.utils import AblationSource, MaskSource, TrainingConfig, OCT_MS_Dataset
from sklearn.metrics import f1_score
import numpy as np
from torch.utils.data import DataLoader
from pathlib import Path
from oct_ms.figures import split_errors

import torch
import torch.nn as nn


def cross_validate(config: TrainingConfig) -> None:
    model_path = config.output_path / "models" / "model.pth"

    model = torch.load(model_path, map_location=config.device, weights_only=False)

    for validation_mask_source in [
        MaskSource.MS,
        MaskSource.manualLayers1,
        MaskSource.manualLayers2,
        MaskSource.alllayers,
    ]:
        data_loader = prepare_dataloader(config, validation_mask_source)
        epis = {}
        f1_scores = {}

        for batch in data_loader:
            masks = []
            outputs = []
            for _ in range(16):
                image, mask, output, image_path = predict_batch(
                    model=model, config=config, batch=batch, repeat=4
                )
                mask = mask.cpu().detach().numpy()
                output = output.cpu().detach().numpy()

                masks.append(mask)
                outputs.append(output)

            image_path = image_path.strip("'\"(),")  # type: ignore
            # Combine masks and outputs
            mask = np.concatenate(masks, axis=0)[0]
            output = np.concatenate(outputs, axis=0)

            image = image[0]  # type: ignore

            epi, ale = split_errors(output)

            output = output.mean(axis=0)

            epis[image_path] = epi.mean(axis=0)
            output = output.argmax(axis=0)
            f1_scores[image_path] = calculate_f1_score(output, mask)

        # Save the results
        output_path = config.output_path / "results" / validation_mask_source.value
        output_path.mkdir(parents=True, exist_ok=True)

        mean_epi = np.sum(np.mean(list(epis.values()), axis=0))
        mean_f1_score = np.mean(list(f1_scores.values()))

        with open(output_path / "mean_epi.txt", "w") as f:
            f.write(f"Mean EPI: {mean_epi}\n")
            f.write(f"Mean F1 Score: {mean_f1_score}\n")


def calculate_f1_score(output: np.ndarray, mask: np.ndarray) -> float:
    return f1_score(
        y_true=mask.flatten(), y_pred=output.flatten(), average="macro", zero_division=0
    )


def prepare_dataloader(
    config: TrainingConfig, validation_mask_source: MaskSource
) -> DataLoader:
    dataset = "ms" if validation_mask_source == MaskSource.MS else "duke"
    base_path = Path("./data/preprocessed_data") / dataset

    if validation_mask_source == MaskSource.alllayers:
        vip_list = [
            base_path / "validation" / "images" / i
            for i in [
                "automaticLayersNormal",
                "manualLayers1",
                "manualLayers2",
            ]
        ]

        vmp_list = [
            base_path / "validation" / "masks" / i
            for i in [
                "automaticLayersNormal",
                "manualLayers1",
                "manualLayers2",
            ]
        ]

        vip_list = [sorted(i.glob("*.png")) for i in vip_list]  # type: ignore
        vmp_list = [sorted(i.glob("*.png")) for i in vmp_list]  # type: ignore

    elif validation_mask_source == MaskSource.MS:
        vip_list = base_path / "validation" / "images"

        vmp_list = base_path / "validation" / "masks"

        vip_list = sorted(vip_list.glob("*.png"))
        vmp_list = sorted(vmp_list.glob("*.png"))

    else:
        vip_list = base_path / "validation" / "images" / validation_mask_source.value

        vmp_list = base_path / "validation" / "masks" / validation_mask_source.value

        vip_list = sorted(vip_list.glob("*.png"))
        vmp_list = sorted(vmp_list.glob("*.png"))

    testing_dataset = OCT_MS_Dataset(
        images=vip_list,
        masks=vmp_list,
        img_size=config.img_size,
    )

    return DataLoader(
        testing_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
    )


def predict_batch(
    model: nn.Module, config: TrainingConfig, batch: torch.Tensor, repeat: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    image, mask, image_path = batch

    image = image.to(config.device)
    mask = mask.to(config.device).squeeze(1)

    if repeat > 1:
        image = image.repeat_interleave(repeat, dim=0)
        mask = mask.repeat_interleave(repeat, dim=0)
        output = model(image)
    else:
        output = model(image)

    return image, mask, output, str(image_path)


if __name__ == "__main__":
    for ablation_source in [
        # AblationSource.base,
        # AblationSource.onlyBayes,
        AblationSource.withTopology,
    ]:
        for mask_source in [
            MaskSource.MS,
            MaskSource.automaticLayersNormal,
            MaskSource.manualLayers1,
            MaskSource.manualLayers2,
            MaskSource.alllayers,
        ]:
            # Load the model
            print(
                f"Running experiment with mask source: {mask_source}, ablation source: {ablation_source}"
            )
            config = TrainingConfig(
                mask_source=mask_source, ablation_source=ablation_source
            )
            cross_validate(config)
