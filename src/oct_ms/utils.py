from enum import Enum
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision.io import read_image
from torchvision.transforms import v2


class OCT_MS_Dataset(Dataset):
    def __init__(
        self,
        images: list[Path] | list[list[Path]],
        masks: list[Path] | list[list[Path]] | None,
        img_size: int,
    ) -> None:
        super().__init__()
        self.images = images
        self.masks = masks
        self.img_size = img_size

    def __len__(self):
        if isinstance(self.images[0], list):
            return len(list(self.images[0]))
        else:
            return len(list(self.images))

    def __getitem__(self, index: int):
        if isinstance(self.images[0], list):
            random_index = np.random.randint(0, len(self.images))
            image_path = self.images[random_index][index]

            if self.masks is not None:
                mask_path = self.masks[random_index][index]

        else:
            image_path = self.images[index]
            if self.masks is not None:
                mask_path = self.masks[index]

        image = read_image(str(image_path))
        image = self.transform(image)

        if self.masks is not None:
            mask = read_image(str(mask_path))
            mask = self.transform_mask(mask)

            return image, mask, str(image_path.stem)

        else:
            return image, str(image_path.stem)

    def transform(self, image: torch.Tensor) -> torch.Tensor:
        return v2.Compose(
            [
                v2.Resize(size=(self.img_size, self.img_size)),
                v2.ToDtype(torch.float32),
                v2.Normalize([0.5], [0.5]),
            ]
        )(image)

    def transform_mask(self, mask: torch.Tensor) -> torch.Tensor:
        return v2.Compose(
            [
                v2.Resize(size=(self.img_size, self.img_size)),
                v2.ToDtype(torch.long),
            ]
        )(mask)


class MaskSource(Enum):
    MS = "ms"
    automaticLayersNormal = "automaticLayersNormal"
    manualLayers1 = "manualLayers1"
    manualLayers2 = "manualLayers2"
    alllayers = "alllayers"


class AblationSource(Enum):
    base = "base"
    onlyBayes = "onlyBayes"
    withTopology = "withTopology"


class TrainingConfig:
    def __init__(
        self,
        mask_source: MaskSource = MaskSource.MS,
        ablation_source: AblationSource = AblationSource.base,
    ) -> None:
        self.mask_source: MaskSource = mask_source
        self.ablation_source: AblationSource = ablation_source

        self.batch_size = 4
        self.kl_weight = 1
        self.num_epochs = 50
        self.learning_rate = 1e-4

        self.img_size: int = 512
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"

        self.dataset = "MS" if mask_source == MaskSource.MS else "Duke"
        self.input_datapath = Path("./data/preprocessed_data") / self.dataset.lower()

        # TTS Paths
        if mask_source == MaskSource.MS:
            self.tip = self.input_datapath / "training" / "images"
            self.tmp = self.input_datapath / "training" / "masks"
            self.vip = self.input_datapath / "validation" / "images"
            self.vmp = self.input_datapath / "validation" / "masks"
        elif mask_source == MaskSource.alllayers:
            self.tip = [
                self.input_datapath / "training" / "images" / i
                for i in [
                    # "automaticLayersNormal",
                    "manualLayers1",
                    "manualLayers2",
                ]
            ]

            self.tmp = [
                self.input_datapath / "training" / "masks" / i
                for i in [
                    # "automaticLayersNormal",
                    "manualLayers1",
                    "manualLayers2",
                ]
            ]

            self.vip = [
                self.input_datapath / "validation" / "images" / i
                for i in [
                    # "automaticLayersNormal",
                    "manualLayers1",
                    "manualLayers2",
                ]
            ]
            self.vmp = [
                self.input_datapath / "validation" / "masks" / i
                for i in [
                    # "automaticLayersNormal",
                    "manualLayers1",
                    "manualLayers2",
                ]
            ]

        else:
            self.tip = self.input_datapath / "training" / "images" / mask_source.value
            self.tmp = self.input_datapath / "training" / "masks" / mask_source.value
            self.vip = self.input_datapath / "validation" / "images" / mask_source.value
            self.vmp = self.input_datapath / "validation" / "masks" / mask_source.value

        if self.mask_source == MaskSource.MS:
            # MS dataset has 10 classes (9 layers + background)
            self.num_classes = 10
        else:
            # Duke dataset has 9 classes (8 layers + background)
            self.num_classes = 9

        self.output_path: Path = (
            Path("./output")
            / f"{self.dataset}_{self.mask_source.value}_{self.ablation_source.value}"
        )
