from datetime import datetime
from pathlib import Path
from rich.progress import track
from collections import defaultdict
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from bayescnn import ELBO, BayesUNet
from rich.progress import track
from sklearn.metrics import f1_score
from torch.optim import Adam
from torch.utils.data import DataLoader
from torch.utils.tensorboard.writer import SummaryWriter

from oct_ms.utils import OCT_MS_Dataset, TrainingConfig, AblationSource, MaskSource
from oct_ms.topological_correction import per_pixel_correction, mask_interpolation

from oct_ms.figures import split_errors

torch.cuda.empty_cache()


class TrainingManager:
    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        self.config.output_path.mkdir(parents=True, exist_ok=True)

        self.bayes = self.config.ablation_source in [
            AblationSource.onlyBayes,
            AblationSource.withTopology,
        ]

        self.topology = self.config.ablation_source == AblationSource.withTopology

        self.model = BayesUNet(1, self.config.num_classes, bypass=(not self.bayes)).to(
            self.config.device
        )

        self.critereon = ELBO()

        self.optimiser = Adam(self.model.parameters(), lr=self.config.learning_rate)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimiser,
            mode="min",
            factor=0.5,
            patience=5,
        )

        self.train_dataloader, self.test_dataloader = self.prepare_data()
        self.writer = SummaryWriter()
        self.date_started = datetime.now().strftime("%d_%m_%y %H:%M")

    def prepare_data(self) -> tuple[DataLoader, DataLoader]:

        if self.config.mask_source == MaskSource.alllayers:
            # If we have multiple directories for each layer, we need to
            # For all layers, we need to load all images and masks
            tip_list = [sorted(i.glob("*.png")) for i in self.config.tip]  # type: ignore
            tmp_list = [sorted(i.glob("*.png")) for i in self.config.tmp]  # type: ignore
            vip_list = [sorted(i.glob("*.png")) for i in self.config.vip]  # type: ignore
            vmp_list = [sorted(i.glob("*.png")) for i in self.config.vmp]  # type: ignore
        else:
            tip_list = sorted(self.config.tip.glob("*.png"))  # type: ignore
            tmp_list = sorted(self.config.tmp.glob("*.png"))  # type: ignore
            vip_list = sorted(self.config.vip.glob("*.png"))  # type: ignore
            vmp_list = sorted(self.config.vmp.glob("*.png"))  # type: ignore

        training_dataset = OCT_MS_Dataset(
            images=tip_list,
            masks=tmp_list,
            img_size=self.config.img_size,
        )

        testing_dataset = OCT_MS_Dataset(
            images=vip_list,
            masks=vmp_list,
            img_size=self.config.img_size,
        )

        return (
            DataLoader(
                training_dataset, batch_size=self.config.batch_size, shuffle=True
            ),
            DataLoader(testing_dataset, batch_size=1),
        )

    def train(self):
        for idx in track(range(self.config.num_epochs)):
            self.train_epoch(idx)
            print(f"Training Epoch {idx} complete")

            f1 = self.validate(idx)
            self.scheduler.step(f1)

            # Save model
            output_folder = self.config.output_path / "models"
            output_folder.mkdir(parents=True, exist_ok=True)
            model_path = output_folder / f"model.pth"
            torch.save(self.model, model_path)
            self.latest_model_path = model_path

    def train_epoch(self, epoch_num: int):
        self.model.train()
        for idx, batch in enumerate(self.train_dataloader):
            self.train_batch(batch, idx, epoch_num)

    def train_batch(self, batch: torch.Tensor, batch_idx: int, epoch_num: int):
        self.optimiser.zero_grad()

        _, mask, output, _ = self.predict_batch(batch)

        loss = self.critereon(self.model, output, mask, self.config.kl_weight)

        self.writer.add_scalar(
            "Training Loss", loss, batch_idx + (epoch_num * len(self.train_dataloader))
        )

        # Backprop
        loss.backward()
        self.optimiser.step()

    def validate(self, epoch_num: int):
        self.model.eval()

        f1_scores = []
        for batch in self.test_dataloader:
            image, mask, output, _ = self.predict_batch(batch)

            loss = self.critereon(self.model, output, mask, self.config.kl_weight)

            output = output.cpu().detach().numpy().argmax(axis=1)
            mask = mask.cpu().detach().numpy()

            f1 = f1_score(
                output.flatten(),
                mask.flatten(),
                average="macro",
            )

            f1_scores.append(f1)

            self.writer.add_scalar("Validation Loss", loss, epoch_num)
            self.writer.add_scalar("Validation Overall F1", f1, epoch_num)

        print("F1 score for epoch", epoch_num, ":", np.mean(f1_scores))

        return np.mean(f1_scores)

    def test(self, test_model_path: str | Path = "latest"):
        if test_model_path == "latest":
            test_model_path = Path(self.config.output_path) / "models" / "model.pth"
        else:
            test_model_path = Path(test_model_path)

        self.model = torch.load(test_model_path, weights_only=False)

        if self.topology:
            f1_scores = defaultdict(list)
        else:
            f1_scores = [[] for _ in range(self.config.num_classes)]

        # Track mean epistemic uncertainties for interpolation in stage 2
        mean_epi_uncertainties = defaultdict(dict)
        mean_probabilities = defaultdict(dict)

        uncertainties_and_scores = []

        total = len(self.test_dataloader)
        for idx, batch in track(enumerate(self.test_dataloader), total=total):
            masks = []
            outputs = []
            for _ in range(16):
                image, mask, output, image_path = self.predict_batch(batch, repeat=4)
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

            if self.topology:
                if self.config.mask_source == MaskSource.MS:
                    patient_id = image_path[:4]
                else:
                    patient_id = image_path[:10]

                mean_epi_uncertainties[patient_id][image_path] = float(epi.mean())
                mean_probabilities[patient_id][image_path] = output

                # Stage 1 topological correction
                output = per_pixel_correction(output, epi)

            output = np.argmax(output, axis=0)

            self.plot_predictions(
                image,
                mask,
                output,
                epi,
                ale,
                image_path=image_path,
            )

            # Get F1 scores for each layer
            for i in range(self.config.num_classes):
                binary_mask = mask == i
                binary_output = output == i

                f1 = f1_score(binary_output.flatten(), binary_mask.flatten())

                if self.topology:
                    f1_scores[str(image_path)].append(f1)  # type: ignore
                else:
                    f1_scores[i].append(f1)

        # Save mean_epi_uncertainties to file
        with open(self.config.output_path / "mean_epi_uncertainties.json", "w") as f:
            json.dump(mean_epi_uncertainties, f)

        with open(self.config.output_path / "mean_f1_epi_ale.json", "w") as f:
            json.dump(uncertainties_and_scores, f)

        if self.topology:
            for patient_id in mean_epi_uncertainties.keys():

                patient_uncertainties = mean_epi_uncertainties[patient_id]
                patient_probabilities = mean_probabilities[patient_id]
                mean = np.mean(list(patient_uncertainties.values()))
                std = np.std(list(patient_uncertainties.values()))

                for idx, (image_path, epi) in enumerate(patient_uncertainties.items()):
                    if abs(epi - mean) > 5 * std:
                        # If the uncertainty is more than 4 standard deviations away from the mean, correct it
                        print(f"Correcting {image_path} with uncertainty {epi:.4f}")
                        if idx not in [0, len(mean_epi_uncertainties) - 1]:
                            # Middle image
                            path_before = list(patient_uncertainties.keys())[idx - 1]
                            path_after = list(patient_uncertainties.keys())[idx + 1]

                            output_before = patient_probabilities[path_before]
                            output_after = patient_probabilities[path_after]

                            new_mask_probs = mask_interpolation(
                                output_before, output_after
                            )
                            new_output = new_mask_probs.argmax(axis=0)
                        elif idx == 0:
                            path_after = list(patient_uncertainties.keys())[idx + 1]
                            # First image, use the next image to get probabilities
                            output_after = patient_probabilities[path_after]
                            new_mask_probs = output_after
                            new_output = new_mask_probs.argmax(axis=0)
                        else:
                            path_before = list(patient_uncertainties.keys())[idx - 1]
                            # Last image, use the previous image to get probabilities
                            output_before = patient_probabilities[path_before]
                            new_mask_probs = output_before
                            new_output = new_mask_probs.argmax(axis=0)

                        if self.config.mask_source == MaskSource.alllayers:
                            image_parent = self.config.vip[0]
                            true_mask_path = (
                                self.config.input_datapath
                                / "masks"
                                / image_parent.stem
                                / f"{image_path}.png"
                            )
                        else:
                            image_parent = self.config.vip
                            true_mask_path = self.config.vmp / f"{image_path}.png"

                        image = Image.open(image_parent / f"{image_path}.png")
                        mask = np.array(Image.open(true_mask_path))

                        plt.close("all")
                        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
                        ax[0].imshow(image, cmap="gray")
                        ax[0].set_title("Input Image")
                        ax[1].imshow(mask)
                        ax[1].set_title("Ground Truth Mask")
                        ax[2].imshow(new_output)
                        ax[2].set_title("Predicted Mask after Topological Correction")
                        plt.tight_layout()
                        plt.savefig(
                            self.config.output_path
                            / "images"
                            / f"{image_path}_corrected.png"
                        )

                        new_f1_scores = []
                        for i in range(self.config.num_classes):
                            binary_mask = mask == i
                            binary_output = new_output == i

                            f1 = f1_score(
                                binary_output.flatten(), binary_mask.flatten()
                            )
                            new_f1_scores.append(f1)

                        f1_scores[str(image_path)] = new_f1_scores

        if self.topology:
            # Convert f1_scores to a numpy array
            f1_scores = np.array([f1_scores[key] for key in sorted(f1_scores.keys())]).T
        else:
            f1_scores = np.array(f1_scores)
        # f1_scores_agg = np.array(f1_scores_agg)

        # Mean across all batches
        f1_means = np.mean(f1_scores, axis=1)
        f1_std = np.std(f1_scores, axis=1)
        f1_n = f1_scores.shape[1]

        # f1_means_agg = np.mean(f1_scores_agg, axis=1)
        # f1_std_agg = np.std(f1_scores_agg, axis=1)

        for i in range(self.config.num_classes):
            print(
                f"F1 Score for Class {i}: {f1_means[i]:.4f} +- {f1_std[i]:.4f} ({f1_n})"
            )

        print("Mean total F1 Score: ", np.mean(f1_scores))

        # Turn into a pandas dataframe
        metrics = pd.DataFrame(
            {
                "labels": range(self.config.num_classes),
                "f1_means": f1_means,
                "f1_std": f1_std,
            }
        )

        # Add means of each column to the bottom of the dataframe
        metrics.loc["mean"] = [
            "mean",
            np.mean(f1_means),
            np.mean(f1_std),
        ]

        (self.config.output_path / "test").mkdir(parents=True, exist_ok=True)
        metrics.to_csv(self.config.output_path / "test" / "metric.csv", index=False)

    @staticmethod
    def aggregate_mask(pixel_value: int):
        if pixel_value == 0:
            return 0
        elif pixel_value == 1:
            return 1
        if pixel_value == 3 or pixel_value == 2:
            return 2
        elif pixel_value == 5 or pixel_value == 4:
            return 3
        elif pixel_value == 6 or pixel_value == 7 or pixel_value == 8:
            return 4
        else:
            return 5

    def predict_batch(
        self, batch: torch.Tensor, repeat: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        image, mask, image_path = batch

        image = image.to(self.config.device)
        mask = mask.to(self.config.device).squeeze(1)

        if repeat > 1:
            image = image.repeat_interleave(repeat, dim=0)
            mask = mask.repeat_interleave(repeat, dim=0)
            output = self.model(image)
        else:
            output = self.model(image)

        return image, mask, output, str(image_path)

    def plot_predictions(self, image, mask, output, epi, ale, image_path: str):
        # Plot image, mask and output
        plt.close("all")
        fig, ((ax1, ax2, ax3), (ax4, ax5, _)) = plt.subplots(2, 3, figsize=(15, 10))
        ax1.imshow(image[0].cpu(), cmap="gray")
        ax1.set_title("Input Image")
        ax2.imshow(mask)
        ax2.set_title("Ground Truth Mask")
        ax3.imshow(output)
        ax3.set_title("Predicted Mask")

        cax = ax4.imshow(epi.sum(axis=0))
        ax4.set_title("Total Epistemic Uncertainty")
        fig.colorbar(cax, ax=ax4)

        cax = ax5.imshow(ale.sum(axis=0))
        ax5.set_title("Total Aleatoric Uncertainty")
        fig.colorbar(cax, ax=ax5)

        plt.tight_layout()

        save_path = self.config.output_path / "images"
        save_path.mkdir(parents=True, exist_ok=True)
        plt.savefig(self.config.output_path / "images" / f"{image_path}.png")
