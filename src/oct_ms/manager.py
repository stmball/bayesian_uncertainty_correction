from oct_ms.utils import TrainingConfig, MaskSource, AblationSource
from oct_ms.train import TrainingManager
from itertools import product

if __name__ == "__main__":
    # Run all the experiments
    mask_sources = [
        # MaskSource.manualLayers1,
        MaskSource.manualLayers2,
        # MaskSource.alllayers,
        MaskSource.MS,
    ]

    ablation_sources = [
        AblationSource.onlyBayes,
        # AblationSource.base,
        # AblationSource.withTopology,
    ]

    # Create all combinations of mask and ablation sources
    combinations = list(product(mask_sources, ablation_sources))

    for mask_source, ablation_source in combinations:
        print(
            f"Running experiment with mask source: {mask_source}, ablation source: {ablation_source}"
        )

        # Initialize training configuration
        config = TrainingConfig(
            mask_source=mask_source, ablation_source=ablation_source
        )

        # if config.output_path.exists():
        #     print(f"Output path {config.output_path} already exists. Skipping...")
        #     continue

        # Create training manager and start training
        manager = TrainingManager(config)

        # Only train if the ablation source is base or onlyBayes
        # Training not needed for topology ablation sources
        if ablation_source in [
            AblationSource.base,
            AblationSource.onlyBayes,
        ]:
            print("Training with the current configuration...")
            # manager.train()
            manager.test()

        elif ablation_source == AblationSource.withTopology:
            model_path = (
                config.output_path.parent
                / f"{config.dataset}_{config.mask_source.value}_onlyBayes"
                / "models"
                / "model.pth"
            )
            manager.test(test_model_path=model_path)

        print(
            f"Completed experiment with mask source: {mask_source}, ablation source: {ablation_source}\n"
        )
