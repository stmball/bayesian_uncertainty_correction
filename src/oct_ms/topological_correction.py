import numpy as np
from scipy.ndimage import label
from scipy.ndimage import gaussian_filter
from scipy.special import softmax


def per_pixel_correction(
    mask_probabilities: np.ndarray, mask_epistemic_uncertainties: np.ndarray
) -> np.ndarray:

    output_copy = softmax(mask_probabilities.copy(), axis=0)
    output_classes = np.argmax(output_copy, axis=0)

    for class_idx in range(mask_probabilities.shape[0]):
        class_mask = output_classes == class_idx

        # Find Regions in the class mask
        class_mask = gaussian_filter(class_mask.astype(float), sigma=8) > 0
        labeled_mask, num_features = label(class_mask)

        # For each region, find the mean epistemic uncertainty
        region_means = []
        for region_idx in range(1, num_features + 1):
            region_mask = labeled_mask == region_idx
            region_epi = mask_epistemic_uncertainties[class_idx, region_mask]
            mean_epi = -np.log10(region_epi.mean()) * len(region_epi)
            region_means.append((region_idx, mean_epi))

        # Sort the regions by their uncertainty score
        region_means.sort(key=lambda x: x[1], reverse=True)

        top_region_idx = region_means[0][0]  # Get the region with the highest score
        top_region = labeled_mask == top_region_idx

        output_copy[class_idx] *= top_region

    return output_copy


def mask_interpolation(
    prev_mask_probabilities: np.ndarray, next_mask_probabilities: np.ndarray
) -> np.ndarray:
    # Interpolate mask values - for use when total epistemic uncertainty is high

    avg_mask_probabilities = (prev_mask_probabilities + next_mask_probabilities) / 2.0
    return avg_mask_probabilities
