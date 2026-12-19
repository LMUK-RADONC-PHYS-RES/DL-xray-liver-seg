"""Custom nnU-Net predictor.

The article: "During inference, a custom nnU-Net class was used, disabling test-time
augmentations and skipping the post-processing to optimize inference time."

Adapted from nnU-Net v2.4.1 (Isensee et al., Apache-2.0), nnunetv2/inference/predict_from_raw_data.py
and export_prediction.py; modified as listed below. See THIRD_PARTY_NOTICES.md.

`CustomnnUNetPredictor` subclasses the stock `nnunetv2==2.4.1` `nnUNetPredictor` and differs
from stock nnU-Net in four ways:

1. The weights are loaded into the network and moved to the device once, at initialisation,
   not on every prediction.
2. Prediction runs from an in-memory preprocessed array with a single network (fold `all`):
   no fold averaging, no file export, no worker processes.
3. Test-time augmentation (mirroring) is off, and no post-processing is applied. The sliding
   window uses tile step 0.5 with Gaussian weighting, everything on the GPU.
4. The foreground mask is `probabilities[1] > 0.5` instead of the argmax over the classes.
"""
import numpy as np
import torch
from acvl_utils.cropping_and_padding.bounding_boxes import bounding_box_to_slice
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.sliding_window_prediction import compute_gaussian
from nnunetv2.utilities.helpers import empty_cache
from torch._dynamo import OptimizedModule


def custom_convert_predicted_logits_to_segmentation_with_correct_shape(
        predicted_logits, plans_manager, configuration_manager, label_manager, properties_dict,
        segmentation_reverted_cropping, slicer, current_spacing):
    """Logits of the network input -> binary mask in the original image geometry."""
    # resample to original shape
    predicted_logits = configuration_manager.resampling_fn_probabilities(
        predicted_logits, properties_dict['shape_after_cropping_and_before_resampling'],
        current_spacing, properties_dict['spacing'])
    predicted_probabilities = label_manager.apply_inference_nonlin(predicted_logits)
    segmentation = predicted_probabilities[1] > 0.5
    # put segmentation in bbox (revert cropping)
    segmentation_reverted_cropping[slicer] = segmentation
    # revert transpose
    return segmentation_reverted_cropping.transpose(plans_manager.transpose_backward)


class CustomnnUNetPredictor(nnUNetPredictor):
    def __init__(self, device='cuda'):
        super().__init__(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                         perform_everything_on_device=True, device=torch.device(device),
                         verbose=False, verbose_preprocessing=False, allow_tqdm=False)

    def initialize_from_trained_model_folder(self, model_training_output_dir, use_folds=('all',),
                                             checkpoint_name='checkpoint_final.pth'):
        super().initialize_from_trained_model_folder(model_training_output_dir, use_folds, checkpoint_name)
        assert len(self.list_of_parameters) == 1, "the custom predictor uses a single parameter set (fold all)"
        # load the weights once and keep the network on the device
        if not isinstance(self.network, OptimizedModule):
            self.network.load_state_dict(self.list_of_parameters[0])
        else:
            self.network._orig_mod.load_state_dict(self.list_of_parameters[0])
        self.network.to(self.device).eval()

    def custom_predict_logits_from_preprocessed_data(self, data):
        """Logits of a preprocessed array, from the network loaded at initialisation."""
        return self.predict_sliding_window_return_logits(data)

    def custom_predict_from_data_iterator(self, data_iterator):
        """Mask of the first preprocessed case of `data_iterator` (a list), in its original geometry."""
        preprocessed = data_iterator[0]
        properties = preprocessed['data_properties']
        prediction = self.custom_predict_logits_from_preprocessed_data(preprocessed['data']).cpu()
        segmentation_reverted_cropping = np.zeros(
            properties['shape_before_cropping'],
            dtype=np.uint8 if len(self.label_manager.foreground_labels) < 255 else np.uint16)
        slicer = bounding_box_to_slice(properties['bbox_used_for_cropping'])
        current_spacing = self.configuration_manager.spacing if \
            len(self.configuration_manager.spacing) == \
            len(properties['shape_after_cropping_and_before_resampling']) else \
            [properties['spacing'][0], *self.configuration_manager.spacing]
        ret = custom_convert_predicted_logits_to_segmentation_with_correct_shape(
            prediction, self.plans_manager, self.configuration_manager, self.label_manager,
            properties, segmentation_reverted_cropping, slicer, current_spacing)
        compute_gaussian.cache_clear()
        empty_cache(self.device)
        return ret
