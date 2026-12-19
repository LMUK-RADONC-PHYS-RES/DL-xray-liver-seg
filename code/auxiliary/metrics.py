"""Per-frame segmentation metrics (DSC, HD95, ECD = COMdiff, surface Dice at 3 mm, HD95 at the diaphragm)."""
from typing import Union

import numpy as np
import scipy
import scipy.ndimage
import torch
from monai.metrics import DiceMetric, HausdorffDistanceMetric, compute_surface_dice
from monai.metrics.metric import CumulativeIterationMetric
from monai.metrics.utils import do_metric_reduction
from monai.utils import MetricReduction

from diaphragmOnlyAnalysis import get_diaphragm_only_mask


class COMdifferenceMetric(CumulativeIterationMetric):
    """
    Euclidean distance between the centres of mass of the predicted and the target segmentation, in pixels.
    Coded in MONAI metric style.
    """

    def __init__(
        self,
        reduction: Union[MetricReduction, str] = MetricReduction.MEAN,
        get_not_nans: bool = False,
    ) -> None:
        super().__init__()
        self.reduction = reduction
        self.get_not_nans = get_not_nans

    def _compute_tensor(self, y_pred: torch.Tensor,  y: torch.Tensor):  # type: ignore
        """
        Args:
            y_pred: predicted segmentations with shape (b, c, ...)
            y: target segmentations with shape (b, c, ...)
        """

        outputs_com, targets_com = self.get_segmentation_com(y_pred, y)

        diffs=outputs_com-targets_com

        #now of each diff compute euclidean distance
        com_diff=[torch.sqrt(diff[0]**2+diff[1]**2).item() for diff in diffs]
        return torch.tensor(com_diff, dtype=torch.float32)
    
    @staticmethod
    def get_segmentation_com(outputs, targets, to_tensor=True):
        """Get center of mass for output segmentations and predicted segmentations.

        Args:
            outputs (array or tensor): predicted segmentations with shape (b, c, ...)
            targets (array or tensor): ground truth segmentations with shape (b, c, ...)

        Returns:
            list/tensor of tuple with floats: centroids positions in SI and AP.
        """
        #create a copy of the outputs and targets
        outputs = outputs.clone()
        targets = targets.clone()
        # convert tensor to numpy arrays on cpu 
        if torch.is_tensor(outputs):
            outputs = outputs.detach().cpu().numpy()
        if torch.is_tensor(targets):
            targets = targets.detach().cpu().numpy()
        else:
            pass  
        
        com_outputs = []
        com_targets = []
        for el in range(outputs.shape[0]):
            com_outputs.append(scipy.ndimage.center_of_mass(outputs[el,0,...]))
            com_targets.append(scipy.ndimage.center_of_mass(targets[el,0,...]))
        
        if to_tensor:
            com_outputs, com_targets = torch.tensor(com_outputs, dtype=torch.float32), torch.tensor(com_targets, dtype=torch.float32)
        
        return com_outputs, com_targets

    def aggregate(self, reduction: Union[MetricReduction, str, None] = None):
        """
        Execute reduction logic for the output of `_compute_tensor`.

        Args:
            reduction: define mode of reduction to the metrics, will only apply reduction on `not-nan` values,
                available reduction modes: {``"none"``, ``"mean"``, ``"sum"``, ``"mean_batch"``, ``"sum_batch"``,
                ``"mean_channel"``, ``"sum_channel"``}, default to `self.reduction`. if "none", will not do reduction.

        """
        data = self.get_buffer()
        if not isinstance(data, torch.Tensor):
            raise ValueError("the data to aggregate must be PyTorch Tensor.")

        # do metric reduction
        f, not_nans = do_metric_reduction(data, reduction or self.reduction)
        return (f, not_nans) if self.get_not_nans else f


def _to_tensor(mask):
    """[1, 1, rows, cols] float32 tensor, as for the article's results."""
    return torch.from_numpy(np.expand_dims(np.asarray(mask).astype(np.float32), axis=0)).unsqueeze(0)


def compute_case_metrics(pred, label, pixel_spacing, si_vector):
    """Metrics of one 2D prediction/label pair (arrays [rows, cols]); distances in mm.

    pixel_spacing: pixel spacing at the isocentre [mm]. si_vector: projected SI direction of the imager.
    """
    com_diff = COMdifferenceMetric(reduction="none", get_not_nans=False)
    dice_metric = DiceMetric(include_background=False, reduction="none", get_not_nans=False, ignore_empty=True)
    hd95_metric = HausdorffDistanceMetric(include_background=False, distance_metric='euclidean', percentile=95,
                                          directed=False, reduction="none", get_not_nans=False)

    pred_t = _to_tensor(pred)
    label_t = _to_tensor(label)

    dice_score = dice_metric(pred_t, label_t).item()
    hd95_score = hd95_metric(pred_t, label_t).item()
    com_diff_score = com_diff(pred_t, label_t).item()
    nsd_3mm = compute_surface_dice(pred_t, label_t, [3.0], spacing=pixel_spacing).item()

    # diaphragm-only analysis
    diaphragm_label = torch.from_numpy(get_diaphragm_only_mask(np.asarray(label), si_vector)).unsqueeze(0).unsqueeze(0)
    diaphragm_pred = torch.from_numpy(get_diaphragm_only_mask(np.asarray(pred), si_vector)).unsqueeze(0).unsqueeze(0)
    hd95_score_diaphragm = hd95_metric(diaphragm_pred, diaphragm_label).item()

    return {
        'Dice': dice_score,
        'HD95': hd95_score * pixel_spacing,
        'COMdiff': com_diff_score * pixel_spacing,
        'NSD_3mm': nsd_3mm,
        'HD95_diaphragm': hd95_score_diaphragm * pixel_spacing,
    }
