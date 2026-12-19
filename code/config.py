"""
Configuration file for all scripts: paths and settings.
"""
import json
import os
import sys

import numpy as np
import torch

# project folder: the folder containing code/, data/ and results/
path_project = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path_project_data = os.environ.get('LIVER_SEG_DATA', os.path.join(path_project, 'data'))  # optional: another data folder
path_project_code = os.path.join(path_project, 'code')
path_project_results = os.path.join(path_project, 'results')
# optional LIVER_SEG_RESULTS: another folder with inference/ and analysis/ (e.g. one run on pCT-shifted inputs)
_results_root = os.environ.get('LIVER_SEG_RESULTS', path_project_results)
path_results_inference = os.path.join(_results_root, 'inference')
path_results_analysis = os.path.join(_results_root, 'analysis')

# make the self-written modules importable from every script
sys.path.append(os.path.join(path_project_code, 'auxiliary'))
sys.path.append(os.path.join(path_project_code, 'models'))

# nnU-Net reads its folders from environment variables
os.environ.setdefault('nnUNet_raw', os.path.join(path_project_results, 'training', 'nnUNet_raw'))
os.environ.setdefault('nnUNet_preprocessed', os.path.join(path_project_results, 'training', 'nnUNet_preprocessed'))
# training writes here, not into the folder of the paper weights (path_weights_nnUNet)
os.environ.setdefault('nnUNet_results', os.path.join(path_project_results, 'training', 'nnUNet_retrained'))

#%% GENERAL SETTINGS
gpu_iden = 0  # None = CPU, 0, 1, ... = GPU id
device = torch.device(f'cuda:{gpu_iden}' if gpu_iden is not None and torch.cuda.is_available() else 'cpu')

#%% DATA (layout: data/README.md)
imagers = ['XR1', 'XR2']  # XR1 = left imager, XR2 = right imager
path_geometry = os.path.join(path_project_data, 'geometry_dummy.json')  # replace with your system's geometry


def scans():
    """Every 4DCT scan folder in data/, sorted."""
    return sorted(d for d in os.listdir(path_project_data)
                  if os.path.isdir(os.path.join(path_project_data, d)))


def patient_of(scan):
    """Patient of a scan folder <centre>-<patient>-<site>-<scan>: repeat 4DCTs share it."""
    return '-'.join(scan.split('-')[:2])


def load_geometry():
    """3x4 projection matrix per imager, detector origin and spacing [mm], pixel spacing at the isocentre [mm]."""
    with open(path_geometry) as f:
        g = json.load(f)
    return {'P': {v: np.array(g['P'][v], float) for v in imagers},
            'detector_origin': np.array(g['detector_origin'], float),
            'detector_spacing': np.array(g['detector_spacing'], float),
            'pixel_spacing_isocenter': float(g['pixel_spacing_isocenter'])}


#%% INFERENCE
models = ['nnU-Net', 'TransMorph', 'SAM2', 'NoRegRef']  # the article's labels and table order
hist_match = False  # True for real X-rays: 3x3 local histogram matching of every target image to the pDRR
path_weights_nnUNet = os.path.join(path_project_results, 'training', 'nnUNet',
                                   'Dataset602_DRR-4DCT-3-channel-combined-768-largeDataset',
                                   'nnUNetTrainer__nnUNetResEncUNetLPlans__2d')
path_weights_TransMorph = os.path.join(path_project_results, 'training', 'TransMorph2D',
                                       'best_model_epoch_433_val_mtrc_35.090000.pth')
path_weights_SAM2 = os.path.join(path_project_results, 'training', 'SAM2', 'sam2_hiera_large.pt')
model_cfg_SAM2 = 'sam2_hiera_l.yaml'


#%% nnU-Net training
nnUNet_steps = ['convert', 'plan', 'train']  # any of: convert (data/ -> nnUNet_raw), plan, train
# input-channel ablation (Supplementary B): variant -> (nnU-Net dataset, input channels in channel order). The variant
# name is the inference folder results/inference/<variant>/ and the model label in metrics_results.csv; its weights
# are read from results/training/nnUNet/<dataset>/nnUNetTrainer__nnUNetResEncUNetLPlans__2d/. 'nnU-Net' is the
# deployed 3-channel model. Order: the article's 1ch, 2ch pDRR, 2ch pCT-liver, 3ch.
nnUNet_variants = {
    'nnU-Net-1ch': ('Dataset603_DRR-4DCT-1-channel-combined-768-largeDataset', ['tDRR']),
    'nnU-Net-2ch-pDRR': ('Dataset605_DRR-4DCT-2-channel-pDRR-combined-768-largeDataset', ['pDRR', 'tDRR']),
    'nnU-Net-2ch-pCT-liver': ('Dataset604_DRR-4DCT-2-channel-combined-768-largeDataset', ['pDRR_label', 'tDRR']),
    'nnU-Net': ('Dataset602_DRR-4DCT-3-channel-combined-768-largeDataset', ['pDRR', 'pDRR_label', 'tDRR']),
}
nnUNet_variant = 'nnU-Net'  # the variant that main_train_nnUNet.py and main_infer_nnUNet.py train and run

#%% TransMorph2D TRAINING (main_train_unsup_TransMorph.py, then main_train_sup_TransMorph.py)
# Values of the article's config_unsup_largeDataset.py and config_sup_largeDataset.py (names as there; those
# that differ between the two stages carry the suffix _unsup or _sup).
train_scans = scans()  # scans of the training set; default: all scans in data/
val_scans = scans()  # scans of the validation set; the dummy scan is the only one, so it is both training and validation
model_name = 'TransMorph2D'  # results go to results/training/<model_name>/<start_time_string>/
train_val_split = 0.90  # stage 1: fraction of the training pairs used for training
batch_size = 8
lr_unsup = 0.0001  # learning rate
lr_sup = 0.00001
epoch_nr_unsup = 1500  # number of training epochs
epoch_nr_sup = 500
loss_name_unsup = 'MSE-Diffusion'
loss_name_sup = 'MSE-Dice-Diffusion'
loss_weights_unsup = [1, 0.1]  # weights of image similarity and displacement regularisation
loss_weights_sup = [0.05, 1, 0.05]  # weights of image similarity, label Dice and displacement regularisation
prob_randaffine_unsup = 0  # probability of the random affine augmentation
prob_randaffine_sup = 0.5
load_state_sup = True  # stage 2 continues from the best model and optimizer of stage 1
# name of the stage 1 run folder that stage 2 continues from (the paper's run); stage 1 names its run folder by the
# time it starts, copy that name here before running stage 2
start_time_string_unsup = "2025-08-24-21:19:17"


def path_training_run(start_time_string):
    """Run folder results/training/<model_name>/<start_time_string>/, computed when called."""
    return os.path.join(path_project_results, 'training', model_name, start_time_string)
