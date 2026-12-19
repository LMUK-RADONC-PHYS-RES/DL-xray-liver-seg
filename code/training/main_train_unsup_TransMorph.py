"""
TransMorph2D training, stage 1: unsupervised registration of the pDRR to the tDRR.
Settings and paths: config.py ("TransMorph2D training"). The best model and optimizer by the validation metric
HD95 + HD50 are saved to results/training/TransMorph2D/<start time>/; main() returns that folder.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402  (sets the paths, puts auxiliary/ and models/ on sys.path)

import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from monai.data import DataLoader, Dataset  # noqa: E402
from monai.transforms import Compose, CopyItemsd, EnsureChannelFirstd, LoadImaged, RandAffined, ScaleIntensityRanged  # noqa: E402

import config_TransMorph  # noqa: E402
import train_val_test  # noqa: E402
import utilities  # noqa: E402
from TransMorph import TransMorph  # noqa: E402


def get_train_transforms():
    return Compose(
        [
            CopyItemsd(keys=["fixed_image", "moving_image"], names=["fixed_image_path", "moving_image_path"]),
            LoadImaged(keys=["fixed_image", "moving_image"], reader=utilities.MhaReader),
            EnsureChannelFirstd(keys=("fixed_image", "moving_image"), channel_dim=-1),  # images have shape (768,768,1)
            ScaleIntensityRanged(
                keys=["fixed_image", "moving_image"],
                a_min=0,
                a_max=420,
                b_min=0.0,
                b_max=1.0,
                clip=False,
            ),
            RandAffined(
                keys=["fixed_image", "moving_image"],
                mode=("bilinear", "bilinear"),
                prob=config.prob_randaffine_unsup,
                rotate_range=(0, np.pi / 15),
                shear_range=(0.1, 0.1),
                translate_range=(10, 10),
                scale_range=(0.1, 0.1),
            ),
        ]
    )


def get_val_transforms():
    return Compose(
        [
            CopyItemsd(keys=["fixed_image", "moving_image", "fixed_seg", "moving_seg"], names=["fixed_image_path", "moving_image_path", "fixed_seg_path", "moving_seg_path"]),
            LoadImaged(keys=["fixed_image", "moving_image", "fixed_seg", "moving_seg"], reader=utilities.MhaReader),
            EnsureChannelFirstd(keys=("fixed_image", "moving_image", "fixed_seg", "moving_seg"), channel_dim=-1),  # images/segmentations have shape (768,768,1)
            ScaleIntensityRanged(
                keys=["fixed_image", "moving_image"],
                a_min=0,
                a_max=420,
                b_min=0.0,
                b_max=1.0,
                clip=False,
            ),
        ]
    )


def main():
    start_time_string = time.strftime("%Y-%m-%d-%H:%M:%S")
    path_saving = config.path_training_run(start_time_string)
    os.makedirs(path_saving, exist_ok=True)

    # image pairs of the training scans
    paths_dict = utilities.get_paths_dict(config.train_scans, seg=False)
    # split (randomly) into training and validation pairs; the validation pairs without labels are not used,
    # the supervised validation pairs below select the checkpoint
    train_files, _ = utilities.split_train_val(paths_dict, split_ratio=config.train_val_split, split_randomly=True, seed=42)
    print(f'Number of training image pairs: {len(train_files)}')
    val_files_supervised = utilities.get_paths_dict(config.val_scans, seg=True)
    print(f'Number of supervised validation image pairs: {len(val_files_supervised)}')

    train_ds = Dataset(data=train_files, transform=get_train_transforms())
    val_ds_supervised = Dataset(data=val_files_supervised, transform=get_val_transforms())
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=4, persistent_workers=False, pin_memory=True)
    val_loader_supervised = DataLoader(val_ds_supervised, batch_size=config.batch_size, shuffle=True, num_workers=4, persistent_workers=False, pin_memory=True)

    model = TransMorph(config_TransMorph.get_2DTransMorph_config())
    model.to(config.device)
    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total number of trainable parameters: {pytorch_total_params}\n')

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr_unsup)

    train_val_test.train_val_model_unsupervised(model, train_loader, optimizer, config.loss_name_unsup, config.loss_weights_unsup,
                                                epoch_nr=config.epoch_nr_unsup, device=config.device,
                                                early_stopping_patience=config.epoch_nr_unsup // 5, epoch_start=0,
                                                val_loader_supervised=val_loader_supervised, path_saving=path_saving)
    return path_saving


if __name__ == '__main__':
    main()
