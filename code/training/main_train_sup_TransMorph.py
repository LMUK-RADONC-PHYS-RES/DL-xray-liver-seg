"""
TransMorph2D training, stage 2: supervised fine-tuning with the liver labels, continuing from the best model and
optimizer of stage 1 (config.start_time_string_unsup). The best model and optimizer by the validation metric
HD95 + HD50 are saved to results/training/TransMorph2D/<stage 1 run>_supervised_<start time>/; main() returns
that folder.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402  (sets the paths, puts auxiliary/ and models/ on sys.path)

import re  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from monai.data import DataLoader, Dataset  # noqa: E402
from monai.transforms import (AsDiscreted, Compose, CopyItemsd, EnsureChannelFirstd, LoadImaged, RandAffined,  # noqa: E402
                              RemoveRepeatedChanneld, RepeatChanneld, ScaleIntensityRanged, SqueezeDimd)
from torchio.transforms import RandomElasticDeformation  # noqa: E402

import config_TransMorph  # noqa: E402
import train_val_test  # noqa: E402
import utilities  # noqa: E402
from TransMorph import TransMorph  # noqa: E402


def get_train_transforms():
    return Compose(
        [
            CopyItemsd(keys=["fixed_image", "moving_image", "fixed_seg", "moving_seg"], names=["fixed_image_path", "moving_image_path", "fixed_seg_path", "moving_seg_path"]),
            LoadImaged(keys=["fixed_image", "moving_image", "fixed_seg", "moving_seg"], reader=utilities.MhaReader),
            EnsureChannelFirstd(keys=("fixed_image", "moving_image", "fixed_seg", "moving_seg"), channel_dim=-1),  # images have shape (768,768,1)
            ScaleIntensityRanged(
                keys=["fixed_image", "moving_image"],
                a_min=0,
                a_max=420,
                b_min=0.0,
                b_max=1.0,
                clip=False,
            ),
            RandAffined(
                keys=["moving_image", "moving_seg"],
                mode=("bilinear", "nearest"),
                prob=config.prob_randaffine_sup,
                rotate_range=(0, np.pi / 15),
                shear_range=(0.1, 0.1),
                translate_range=(10, 10),
                scale_range=(0.1, 0.1),
                padding_mode="zeros",  # to avoid "reflection" artifacts
            ),
            RepeatChanneld(keys=("moving_image", "moving_seg"), repeats=4),  # duplicate 3rd dimension --> (4,h,w)
            EnsureChannelFirstd(keys=("moving_image", "moving_seg"), channel_dim="no_channel"),  # add fake 4th dim for torchio --> (1,4,h,w)
            RandomElasticDeformation(
                include=["moving_image", "moving_seg"],
                num_control_points=(5, 8, 8),
                max_displacement=(1, 18, 18),
                image_interpolation="linear",
                label_interpolation="nearest",  # somehow this does not work --> binarize manually
            ),
            AsDiscreted(keys=("moving_seg"), threshold=0.5),
            SqueezeDimd(keys=("moving_image", "moving_seg"), dim=0),  # remove fake 4th dim --> (4,h,w)
            RemoveRepeatedChanneld(keys=("moving_image", "moving_seg"), repeats=4),  # remove repetions--> (1,h,w)
        ]
    )


def get_val_transforms():
    return Compose(
        [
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
    supervised_time_string = '_supervised_' + time.strftime("%Y-%m-%d-%H:%M:%S")
    path_saving = config.path_training_run(config.start_time_string_unsup + supervised_time_string)
    os.makedirs(path_saving, exist_ok=True)
    path_loading = config.path_training_run(config.start_time_string_unsup)

    # image pairs with labels of the training and validation scans
    train_files = utilities.get_paths_dict(config.train_scans, seg=True)
    print(f'Number of supervised training image pairs: {len(train_files)}')
    val_files = utilities.get_paths_dict(config.val_scans, seg=True)
    print(f'Number of supervised validation image pairs: {len(val_files)}')


    train_ds = Dataset(data=train_files, transform=get_train_transforms())
    val_ds = Dataset(data=val_files, transform=get_val_transforms())
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=8, persistent_workers=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=True, num_workers=8, persistent_workers=True, pin_memory=True)

    model = TransMorph(config_TransMorph.get_2DTransMorph_config())
    model.to(config.device)
    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total number of trainable parameters: {pytorch_total_params}\n')

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr_sup)

    # CONTINUING FROM STAGE 1
    if config.load_state_sup:
        print('Continuing previous training...')
        if not os.path.isdir(path_loading):
            raise FileNotFoundError(f'Stage-1 run folder {path_loading} not found: set config.start_time_string_unsup '
                                    'to the name of the stage-1 (unsupervised) run folder.')
        path_best_model = utilities.get_path_to_best_model(path_loading, neg_loss=False)
        print(f'Path to best model: {path_best_model}')
        model.load_state_dict(torch.load(path_best_model, map_location=config.device, weights_only=True))
        path_best_optimizer = utilities.get_path_to_best_optimizer(path_loading, neg_loss=False)
        print(f'Path to best optimizer: {path_best_optimizer}\n')
        optimizer.load_state_dict(torch.load(path_best_optimizer, map_location=config.device, weights_only=True))
        epoch_start = int(re.search(r'epoch_(\d+)', path_best_optimizer).group(1)) + 1
        # update learning rate
        for g in optimizer.param_groups:
            g['lr'] = config.lr_sup
    else:
        epoch_start = 0

    train_val_test.train_val_model_supervised(model, train_loader, optimizer, config.loss_name_sup, config.loss_weights_sup,
                                              epoch_nr=config.epoch_nr_sup, device=config.device,
                                              early_stopping_patience=config.epoch_nr_sup // 5, epoch_start=epoch_start,
                                              val_loader=val_loader, path_saving=path_saving)
    return path_saving


if __name__ == '__main__':
    main()
