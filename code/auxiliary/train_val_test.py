"""Training loops of TransMorph2D: unsupervised registration (stage 1) and supervised fine-tuning (stage 2)."""
import gc
import os
import time

import numpy as np
import torch
import tqdm
from monai.losses import DiceLoss
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from torch.nn import MSELoss

import losses


def get_loss(loss_name, loss_weights):
    """Training loss: MSE-Diffusion (image, displacement) or MSE-Dice-Diffusion (image, label, displacement)."""
    if loss_name == 'MSE-Diffusion':
        return losses.CombinedImageDisplacementLoss(MSELoss(reduction="mean"),
                                                    losses.DisplacementRegularizer2D(reg_type='gradient-l2'),
                                                    image_weight=loss_weights[0], displacement_weight=loss_weights[1])
    if loss_name == 'MSE-Dice-Diffusion':
        return losses.CombinedImageSegmentationDisplacementLoss(MSELoss(reduction="mean"),
                                                                DiceLoss(include_background=True, sigmoid=False, reduction="mean"),
                                                                losses.DisplacementRegularizer2D(reg_type='gradient-l2'),
                                                                image_weight=loss_weights[0],
                                                                segmentation_weight=loss_weights[1],
                                                                displacement_weight=loss_weights[2])
    raise ValueError('Unkown loss_name specified!')


def validate_supervised(model, val_loader, loss_fn, loss_name, device):
    """Mean loss, Dice, HD50 and HD95 of the warped pDRR label against the tDRR label over the validation set."""
    dice_metric = DiceMetric(include_background=True, reduction="mean", get_not_nans=False, ignore_empty=True)
    hd95_metric = HausdorffDistanceMetric(include_background=False, distance_metric='euclidean', percentile=95,
                                          directed=False, reduction="mean", get_not_nans=False)
    hd50_metric = HausdorffDistanceMetric(include_background=False, distance_metric='euclidean', percentile=50,
                                          directed=False, reduction="mean", get_not_nans=False)
    losses_val = []
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            inputs, targets, inputs_seg, targets_seg = batch["moving_image"].to(device), batch["fixed_image"].to(device), \
                batch["moving_seg"].to(device), batch["fixed_seg"].to(device)
            outputs, outputs_seg, ddf = model(torch.cat((inputs, targets), dim=1), moving_seg=inputs_seg, eval_warping=True)
            if loss_name == 'MSE-Diffusion':
                loss = loss_fn(outputs, targets, ddf)
            else:
                loss = loss_fn(outputs, targets, outputs_seg, targets_seg, ddf)
            losses_val.append(loss.item())
            dice_metric(outputs_seg, targets_seg)
            hd95_metric(outputs_seg, targets_seg)
            hd50_metric(outputs_seg, targets_seg)
    return (np.mean(losses_val),
            round(dice_metric.aggregate().item(), 4),
            round(hd50_metric.aggregate().item(), 2),
            round(hd95_metric.aggregate().item(), 2))


def save_if_best(model, optimizer, epoch, value, best_val_value, path_saving):
    """Save model and optimizer when the validation metric (HD95 + HD50) improves; returns the best value."""
    if value < best_val_value:
        best_val_value = value
        torch.save(model.state_dict(), os.path.join(
            path_saving, f'best_model_epoch_{epoch:03d}_' + f'val_mtrc_{best_val_value:.6f}.pth'))
        torch.save(optimizer.state_dict(), os.path.join(
            path_saving, f'best_optim_epoch_{epoch:03d}_' + f'val_mtrc_{best_val_value:.6f}.pt'))
        print('...saved model/optimizer based on new best validation metric.')
        return best_val_value, True
    return best_val_value, False


def train_val_model_unsupervised(model, train_loader, optimizer, loss_name, loss_weights, epoch_nr, device,
                                 early_stopping_patience=None, epoch_start=0, val_loader_supervised=None, path_saving=None):
    """Train a registration network on image pairs (moving = pDRR, fixed = tDRR) without labels.

    The labels of the validation pairs only select the checkpoint: the best model and optimizer by the
    supervised validation metric HD95 + HD50 are saved to path_saving.

    Args:
        loss_name, loss_weights: see get_loss; the weights are for image and displacement.
        epoch_nr: maximum number of training epochs.
        early_stopping_patience: stop when the metric did not improve for this many epochs.
        epoch_start: first epoch of the loop.
        val_loader_supervised: loader of validation pairs with labels.
    """
    loss_fn = get_loss(loss_name, loss_weights)
    best_val_value = 1000000  # to be sure the metric decreases
    best_epoch = epoch_start
    t0 = time.time()

    for epoch in range(epoch_start, epoch_start + epoch_nr):
        model.train()
        losses_train = []
        with tqdm.tqdm(train_loader, unit="batch", initial=0) as tepoch:
            for train_batch_data in tepoch:
                tepoch.set_description(f"Epoch {epoch}/{epoch_start + epoch_nr - 1}")
                optimizer.zero_grad()
                train_inputs, train_targets = train_batch_data["moving_image"].to(device), train_batch_data["fixed_image"].to(device)
                train_outputs, train_ddf = model(torch.cat((train_inputs, train_targets), dim=1))
                train_loss = loss_fn(train_outputs, train_targets, train_ddf)
                train_loss.backward()
                optimizer.step()
                losses_train.append(train_loss.item())
            mean_loss_train_epoch = np.mean(losses_train)

        print('Supervised validation...')
        mean_loss_epoch, mean_dice_metric_epoch, mean_hd50_metric_epoch, mean_hd95_metric_epoch = \
            validate_supervised(model, val_loader_supervised, loss_fn, loss_name, device)

        # save model if supervised validation HD95+HD50 improves
        best_val_value, improved = save_if_best(model, optimizer, epoch, mean_hd95_metric_epoch + mean_hd50_metric_epoch,
                                                best_val_value, path_saving)
        if improved:
            best_epoch = epoch

        print(f'Train {loss_name} loss: {mean_loss_train_epoch} - '
              f'Val supervised {loss_name} loss: {mean_loss_epoch} - \n'
              f'Val supervised DSC metric: {mean_dice_metric_epoch} - \n'
              f'Val supervised HD50 metric: {mean_hd50_metric_epoch} - \n'
              f'Val supervised HD95 metric: {mean_hd95_metric_epoch} - \n'
              f'Current supervised val combined metric: {mean_hd50_metric_epoch + mean_hd95_metric_epoch} - '
              f'Best supervised val combined metric: {best_val_value}')

        # stop the optimization if the metric didn't improve after early_stopping nr of epochs
        if early_stopping_patience is not None:
            if (epoch - best_epoch) > early_stopping_patience:
                print('Early stopping the optimization!')
                break

    print(f'\n------------ Total time needed for optimization: {(time.time() - t0) / 60} min --------- ')
    gc.collect()
    torch.cuda.empty_cache()


def train_val_model_supervised(model, train_loader, optimizer, loss_name, loss_weights, epoch_nr, device,
                               early_stopping_patience=None, epoch_start=0, val_loader=None, path_saving=None):
    """Fine-tune a registration network with the labels: the loss includes the Dice of the warped pDRR label.

    The best model and optimizer by the validation metric HD95 + HD50 are saved to path_saving.

    Args:
        loss_name, loss_weights: see get_loss; the weights are for image, label and displacement.
        epoch_nr: maximum number of training epochs.
        early_stopping_patience: stop when the metric did not improve for this many epochs.
        epoch_start: first epoch of the loop.
        val_loader: loader of validation pairs with labels.
    """
    loss_fn = get_loss(loss_name, loss_weights)
    best_val_value = 1000000  # to be sure the metric decreases
    best_epoch = epoch_start
    t0 = time.time()

    for epoch in range(epoch_start, epoch_start + epoch_nr):
        model.train()
        losses_train = []
        with tqdm.tqdm(train_loader, unit="batch", initial=0) as tepoch:
            for train_batch_data in tepoch:
                tepoch.set_description(f"Epoch {epoch}/{epoch_start + epoch_nr - 1}")
                optimizer.zero_grad()
                train_inputs, train_targets, \
                    train_inputs_seg, train_targets_seg = train_batch_data["moving_image"].to(device), train_batch_data["fixed_image"].to(device), \
                    train_batch_data["moving_seg"].to(device), train_batch_data["fixed_seg"].to(device)
                train_outputs, train_outputs_seg, train_ddf = model(torch.cat((train_inputs, train_targets), dim=1),
                                                                    moving_seg=train_inputs_seg)
                train_loss = loss_fn(train_outputs, train_targets, train_outputs_seg, train_targets_seg, train_ddf)
                train_loss.backward()
                optimizer.step()
                losses_train.append(train_loss.item())
            mean_loss_train_epoch = np.mean(losses_train)

        mean_loss_val_epoch, mean_dice_metric_val_epoch, mean_hd50_metric_val_epoch, mean_hd95_metric_val_epoch = \
            validate_supervised(model, val_loader, loss_fn, loss_name, device)

        best_val_value, improved = save_if_best(model, optimizer, epoch, mean_hd95_metric_val_epoch + mean_hd50_metric_val_epoch,
                                                best_val_value, path_saving)
        if improved:
            best_epoch = epoch

        print(f'Train {loss_name} loss: {mean_loss_train_epoch} - '
              f'Val {loss_name} loss: {mean_loss_val_epoch} - \n'
              f'Val DSC metric: {mean_dice_metric_val_epoch} - \n'
              f'Val HD50 metric: {mean_hd50_metric_val_epoch} - \n'
              f'Val HD95 metric: {mean_hd95_metric_val_epoch} - \n'
              f'Current val combined metric: {mean_hd50_metric_val_epoch + mean_hd95_metric_val_epoch} - '
              f'Best val combined metric: {best_val_value}')

        if early_stopping_patience is not None:
            if (epoch - best_epoch) > early_stopping_patience:
                print('Early stopping the optimization!')
                break

    print(f'\n------------ Total time needed for optimization: {(time.time() - t0) / 60} min --------- ')
    gc.collect()
    torch.cuda.empty_cache()
