import os
import random
import re

import numpy as np
import SimpleITK as sitk
import torch
from monai.data import ImageReader

IMAGE_SUFFIXES = (".mha", ".mhd", ".nii", ".nii.gz", ".nrrd", ".png", ".tif", ".tiff")


def record_torch_events(func):
    """Time `func` with CUDA events: 3 warm-up calls, then 10 timed calls. Returns the last result.

    The wrapper keeps mean_exec_time, median_exec_time (median of the last 5 call means once there
    are 5), mean_history, median_history and exec_time_history.
    """
    def wrapper(*args, **kwargs):
        warmup_steps = 3
        steps = 10
        for _ in range(warmup_steps):
            ret = func(*args, **kwargs)

        start_events = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
        end_events = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]

        for i in range(steps):
            start_events[i].record()
            ret = func(*args, **kwargs)
            end_events[i].record()

        torch.cuda.synchronize()
        times = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
        mean_exec_time = sum(times) / len(times)
        median_exec_time = sorted(times)[len(times) // 2]
        wrapper.mean_exec_time = mean_exec_time
        wrapper.median_exec_time = median_exec_time

        if not hasattr(wrapper, 'mean_history'):
            wrapper.mean_history = []
        wrapper.mean_history.append(mean_exec_time)

        if not hasattr(wrapper, 'median_history'):
            wrapper.median_history = []
        wrapper.median_history.append(median_exec_time)

        if not hasattr(wrapper, 'exec_time_history'):
            wrapper.exec_time_history = []
        wrapper.exec_time_history.extend(times)

        if len(wrapper.mean_history) >= 5:
            sorted_last5 = sorted(wrapper.mean_history[-5:])
            wrapper.median_exec_time = sorted_last5[2]

        return ret
    return wrapper


def read_image(path):
    """2D image as float32 array (float64 if stored as float64) [rows, cols] and the SimpleITK image (header)."""
    img = sitk.ReadImage(str(path))
    arr = np.squeeze(sitk.GetArrayFromImage(img))
    if arr.ndim != 2:
        raise ValueError(f"{path}: expected a 2D image, got array shape {arr.shape}")
    return arr.astype(np.result_type(arr.dtype, np.float32)), img


def list_images(folder):
    """Image files in `folder`, sorted by file name (= the order of the sequence)."""
    files = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMAGE_SUFFIXES))
    if not files:
        raise FileNotFoundError(f"no images in {folder}")
    return files


def write_label(label, reference, path):
    """Binary label as uint8 with the header (origin, spacing, direction) of `reference`."""
    shape = sitk.GetArrayFromImage(reference).shape
    out = sitk.GetImageFromArray(np.asarray(label).astype(np.uint8).reshape(shape))
    out.CopyInformation(reference)
    sitk.WriteImage(out, str(path), True)


#%% TransMorph2D training
class MhaReader(ImageReader):
    """MONAI reader for the 2D .mha images of data/ (via read_image).

    The array is mirrored along the columns and transposed and gets a trailing channel axis: this is the
    (width, height, 1) array MONAI loaded from the NIfTI files that TransMorph2D was trained on.
    """

    def verify_suffix(self, filename):
        return str(filename).lower().endswith(".mha")

    def read(self, data, **kwargs):
        path, = data if isinstance(data, (tuple, list)) else (data,)  # MONAI passes the path as a 1-tuple
        return read_image(path)[0]

    def get_data(self, img):
        array = np.ascontiguousarray(img[:, ::-1].T[..., None])
        return array, {"spatial_shape": np.asarray(array.shape[:2]), "original_channel_dim": -1}


def get_paths_dict(scans, seg=False):
    """Image pairs (tDRR of every phase = fixed, pDRR = moving) of every imager of `scans`.

    With seg=True the pairs also hold the labels: fixed_seg = tDRR_label, moving_seg = pDRR_label.
    """
    import config
    paths_dict = []
    for scan in scans:
        for imager in config.imagers:
            folder = os.path.join(config.path_project_data, scan, imager)
            for fixed_image in list_images(os.path.join(folder, "tDRR")):
                pair = {"fixed_image": fixed_image, "moving_image": os.path.join(folder, "pDRR.mha")}
                if seg:
                    pair["fixed_seg"] = os.path.join(folder, "tDRR_label", os.path.basename(fixed_image))
                    pair["moving_seg"] = os.path.join(folder, "pDRR_label.mha")
                paths_dict.append(pair)
    return paths_dict


def split_train_val(data, split_ratio, split_randomly=False, seed=None):
    if split_randomly:
        if seed is not None:
            random.seed(seed)
        random.shuffle(data)
    split_index = int(len(data) * split_ratio)
    train_data = data[:split_index]
    val_data = data[split_index:]
    return train_data, val_data


def extract_loss(filename, pattern=r"val_mtrc_([\d\.]+).pth"):
    """Metric value of a file name like best_model_epoch_<epoch>_val_mtrc_<value>.pth."""
    match = re.search(pattern, filename)
    if match:
        return float(match.group(1))
    return None


def find_best(directory, pattern, neg_loss=False):
    best_file = None
    best_loss = float("inf") if not neg_loss else float("-inf")
    for fname in sorted(os.listdir(directory)):
        loss = extract_loss(fname, pattern)
        if loss is not None:
            if not neg_loss:
                if loss <= best_loss:
                    best_loss = loss
                    best_file = fname
            else:
                if loss >= best_loss:
                    best_loss = loss
                    best_file = fname
    print(f"Best file: {best_file}, Loss: {best_loss}")
    return os.path.join(directory, best_file)


def get_path_to_best_model(path_model_files, neg_loss=False):
    return find_best(path_model_files, pattern=r"val_mtrc_([\d\.]+).pth", neg_loss=neg_loss)


def get_path_to_best_optimizer(path_model_files, neg_loss=False):
    return find_best(path_model_files, pattern=r"val_mtrc_([\d\.]+).pt", neg_loss=neg_loss)
