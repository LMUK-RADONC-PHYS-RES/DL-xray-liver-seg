"""Inference run time of nnU-Net, TransMorph and SAM2 on one frame (CUDA events, GPU config.device).

The input is XR1 of the first scan in data/ with its first tDRR. Each timed unit runs 3 warm-up and 10
timed times (utilities.record_torch_events); the median is reported in ms:
  nnU-Net     predictor._internal_maybe_mirror_and_predict: the network forward on one 768 x 768 tile, under
              autocast and inference_mode, no mirroring. A tile time, not a full-frame prediction.
  TransMorph  main_infer_TransMorph.forward_pass: registration and warping of the pDRR label
  SAM2        main_infer_SAM2.forward_pass: propagate_in_video over the sequence [pDRR, tDRR]. The median is
              taken on a state already populated by the warm-up calls: a cached-state time, as in the article
              procedure, not a cold per-frame cost.
Reading, preprocessing and writing are not timed.

Writes results/analysis/run_time_evaluation.csv (columns model, median_ms)
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402  (sets the paths, puts auxiliary/ and models/ on sys.path)

sys.path.insert(0, os.path.join(config.path_project_code, 'inference'))

import csv  # noqa: E402
import json  # noqa: E402
import tempfile  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO  # noqa: E402

import main_infer_nnUNet  # noqa: E402
import main_infer_SAM2  # noqa: E402
import main_infer_TransMorph  # noqa: E402
from utilities import list_images, read_image, record_torch_events  # noqa: E402


def median_ms(func, *args):
    """Median of 10 timed calls of func(*args) after 3 warm-up calls, in ms."""
    timed = record_torch_events(func)
    timed(*args)
    return timed.median_exec_time


def time_nnUNet(pdrr, pdrr_label, tdrr):
    predictor = main_infer_nnUNet.load_model(config.path_weights_nnUNet, config.device)
    img, props = SimpleITKIO().read_images([pdrr, pdrr_label, tdrr])
    # The frame is timed at the model's spacing, so that it is a single tile of the 768 x 768 patch and is not
    # resampled, as with the article's frames.
    # The article's nnU-Net inference time is this network call; preprocessing, sliding-window weighting and
    # resampling are not included.
    with open(os.path.join(config.path_weights_nnUNet, 'plans.json')) as f:
        configuration = json.load(f)['configurations']['2d']
    props['spacing'] = [props['spacing'][0], *configuration['spacing']]
    data = list(predictor.get_data_iterator_from_raw_npy_data([img], None, [props], None, 1))[0]['data']
    x = data[:, 0][None].to(predictor.device)  # [1, 3, 768, 768]
    assert x.shape[-2:] == tuple(configuration['patch_size']), 'the frame is not a single tile'
    # the context of predict_sliding_window_return_logits
    with torch.inference_mode(), torch.autocast(predictor.device.type, enabled=predictor.device.type == 'cuda'):
        return median_ms(predictor._internal_maybe_mirror_and_predict, x)


def time_TransMorph(pdrr, pdrr_label, tdrr):
    model = main_infer_TransMorph.load_model(config.path_weights_TransMorph, config.device)
    to_tensor, scale = main_infer_TransMorph.to_tensor, main_infer_TransMorph.scale_intensity
    inputs = to_tensor(scale(read_image(pdrr)[0]), config.device)
    targets = to_tensor(scale(read_image(tdrr)[0]), config.device)
    inputs_seg = to_tensor((read_image(pdrr_label)[0] > 0.5).astype(np.uint8), config.device)
    return median_ms(main_infer_TransMorph.forward_pass, model, inputs, targets, inputs_seg)


def time_SAM2(pdrr, pdrr_label, tdrr):
    predictor = main_infer_SAM2.load_model(config.path_weights_SAM2, config.model_cfg_SAM2, config.device)
    mask = read_image(pdrr_label)[0].astype(np.uint8)
    with torch.inference_mode(), tempfile.TemporaryDirectory() as folder:
        for i, path in enumerate([pdrr, tdrr]):
            cv2.imwrite(os.path.join(folder, f"{i:06d}.jpg"), main_infer_SAM2.read_image(read_image(path)[0]),
                        [int(cv2.IMWRITE_JPEG_QUALITY), 100])
        state = predictor.init_state(video_path=folder, async_loading_frames=False,
                                     offload_video_to_cpu=True, offload_state_to_cpu=False)
        predictor.add_new_mask(inference_state=state, frame_idx=0, obj_id=1, mask=mask)
        return median_ms(main_infer_SAM2.forward_pass, state, predictor)


def main():
    folder = os.path.join(config.path_project_data, config.scans()[0], 'XR1')
    frame = (os.path.join(folder, 'pDRR.mha'), os.path.join(folder, 'pDRR_label.mha'),
             list_images(os.path.join(folder, 'tDRR'))[0])
    timers = {'nnU-Net': time_nnUNet, 'TransMorph': time_TransMorph, 'SAM2': time_SAM2}
    os.makedirs(config.path_results_analysis, exist_ok=True)
    path = os.path.join(config.path_results_analysis, 'run_time_evaluation.csv')
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'median_ms'])
        for model in config.models:
            if model in timers:
                writer.writerow([model, f'{timers[model](*frame):.2f}'])
                print(model, 'done', flush=True)
    print(open(path).read())


if __name__ == '__main__':
    main()
