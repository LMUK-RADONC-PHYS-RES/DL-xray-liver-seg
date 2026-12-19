"""nnU-Net inference: 3 channels (pDRR, pDRR_label, tDRR) -> liver mask of every target image.

Writes results/inference/nnU-Net/<scan>/<imager>/<tDRR file name>.
config.nnUNet_variant selects an input-channel ablation variant instead (Supplementary B): its channels, its weights
in results/training/nnUNet/<dataset>/, its output folder results/inference/<variant>/.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402  (sets the paths, puts auxiliary/ and models/ on sys.path)

import numpy as np  # noqa: E402
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO  # noqa: E402

from custom_nnUNet_predictor import CustomnnUNetPredictor  # noqa: E402
from histogramMatching import fast_smooth_adaptive_match  # noqa: E402
from utilities import list_images, read_image, write_label  # noqa: E402


def load_model(folder, device):
    predictor = CustomnnUNetPredictor(device)
    predictor.initialize_from_trained_model_folder(folder)
    return predictor


def predict(predictor, paths, tDRR=None):
    """paths: the input channel image files in channel order, tDRR last (deployed model: pDRR, pDRR_label, tDRR)."""
    img, props = SimpleITKIO().read_images(paths)
    if tDRR is not None:
        img[-1] = tDRR.reshape(img[-1].shape)
    iterator = list(predictor.get_data_iterator_from_raw_npy_data([img], None, [props], None, 1))
    return np.squeeze(predictor.custom_predict_from_data_iterator(iterator)).astype(np.uint8)


def main():
    variant = config.nnUNet_variant
    dataset, channels = config.nnUNet_variants[variant]
    weights = config.path_weights_nnUNet if variant == 'nnU-Net' else os.path.join(
        config.path_project_results, 'training', 'nnUNet', dataset, os.path.basename(config.path_weights_nnUNet))
    predictor = load_model(weights, config.device)
    for scan in config.scans():
        for imager in config.imagers:
            folder = os.path.join(config.path_project_data, scan, imager)
            pdrr = os.path.join(folder, 'pDRR.mha')
            pdrr_label = os.path.join(folder, 'pDRR_label.mha')
            out_folder = os.path.join(config.path_results_inference, variant, scan, imager)
            os.makedirs(out_folder, exist_ok=True)
            ref, _ = read_image(pdrr)
            for tdrr_path in list_images(os.path.join(folder, 'tDRR')):
                tdrr, header = read_image(tdrr_path)
                tdrr = fast_smooth_adaptive_match(tdrr, ref) if config.hist_match else None
                files = {'pDRR': pdrr, 'pDRR_label': pdrr_label, 'tDRR': tdrr_path}
                label = predict(predictor, [files[c] for c in channels], tdrr)
                write_label(label, header, os.path.join(out_folder, os.path.basename(tdrr_path)))
                print(f'{scan} {imager} {os.path.basename(tdrr_path)}')


if __name__ == '__main__':
    main()
