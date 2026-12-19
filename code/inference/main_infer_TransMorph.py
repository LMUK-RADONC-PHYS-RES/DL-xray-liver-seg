"""
TransMorph: registers the pDRR to every target image (tDRR or X-ray) and warps the pDRR label
with the same deformation vector field. Settings and paths: config.py.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402  (sets the paths, puts auxiliary/ and models/ on sys.path)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import config_TransMorph  # noqa: E402
from TransMorph import TransMorph  # noqa: E402
from histogramMatching import fast_smooth_adaptive_match  # noqa: E402
from utilities import list_images, read_image, write_label  # noqa: E402


def load_model(path_weights, device):
    model = TransMorph(config_TransMorph.get_2DTransMorph_config())
    model.load_state_dict(torch.load(path_weights, map_location='cpu', weights_only=True))
    return model.to(device).eval()


def to_tensor(image, device):
    # TransMorph2D was trained on MONAI-loaded NIfTI arrays: SimpleITK's [rows, cols], mirrored along the
    # columns and transposed
    return torch.from_numpy(np.ascontiguousarray(np.asarray(image, np.float32)[:, ::-1].T))[None, None].to(device)


def scale_intensity(image):
    """ScaleIntensityRanged(a_min=0, a_max=420, b_min=0, b_max=1, clip=False) of the training."""
    return (np.asarray(image) / 420.0).astype(np.float32)  # divide in the input dtype, as MONAI does


@torch.no_grad()
def forward_pass(model, inputs, targets, inputs_seg):
    return model(torch.cat((inputs, targets), dim=1), moving_seg=inputs_seg, eval_warping=True)


def predict(model, pDRR, pDRR_label, tDRR, device):
    _, outputs_seg, _ = forward_pass(model, to_tensor(scale_intensity(pDRR), device),
                                     to_tensor(scale_intensity(tDRR), device), to_tensor(pDRR_label, device))
    return (outputs_seg[0, 0].cpu().numpy().T[:, ::-1] > 0.5).astype(np.uint8)


def main():
    model = load_model(config.path_weights_TransMorph, config.device)
    for scan in config.scans():
        for imager in config.imagers:
            folder = os.path.join(config.path_project_data, scan, imager)
            pDRR, _ = read_image(os.path.join(folder, 'pDRR.mha'))
            pDRR_label = (read_image(os.path.join(folder, 'pDRR_label.mha'))[0] > 0.5).astype(np.uint8)
            out = os.path.join(config.path_results_inference, 'TransMorph', scan, imager)
            os.makedirs(out, exist_ok=True)
            for path in list_images(os.path.join(folder, 'tDRR')):
                tDRR, header = read_image(path)
                if config.hist_match:
                    tDRR = fast_smooth_adaptive_match(tDRR, pDRR)
                write_label(predict(model, pDRR, pDRR_label, tDRR, config.device), header,
                            os.path.join(out, os.path.basename(path)))


if __name__ == '__main__':
    main()
