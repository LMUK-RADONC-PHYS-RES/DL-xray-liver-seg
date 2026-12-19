"""
SAM2 (sam2_hiera_large, video mode): the pDRR with its liver label is the prompt on frame 0, the label is
propagated through the target images (tDRRs, or X-rays).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402  (sets the paths, puts auxiliary/ and models/ on sys.path)

import tempfile  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sam2.build_sam import build_sam2_video_predictor  # noqa: E402
import sam2.modeling.sam.transformer as sam2_transformer  # noqa: E402

# The article's run used fp32 with the memory-efficient attention kernel (flash and math kernels off).
# Force the same kernel choice instead of the SAM2 default.
sam2_transformer.OLD_GPU = True
sam2_transformer.USE_FLASH_ATTN = False
sam2_transformer.MATH_KERNEL_ON = False

import utilities  # noqa: E402
from histogramMatching import fast_smooth_adaptive_match  # noqa: E402


def load_model(path_weights, model_cfg, device):
    predictor = build_sam2_video_predictor(model_cfg, path_weights, device=device)
    predictor.fill_hole_area = 0
    return predictor


def read_image(image):
    """Image array [rows, cols] -> uint8 RGB [rows, cols, 3] (min-max to 0..255, JPEG quality 100 round trip)."""
    image = image[..., None]
    image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    image = image.astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    _, encoded = cv2.imencode(".jpg", image, params=[int(cv2.IMWRITE_JPEG_QUALITY), 100])
    image = cv2.imdecode(np.frombuffer(encoded.tobytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    return image


def forward_pass(inference_state, predictor):
    results = {"logits": []}

    for _, _, logits in predictor.propagate_in_video(inference_state):
        results["logits"].append(logits)

    results["logits"] = torch.stack(results["logits"], dim=0).squeeze()
    results["masks"] = results["logits"] > 0.0

    return results


def predict(predictor, pDRR, pDRR_label, tDRRs):
    """Liver masks (uint8, [rows, cols]) of the tDRRs, one sequence in the given order; the pDRR and its label are frame 0."""
    with torch.inference_mode(), tempfile.TemporaryDirectory() as folder_path:
        for i, image in enumerate([pDRR, *tDRRs]):
            cv2.imwrite(os.path.join(folder_path, f"{i:06d}.jpg"), read_image(image), [int(cv2.IMWRITE_JPEG_QUALITY), 100])
        inference_state = predictor.init_state(video_path=folder_path,
                                               async_loading_frames=False,
                                               offload_video_to_cpu=True,
                                               offload_state_to_cpu=False)
        predictor.add_new_mask(inference_state=inference_state, frame_idx=0, obj_id=1,
                               mask=pDRR_label.astype(np.uint8))
        masks = forward_pass(inference_state, predictor)["masks"].reshape(len(tDRRs) + 1, *pDRR.shape)
    return list(masks[1:].cpu().numpy().astype(np.uint8))


def main():
    predictor = load_model(config.path_weights_SAM2, config.model_cfg_SAM2, config.device)
    for scan in config.scans():
        for imager in config.imagers:
            folder = os.path.join(config.path_project_data, scan, imager)
            pDRR, _ = utilities.read_image(os.path.join(folder, 'pDRR.mha'))
            pDRR_label, _ = utilities.read_image(os.path.join(folder, 'pDRR_label.mha'))
            files = utilities.list_images(os.path.join(folder, 'tDRR'))
            tDRRs, headers = zip(*[utilities.read_image(f) for f in files])
            if config.hist_match:
                tDRRs = [fast_smooth_adaptive_match(t, pDRR) for t in tDRRs]
            out_folder = os.path.join(config.path_results_inference, 'SAM2', scan, imager)
            os.makedirs(out_folder, exist_ok=True)
            for f, header, mask in zip(files, headers, predict(predictor, pDRR, pDRR_label, list(tDRRs))):
                utilities.write_label(mask, header, os.path.join(out_folder, os.path.basename(f)))
            print(f"{scan} {imager}: {len(files)} frames", flush=True)


if __name__ == "__main__":
    main()
