# Real-time liver localization on non-coplanar stereoscopic X-rays using deep learning
Code to localize the liver on the two X-ray images of a stereoscopic imaging system with three deep-learning
approaches, and to evaluate them against the no-motion baseline (NoRegRef). The approaches propagate the liver label of
the planning DRR (pDRR) to each target image (tDRR or X-ray): nnU-Net segments the target image directly from the pDRR,
the pDRR label and the target image (3-channel 2D ResEnc-L); TransMorph (TransMorph2D) registers the pDRR to the target
image and warps the pDRR label; SAM2 (sam2_hiera_large, video mode) is prompted with the pDRR label on frame 0 and
propagates it through the target images. NoRegRef keeps the pDRR label unchanged. The 2D masks of the two imagers
(XR1 = left imager, XR2 = right imager) are triangulated to a 3D liver centroid.

Paper: https://doi.org/10.1016/j.phro.2026.101151

Evaluated with Python 3.11 and PyTorch 2.5.1

## Installation
* Clone the repository to a local folder of your preference.
* Build the Docker image and run a container with the repository mounted (the scripts are run from `code/`):
```
docker build -t dl-xray-liver-seg installation/
docker run --gpus all --shm-size 8g -it -v $(pwd):/workspace/DL-xray-liver-seg -w /workspace/DL-xray-liver-seg/code dl-xray-liver-seg bash
```
`--shm-size 8g` is needed by the training data loaders (the Docker default of 64 MB is too small).
* Put the weights into `results/training/`, as described in `results/training/README.md`. They are not yet published and
will be released on Zenodo (doi:10.5281/zenodo.22676614 or a later version).

SAM2 is installed from the official SAM2 at commit 6f7e700c37d2aa9d8473365d191e0fd169cf8484 (done by the Dockerfile).

## Usage
* The data layout is described in `data/README.md`. The repository ships one synthetic dummy 4DCT scan with a synthetic
geometry. Without the weights, `main_infer_NoRegRef.py`, `evaluate_experiment.py`, `evaluateLiverCOMTriangulation.py`
and the tests run on the dummy scan. The nnU-Net, TransMorph and SAM2 inference scripts and `run_time_evaluation.py`
need the weights (see `results/training/README.md`). The two statistics scripts need at least 3 patients
(`perMetricWilcoxonHolm.py`) or 4 scans (`baselineDiscrepancyCorrelation.py`) and report "too few" on the dummy scan alone.
* Put your own scans into `data/` in the same layout and replace the geometry file (`path_geometry` in
`code/config.py`) with your own system's. Remove or move `data/Dummy-00001-Liver-00` first: `config.scans()` takes every
folder in `data/`, so the dummy scan would otherwise be processed with your scans.
* All settings are in `code/config.py`. For real X-rays set `hist_match = True`; this applies the 3x3 local histogram
matching of each X-ray to the pDRR used in the article.
* Run the scripts from `code/`. Inference, one script per model; the masks are written to `results/inference/<model>/`:
```
python inference/main_infer_nnUNet.py
python inference/main_infer_TransMorph.py
python inference/main_infer_SAM2.py
python inference/main_infer_NoRegRef.py
```
  `main_infer_nnUNet.py` uses `models/custom_nnUNet_predictor.py`, the predictor the authors used to cut the run time:
  no test-time augmentation, the weights loaded once and in-memory prediction. It gives the same masks as stock nnU-Net with tile step 0.5, Gaussian weighting and no test-time augmentation.
  `main_infer_SAM2.py` forces the memory-efficient attention kernel, because the runs of the article used it in fp32.
* Analysis, in this order; the results are written to `results/analysis/`:
```
python analysis/evaluate_experiment.py
python analysis/evaluateLiverCOMTriangulation.py
python analysis/perMetricWilcoxonHolm.py
python analysis/baselineDiscrepancyCorrelation.py
python analysis/discrepancyTolerance.py
python analysis/run_time_evaluation.py
```
  `evaluate_experiment.py` computes the segmentation metrics, `evaluateLiverCOMTriangulation.py` the 3D triangulation
  error, `perMetricWilcoxonHolm.py` the Friedman and Holm-corrected Wilcoxon tests (Supplementary Figure S4),
  `baselineDiscrepancyCorrelation.py` the correlations of the model errors with the planning-CT discrepancy
  (Supplementary Figure S3 and the 3D-shift correlation of the Results), `discrepancyTolerance.py` the tolerated
  planning-CT discrepancy by linear quantile regression (Supplementary Table S3), and `run_time_evaluation.py` the run
  times. The article's Table S3 and Figure S5a exclude scans with image artifacts; the release has no exclusion list.
* nnU-Net input-channel ablation (Supplementary B, Figure S8). The four variants (1ch: tDRR; 2ch pDRR: pDRR, tDRR;
  2ch pCT-liver: pDRR_label, tDRR; 3ch: the deployed model) are listed in `config.nnUNet_variants`. Set
  `config.nnUNet_variant` and run `training/main_train_nnUNet.py` and `inference/main_infer_nnUNet.py`; inference writes
  to `results/inference/<variant>/`. After `evaluate_experiment.py` has evaluated all four variants,
  `python analysis/ablationStudy.py` writes the per-variant summary and the statistics (case-level Friedman with
  post-hoc Nemenyi, as quoted in the article, and patient-level Friedman with Holm-corrected Wilcoxon tests against
  the 3ch model) to `results/analysis/ablation_summary.csv` and `ablation_statistics.csv`.
* Set-up error robustness (Supplementary G, Figure S9). Generate the pCT-shifted pDRRs and pDRR labels yourself (DRR
  generation is not part of this release), one data folder per shift. For each shift run the inference scripts and
  `evaluate_experiment.py` with the environment variables `LIVER_SEG_DATA=<shifted data folder>` and
  `LIVER_SEG_RESULTS=<results folder of that shift>`, and copy its `metrics_results.csv` to
  `results/analysis/robustness/<tag>/metrics_results.csv`, tag `<LR|AP|SI>_<p|m><mag>mm` (e.g. `SI_p5mm`) for the 24
  shifts of +-1, 2, 5 and 10 mm. `python analysis/setupRobustness.py` then writes the patient-level Friedman and
  Holm-corrected Wilcoxon tests against 0 mm and the pooled median differences to
  `results/analysis/setup_robustness_significance.csv` and `setup_robustness_summary.csv`.
* Training, with the settings in `code/config.py`:
```
python training/main_train_nnUNet.py
python training/main_train_unsup_TransMorph.py
python training/main_train_sup_TransMorph.py
```
  nnU-Net training writes to `results/training/nnUNet_retrained/`, not into the folder of the paper weights; to infer
  with retrained weights, point `path_weights_nnUNet` in `code/config.py` at the new model folder.
  TransMorph is trained in two stages, unsupervised and then supervised; the supervised stage continues from the run
  named by `start_time_string_unsup`.
* Tests, run from `code/`: `python -m pytest tests`. Some tests need a GPU and the weights and are skipped otherwise.

## Not included
* Patient data. They are available from the authors on reasonable request.
* DRR generation.
* Imaging-system geometry and calibration. The release ships a synthetic geometry for the dummy scan.
* The model weights. They are pending and will be on Zenodo.

## How to cite
If you use this code, please cite:

Radonic D, et al. Real-time liver localization on non-coplanar stereoscopic X-rays using deep learning.
Phys Imaging Radiat Oncol 2026;101151. https://doi.org/10.1016/j.phro.2026.101151

`CITATION.cff` holds the same reference.

## AI assistance
Preparing this release (restructuring the research code, writing the tests and the
documentation) was assisted by Claude (Anthropic). All code was reviewed by the authors and
verified against the outputs of the original research code.

## License
The code is released under the Apache-2.0 license (see `LICENSE`). The article is published under CC BY-NC-ND 4.0.

## Acknowledgements
This work was funded by BMFTR (grant 13GW0730A). It builds on
[nnU-Net](https://github.com/MIC-DKFZ/nnUNet) (Isensee et al.),
[SAM2](https://github.com/facebookresearch/sam2) (Meta, Apache-2.0) and
[TransMorph](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration) (Chen et al.).
